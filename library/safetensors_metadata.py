import json


# safetensors rejects very large headers. Keep metadata comfortably below the
# serializer's total header limit so tensor descriptors still have room.
DEFAULT_METADATA_BUDGET_BYTES = 64 * 1024 * 1024


def estimate_metadata_json_size(metadata):
    """Return the UTF-8 size of metadata in a safetensors-like JSON header."""
    encoded = json.dumps(
        {"__metadata__": metadata},
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return len(encoded)


def largest_metadata_fields(metadata, limit=5):
    """Return the largest metadata values as ``(key, utf8_bytes)`` pairs."""
    fields = ((str(key), len(str(value).encode("utf-8"))) for key, value in metadata.items())
    return sorted(fields, key=lambda item: item[1], reverse=True)[:limit]


def _mark_reduced(metadata, reason):
    reduced = dict(metadata)
    reduced["ss_metadata_reduced"] = "True"
    reduced["ss_metadata_reduction"] = reason
    return reduced


def remove_caption_frequency_metadata(metadata):
    """Remove dataset-size-dependent caption frequency maps from metadata."""
    reduced = dict(metadata)
    missing = object()
    removed = reduced.pop("ss_tag_frequency", missing) is not missing

    datasets_json = reduced.get("ss_datasets")
    if datasets_json:
        try:
            datasets = json.loads(datasets_json)
        except (TypeError, ValueError, json.JSONDecodeError):
            datasets = None

        if isinstance(datasets, list):
            for dataset in datasets:
                if isinstance(dataset, dict) and dataset.pop("tag_frequency", missing) is not missing:
                    removed = True
            if removed:
                reduced["ss_datasets"] = json.dumps(datasets, ensure_ascii=False, separators=(",", ":"))

    if removed:
        reduced = _mark_reduced(reduced, "caption frequency metadata omitted to keep the safetensors header small")
    return reduced, removed


def prepare_metadata_for_save(metadata, minimum_metadata, max_metadata_bytes=DEFAULT_METADATA_BUDGET_BYTES):
    """Choose full, caption-reduced, or minimum metadata before serialization.

    Returns ``(metadata_to_save, reduction, original_size, selected_size)``.
    ``reduction`` is ``None``, ``"caption_frequency"``, or ``"minimum"``.
    """
    original_size = estimate_metadata_json_size(metadata)
    if original_size <= max_metadata_bytes:
        return dict(metadata), None, original_size, original_size

    caption_reduced, removed = remove_caption_frequency_metadata(metadata)
    if removed:
        reduced_size = estimate_metadata_json_size(caption_reduced)
        if reduced_size <= max_metadata_bytes:
            return caption_reduced, "caption_frequency", original_size, reduced_size

    minimum = _mark_reduced(
        minimum_metadata,
        "optional metadata omitted to keep the safetensors header small",
    )
    minimum_size = estimate_metadata_json_size(minimum)
    if minimum_size > max_metadata_bytes:
        raise ValueError("Minimum loading-critical metadata exceeds the safetensors metadata safety budget")
    return minimum, "minimum", original_size, minimum_size


def is_header_too_large_error(error):
    normalized = "".join(character for character in str(error).lower() if character.isalnum())
    return "headertoolarge" in normalized


def save_weights_with_metadata_fallback(
    save_weights,
    file,
    dtype,
    metadata,
    minimum_metadata,
    logger,
    max_metadata_bytes=DEFAULT_METADATA_BUDGET_BYTES,
):
    """Save weights, automatically reducing metadata when the header is unsafe."""
    if not str(file).lower().endswith(".safetensors"):
        save_weights(file, dtype, metadata)
        return None

    selected, reduction, original_size, selected_size = prepare_metadata_for_save(
        metadata,
        minimum_metadata,
        max_metadata_bytes=max_metadata_bytes,
    )

    if reduction is not None:
        largest = ", ".join(
            f"{key}={size / (1024 * 1024):.1f} MiB" for key, size in largest_metadata_fields(metadata)
        )
        logger.warning(
            "Checkpoint metadata is %.1f MiB, above the %.1f MiB safety budget. "
            "Saving with %s metadata (%.1f MiB). Largest fields: %s",
            original_size / (1024 * 1024),
            max_metadata_bytes / (1024 * 1024),
            "caption-frequency-reduced" if reduction == "caption_frequency" else "minimum",
            selected_size / (1024 * 1024),
            largest or "none",
        )

    try:
        save_weights(file, dtype, selected)
        return reduction
    except Exception as error:
        # The pre-check only measures metadata. safetensors also puts every
        # tensor descriptor in the same header, so retain a serializer-level
        # fallback for networks with unusually many tensors.
        if not is_header_too_large_error(error) or selected == minimum_metadata or reduction == "minimum":
            raise

        retry_metadata = _mark_reduced(
            minimum_metadata,
            "optional metadata omitted after safetensors rejected the full header",
        )
        logger.warning(
            "safetensors rejected the checkpoint header as too large; retrying %s with minimum metadata.",
            file,
        )
        save_weights(file, dtype, retry_metadata)
        return "minimum_after_error"
