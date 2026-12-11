import json
import logging
import os
import re
import string
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


FORMAT_NAME = "sdxl_clip_artist_conditioning"
FORMAT_VERSION = 1
EMBEDDING_DIM = 2048
logger = logging.getLogger(__name__)


def _all_finite_rows(tensor: torch.Tensor, rows_per_chunk: int = 4096) -> bool:
    return all(bool(torch.isfinite(tensor[start : start + rows_per_chunk]).all()) for start in range(0, tensor.shape[0], rows_per_chunk))


def normalize_artist_name(name: str) -> str:
    return re.sub(r"\s+", " ", str(name).strip()).lower()


def read_artist_names(path: str) -> List[str]:
    names: List[str] = []
    seen: Dict[str, Tuple[int, str]] = {}
    for line_number, raw_line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), start=1):
        name = raw_line.strip()
        # Artist handles can legitimately begin with "#". Artist-list files
        # therefore have no comment syntax: every non-empty line is a name.
        if not name:
            continue
        normalized = normalize_artist_name(name)
        if normalized in seen:
            first_line, first_name = seen[normalized]
            logger.warning(
                "Ignoring duplicate artist %r on line %d; first occurrence %r was on line %d.",
                name,
                line_number,
                first_name,
                first_line,
            )
            continue
        seen[normalized] = (line_number, name)
        names.append(name)
    if not names:
        raise ValueError(f"Artist list contains no usable entries: {path}")
    return names


def validate_artist_format(artist_format: str) -> None:
    fields = [
        (field, format_spec, conversion)
        for _literal, field, format_spec, conversion in string.Formatter().parse(artist_format)
        if field
    ]
    if fields != [("name", "", None)]:
        raise ValueError("--artist_format must contain exactly one {name} placeholder and no other fields.")


def format_artist_prompts(names: Sequence[str], artist_format: str) -> List[str]:
    validate_artist_format(artist_format)
    prompts = [artist_format.format(name=name) for name in names]
    if any(not prompt.strip() for prompt in prompts):
        raise ValueError("--artist_format produced an empty artist prompt.")
    return prompts


def content_position_count(clip_l_content_tokens: int, clip_g_content_tokens: int) -> int:
    count = max(int(clip_l_content_tokens), int(clip_g_content_tokens))
    if count < 1:
        raise ValueError("An artist prompt must contain at least one content token in CLIP-L or CLIP-G.")
    if count > 75:
        raise ValueError(f"Artist prompt has {count} content positions; one SDXL CLIP chunk supports at most 75.")
    return count


def manifest_path_for_library(path: str | os.PathLike) -> Path:
    checkpoint = Path(path)
    return checkpoint.with_suffix(".json") if checkpoint.suffix.lower() == ".safetensors" else checkpoint.with_name(checkpoint.name + ".json")


def _validate_library_tensors(
    embeddings: torch.Tensor,
    offsets: torch.Tensor,
    clip_l_lengths: torch.Tensor,
    clip_g_lengths: torch.Tensor,
    artist_count: int,
) -> None:
    if embeddings.ndim != 2 or embeddings.shape[1] != EMBEDDING_DIM:
        raise ValueError(f"embeddings must have shape [tokens, {EMBEDDING_DIM}], got {tuple(embeddings.shape)}.")
    if not embeddings.dtype.is_floating_point:
        raise ValueError(f"embeddings must use a floating-point dtype, got {embeddings.dtype}.")
    if not _all_finite_rows(embeddings):
        raise ValueError("embeddings contain non-finite values.")
    if offsets.ndim != 1 or offsets.numel() != artist_count + 1:
        raise ValueError(f"offsets must contain artist_count + 1 ({artist_count + 1}) values.")
    offsets_cpu = offsets.to(device="cpu", dtype=torch.int64)
    if offsets_cpu[0].item() != 0 or offsets_cpu[-1].item() != embeddings.shape[0]:
        raise ValueError("offsets must begin at zero and end at the number of embedding rows.")
    if bool((offsets_cpu[1:] <= offsets_cpu[:-1]).any()):
        raise ValueError("Every artist must own a non-empty, monotonically increasing embedding range.")
    for label, lengths in (("clip_l_lengths", clip_l_lengths), ("clip_g_lengths", clip_g_lengths)):
        if lengths.ndim != 1 or lengths.numel() != artist_count:
            raise ValueError(f"{label} must contain one value per artist.")
        if bool(((lengths < 0) | (lengths > 75)).any()):
            raise ValueError(f"{label} values must be between 0 and 75.")
    stored_lengths = offsets_cpu[1:] - offsets_cpu[:-1]
    union_lengths = torch.maximum(
        clip_l_lengths.to(device="cpu", dtype=torch.int64),
        clip_g_lengths.to(device="cpu", dtype=torch.int64),
    )
    if not torch.equal(stored_lengths, union_lengths):
        raise ValueError("Embedding ranges must equal max(CLIP-L content length, CLIP-G content length).")


def public_provenance(value):
    """Copy provenance without machine-local paths, including separate tower sources."""
    if isinstance(value, dict):
        return {key: public_provenance(item) for key, item in value.items() if key not in {'path', 'comfy_root'}}
    if isinstance(value, (list, tuple)):
        return [public_provenance(item) for item in value]
    return value


def build_manifest(
    names: Sequence[str],
    prompts: Sequence[str],
    offsets: torch.Tensor,
    clip_l_lengths: torch.Tensor,
    clip_g_lengths: torch.Tensor,
    output_dtype: torch.dtype,
    source: Dict,
    artist_format: str,
) -> Dict:
    if len(names) != len(prompts):
        raise ValueError("names and prompts must contain the same number of entries.")
    offsets_list = offsets.to(device="cpu", dtype=torch.int64).tolist()
    l_lengths = clip_l_lengths.to(device="cpu", dtype=torch.int64).tolist()
    g_lengths = clip_g_lengths.to(device="cpu", dtype=torch.int64).tolist()
    artists = []
    for index, (name, prompt) in enumerate(zip(names, prompts)):
        artists.append(
            {
                "id": index,
                "name": name,
                "normalized_name": normalize_artist_name(name),
                "prompt": prompt,
                "offset_start": offsets_list[index],
                "offset_end": offsets_list[index + 1],
                "clip_l_content_tokens": l_lengths[index],
                "clip_g_content_tokens": g_lengths[index],
            }
        )
    return {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "embedding_dim": EMBEDDING_DIM,
        "dtype": str(output_dtype).replace("torch.", ""),
        "artist_format": artist_format,
        "source": public_provenance(source),
        "artists": artists,
    }


def save_artist_conditioning_library(
    output_path: str,
    embeddings: torch.Tensor,
    offsets: torch.Tensor,
    clip_l_lengths: torch.Tensor,
    clip_g_lengths: torch.Tensor,
    manifest: Dict,
    overwrite: bool = False,
    extra_tensors=None,
) -> Tuple[Path, Path]:
    manifest = dict(manifest)
    for key in ('source', 'extension_sources', 'consolidated_from'):
        if key in manifest:
            manifest[key] = public_provenance(manifest[key])
    checkpoint_path = Path(output_path)
    if checkpoint_path.suffix.lower() != ".safetensors":
        raise ValueError("--output_path must end with .safetensors.")
    manifest_path = manifest_path_for_library(checkpoint_path)
    if not overwrite and (checkpoint_path.exists() or manifest_path.exists()):
        raise FileExistsError(
            f"Output already exists ({checkpoint_path} or {manifest_path}); pass --overwrite to replace it."
        )
    artists = manifest.get("artists", [])
    _validate_library_tensors(embeddings, offsets, clip_l_lengths, clip_g_lengths, len(artists))
    if manifest.get("format") != FORMAT_NAME or int(manifest.get("version", -1)) != FORMAT_VERSION:
        raise ValueError("Manifest format/version does not match the artist-conditioning library format.")

    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    nonce = uuid.uuid4().hex
    tensor_temp = checkpoint_path.with_name(f".{checkpoint_path.name}.{nonce}.tmp")
    manifest_temp = manifest_path.with_name(f".{manifest_path.name}.{nonce}.tmp")
    tensors = {
        "embeddings": embeddings.detach().to(device="cpu").contiguous(),
        "offsets": offsets.detach().to(device="cpu", dtype=torch.int64).contiguous(),
        "clip_l_lengths": clip_l_lengths.detach().to(device="cpu", dtype=torch.int32).contiguous(),
        "clip_g_lengths": clip_g_lengths.detach().to(device="cpu", dtype=torch.int32).contiguous(),
    }
    for key, tensor in (extra_tensors or {}).items():
        if key in tensors:
            raise ValueError(f'Extra tensor conflicts with required library tensor: {key}')
        tensors[key] = tensor.detach().to(device='cpu').contiguous()
    metadata = {
        "format": FORMAT_NAME,
        "version": str(FORMAT_VERSION),
        "embedding_dim": str(EMBEDDING_DIM),
        "artist_count": str(len(artists)),
        "content_only": "true",
    }
    try:
        save_file(tensors, str(tensor_temp), metadata=metadata)
        manifest_temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tensor_temp, checkpoint_path)
        os.replace(manifest_temp, manifest_path)
    finally:
        tensor_temp.unlink(missing_ok=True)
        manifest_temp.unlink(missing_ok=True)
    return checkpoint_path, manifest_path


def load_artist_conditioning_library(path: str) -> Tuple[Dict[str, torch.Tensor], Dict]:
    checkpoint_path = Path(path)
    manifest_path = manifest_path_for_library(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Artist-conditioning tensor file not found: {checkpoint_path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Artist-conditioning manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT_NAME or int(manifest.get("version", -1)) != FORMAT_VERSION:
        raise ValueError("Unsupported artist-conditioning manifest format or version.")
    if int(manifest.get("embedding_dim", -1)) != EMBEDDING_DIM:
        raise ValueError(f"Artist-conditioning manifest must declare embedding_dim={EMBEDDING_DIM}.")
    artists = manifest.get("artists")
    if not isinstance(artists, list) or not artists:
        raise ValueError("Artist-conditioning manifest contains no artists.")
    if manifest.get("comfyui_additions"):
        logger.warning("Artist library has ComfyUI sidecar additions. Base-only loading ignores these artists; "
                       "use --artist_conditioning_consolidate to include them before training.")
    normalized_names = [entry.get("normalized_name") for entry in artists]
    if any(not isinstance(name, str) or not name for name in normalized_names):
        raise ValueError("Every manifest artist must have a normalized_name.")
    if len(set(normalized_names)) != len(normalized_names):
        raise ValueError("Artist-conditioning manifest contains duplicate normalized names.")

    with safe_open(str(checkpoint_path), framework="pt", device="cpu") as handle:
        tensor_metadata = handle.metadata() or {}
    if tensor_metadata.get("format") != FORMAT_NAME or int(tensor_metadata.get("version", -1)) != FORMAT_VERSION:
        raise ValueError("Unsupported artist-conditioning safetensors format or version.")

    tensors = load_file(str(checkpoint_path), device="cpu")
    required = {"embeddings", "offsets", "clip_l_lengths", "clip_g_lengths"}
    missing = sorted(required - tensors.keys())
    if missing:
        raise ValueError(f"Artist-conditioning tensor file is missing: {', '.join(missing)}.")
    _validate_library_tensors(
        tensors["embeddings"],
        tensors["offsets"],
        tensors["clip_l_lengths"],
        tensors["clip_g_lengths"],
        len(artists),
    )
    offsets = tensors["offsets"].to(dtype=torch.int64).tolist()
    for index, entry in enumerate(artists):
        if entry.get("id") != index:
            raise ValueError("Manifest artist IDs must be contiguous and ordered from zero.")
        if normalize_artist_name(entry.get("name", "")) != entry.get("normalized_name"):
            raise ValueError(f"Manifest normalized_name is invalid for artist ID {index}.")
        if entry.get("offset_start") != offsets[index] or entry.get("offset_end") != offsets[index + 1]:
            raise ValueError(f"Manifest offsets disagree with tensor offsets for artist ID {index}.")
        if entry.get("clip_l_content_tokens") != int(tensors["clip_l_lengths"][index].item()):
            raise ValueError(f"Manifest CLIP-L length disagrees with tensors for artist ID {index}.")
        if entry.get("clip_g_content_tokens") != int(tensors["clip_g_lengths"][index].item()):
            raise ValueError(f"Manifest CLIP-G length disagrees with tensors for artist ID {index}.")
    return tensors, manifest


class SDXLArtistConditioningLibrary:
    """CPU-resident, O(1) lookup index for exported SDXL artist context.

    The complete library deliberately stays on host memory. ``lookup_batch``
    copies only the rows referenced by the current training batch into one
    compact CPU tensor, which the caller can transfer to the accelerator in a
    single operation.
    """

    def __init__(self, path: str, *, allow_missing: bool = False):
        self.path = str(Path(path).resolve())
        self.allow_missing = bool(allow_missing)
        self._warned_missing_names = set()
        tensors, self.manifest = load_artist_conditioning_library(self.path)
        self.embeddings = tensors["embeddings"].contiguous()
        self.offsets = tensors["offsets"].to(device="cpu", dtype=torch.int64)
        self.entries = self.manifest["artists"]
        offsets = self.offsets.tolist()
        self._ranges: Dict[str, Tuple[int, int, int]] = {}
        for index, entry in enumerate(self.entries):
            normalized = entry["normalized_name"]
            self._ranges[normalized] = (offsets[index], offsets[index + 1], index)

    @property
    def artist_count(self) -> int:
        return len(self.entries)

    def lookup_batch(
        self,
        requested_by_sample: Sequence[Sequence[str]],
    ) -> Tuple[Optional[torch.Tensor], List[int], List[List[str]]]:
        """Resolve a batch and return compact rows, per-sample lengths and names."""

        ranges_by_sample: List[List[Tuple[int, int, int]]] = []
        resolved_by_sample: List[List[str]] = []
        missing: List[str] = []
        total_rows = 0

        for requested_names in requested_by_sample:
            sample_ranges = []
            sample_resolved = []
            for requested in requested_names or ():
                normalized = normalize_artist_name(requested)
                resolved = self._ranges.get(normalized)
                if resolved is None:
                    missing.append(str(requested))
                    continue
                start, end, index = resolved
                sample_ranges.append(resolved)
                sample_resolved.append(self.entries[index]["name"])
                total_rows += end - start
            ranges_by_sample.append(sample_ranges)
            resolved_by_sample.append(sample_resolved)

        if missing:
            # Preserve the first spelling/order while de-duplicating with the
            # same case/whitespace normalization used by the lookup itself.
            unique_missing = []
            seen_missing = set()
            for name in missing:
                normalized = normalize_artist_name(name)
                if normalized in seen_missing:
                    continue
                seen_missing.add(normalized)
                unique_missing.append(name)
            if not self.allow_missing:
                preview = ", ".join(repr(name) for name in unique_missing[:12])
                suffix = "" if len(unique_missing) <= 12 else f" (and {len(unique_missing) - 12} more)"
                raise KeyError(f"Artists not found in {self.path}: {preview}{suffix}.")

            new_missing = [
                name
                for name in unique_missing
                if normalize_artist_name(name) not in self._warned_missing_names
            ]
            if new_missing:
                self._warned_missing_names.update(normalize_artist_name(name) for name in new_missing)
                preview = ", ".join(repr(name) for name in new_missing[:12])
                suffix = "" if len(new_missing) <= 12 else f" (and {len(new_missing) - 12} more)"
                logger.warning(
                    "Skipping artist-conditioning entries missing from %s: %s%s. "
                    "Their @ caption fields were removed from the Jina prompt and no auxiliary CLIP rows "
                    "will be used for them.",
                    self.path,
                    preview,
                    suffix,
                )

        lengths = [sum(end - start for start, end, _index in ranges) for ranges in ranges_by_sample]
        if total_rows == 0:
            return None, lengths, resolved_by_sample

        # A single allocation/copy is cheaper than one device transfer per
        # artist and prevents the full library from ever reaching the GPU.
        selected = torch.empty(
            (total_rows, EMBEDDING_DIM),
            dtype=self.embeddings.dtype,
            device="cpu",
        )
        cursor = 0
        for sample_ranges in ranges_by_sample:
            for start, end, _index in sample_ranges:
                count = end - start
                selected[cursor : cursor + count].copy_(self.embeddings[start:end])
                cursor += count
        return selected, lengths, resolved_by_sample


def pack_artist_conditioning_batch(
    prompt_embeds: torch.Tensor,
    attention_mask: torch.Tensor,
    requested_by_sample: Sequence[Sequence[str]],
    library: SDXLArtistConditioningLibrary,
    *,
    pad_multiple: int = 77,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, object]]:
    """Insert content-only artist rows after each sample's valid Jina tokens.

    Padding happens once, *after* the auxiliary rows have been added. This
    mirrors the optimized ComfyUI hybrid encoder and avoids adding a second
    attention chunk when the artist rows fit in Jina's existing padding.
    """

    if prompt_embeds.ndim != 3 or prompt_embeds.shape[-1] != EMBEDDING_DIM:
        raise ValueError(
            f"Jina adapter prompt_embeds must be [B, L, {EMBEDDING_DIM}], got {tuple(prompt_embeds.shape)}."
        )
    if attention_mask.ndim > 2:
        attention_mask = attention_mask.squeeze(0)
    if attention_mask.ndim != 2 or attention_mask.shape != prompt_embeds.shape[:2]:
        raise ValueError(
            "Artist conditioning requires an attention mask matching prompt_embeds: "
            f"mask={tuple(attention_mask.shape)}, prompt={tuple(prompt_embeds.shape)}."
        )
    if len(requested_by_sample) != prompt_embeds.shape[0]:
        raise ValueError(
            "artist_conditioning_names must contain one name list per batch sample: "
            f"got {len(requested_by_sample)} for batch {prompt_embeds.shape[0]}."
        )
    if pad_multiple < 1:
        raise ValueError("pad_multiple must be at least one.")

    selected_cpu, artist_lengths, resolved = library.lookup_batch(requested_by_sample)
    # The output length is host metadata. Copy the small mask once, then build
    # compact integer indices on CPU rather than synchronizing CUDA boolean
    # indexing separately for every sample.
    mask_cpu = attention_mask.detach().to(device="cpu", dtype=torch.bool)
    valid_lengths = mask_cpu.sum(dim=1).tolist()
    combined_lengths = [int(valid) + int(extra) for valid, extra in zip(valid_lengths, artist_lengths)]
    if selected_cpu is None:
        return prompt_embeds, attention_mask.to(device=prompt_embeds.device, dtype=torch.bool), {
            "artist_token_lengths": tuple(artist_lengths),
            "jina_valid_lengths": tuple(int(length) for length in valid_lengths),
            "combined_lengths": tuple(combined_lengths),
            "resolved_names": tuple(tuple(names) for names in resolved),
            "output_length": prompt_embeds.shape[1],
        }
    max_combined = max(combined_lengths, default=0)
    output_length = ((max_combined + pad_multiple - 1) // pad_multiple) * pad_multiple
    output_length = max(output_length, 1)

    batch_size, sequence_length, channels = prompt_embeds.shape
    source_rows = torch.nonzero(mask_cpu.reshape(-1), as_tuple=False).flatten()
    sample_rows = source_rows // sequence_length
    lengths_cpu = torch.tensor(valid_lengths, dtype=torch.int64, device="cpu")
    offsets_cpu = lengths_cpu.cumsum(0) - lengths_cpu
    target_rows = sample_rows * output_length + torch.arange(source_rows.numel(), device="cpu") - offsets_cpu[sample_rows]
    indices = torch.stack([source_rows, target_rows]).to(device=prompt_embeds.device, non_blocking=True)
    packed_rows = prompt_embeds.new_zeros(batch_size * output_length, channels)
    packed_rows.index_copy_(
        0, indices[1], prompt_embeds.reshape(-1, channels).index_select(0, indices[0])
    )
    artist_target_rows = torch.cat([
        torch.arange(length, length + count, dtype=torch.int64, device="cpu") + row * output_length
        for row, (length, count) in enumerate(zip(valid_lengths, artist_lengths))
    ]).to(device=prompt_embeds.device, non_blocking=True)
    selected = selected_cpu.to(device=prompt_embeds.device, dtype=prompt_embeds.dtype, non_blocking=True)
    packed_rows.index_copy_(0, artist_target_rows, selected)
    packed = packed_rows.reshape(batch_size, output_length, channels)
    combined = torch.tensor(combined_lengths, device=prompt_embeds.device)
    packed_mask = torch.arange(output_length, device=prompt_embeds.device)[None, :] < combined[:, None]
    return packed, packed_mask, {
        "artist_token_lengths": tuple(artist_lengths),
        "jina_valid_lengths": tuple(int(length) for length in valid_lengths),
        "combined_lengths": tuple(combined_lengths),
        "resolved_names": tuple(tuple(names) for names in resolved),
        "output_length": output_length,
    }


def dataset_group_uses_artist_conditioning(dataset_group) -> bool:
    return any(
        bool(getattr(subset, "enable_artist_conditioning_library", False))
        for dataset in getattr(dataset_group, "datasets", ())
        for subset in getattr(dataset, "subsets", ())
    )


def configure_artist_conditioning_training(args, dataset_group, text_encoder):
    """Validate dataset/CLI settings and attach one CPU library to the encoder."""

    enabled = dataset_group_uses_artist_conditioning(dataset_group)
    path = getattr(args, "artist_conditioning_library_path", None)
    if not enabled:
        if path:
            logger.warning(
                "--artist_conditioning_library_path was supplied, but no subset enables "
                "enable_artist_conditioning_library; the library will not be loaded."
            )
        return None

    if not path:
        raise ValueError(
            "At least one dataset subset enables enable_artist_conditioning_library, but "
            "--artist_conditioning_library_path was not supplied."
        )
    if not getattr(args, "use_llm_as_text_encoder", False) or not getattr(args, "adapter_jina", False):
        raise ValueError(
            "Artist-conditioning-library subsets require --use_llm_as_text_encoder and --adapter_jina."
        )
    if not getattr(args, "jina_adapter_cross_attn_mask", False):
        raise ValueError(
            "Artist-conditioning-library training requires --jina_adapter_cross_attn_mask so variable-length "
            "Jina and artist rows cannot expose padded keys to U-Net cross-attention."
        )
    if getattr(args, "cache_text_encoder_outputs", False):
        raise ValueError(
            "Artist-conditioning-library training is incompatible with --cache_text_encoder_outputs because "
            "the library is selected after stochastic caption processing."
        )
    if text_encoder is None:
        raise ValueError("Artist-conditioning-library training requires a loaded Jina text encoder.")

    if getattr(args, "artist_conditioning_consolidate", False):
        from .consolidate_artist_conditioning import consolidate_artist_conditioning_library
        logger.info("Preparing consolidated artist-conditioning snapshot from %s", path)
        path = consolidate_artist_conditioning_library(path)
        logger.info("Artist-conditioning training snapshot: %s", path)
    library = SDXLArtistConditioningLibrary(
        path,
        allow_missing=bool(getattr(args, "artist_conditioning_allow_missing", False)),
    )
    text_encoder.artist_conditioning_library = library
    text_encoder.artist_tag_formats = tuple(dict.fromkeys(
        getattr(subset, 'artist_tag_format', '@ {artist}')
        for child in dataset_group.datasets for subset in child.subsets
        if getattr(subset, 'enable_artist_conditioning_library', False)
    ))
    logger.info(
        "Loaded %d artist-conditioning entries on CPU from %s. Only matched batch rows will be sent to the GPU. "
        "Missing-entry policy: %s.",
        library.artist_count,
        library.path,
        "warn and skip" if library.allow_missing else "error",
    )
    return library


def apply_artist_conditioning_to_text_conds(text_conds, batch, text_encoder):
    """Apply a configured training library to an ordinary Jina conditioning dict."""

    library = getattr(text_encoder, "artist_conditioning_library", None)
    if library is None:
        return text_conds
    requested = batch.get("artist_conditioning_names")
    if requested is None:
        raise ValueError(
            "The artist library is configured, but the batch has no artist_conditioning_names metadata."
        )
    attention_mask = text_conds.get("attention_mask")
    if attention_mask is None:
        raise ValueError("Artist-conditioning-library training requires the Jina cross-attention mask.")

    prompt_embeds, attention_mask, details = pack_artist_conditioning_batch(
        text_conds["prompt_embeds"],
        attention_mask,
        requested,
        library,
    )
    updated = dict(text_conds)
    updated["prompt_embeds"] = prompt_embeds
    updated["attention_mask"] = attention_mask
    updated["artist_conditioning_details"] = details
    return updated


__all__ = [
    "EMBEDDING_DIM",
    "FORMAT_NAME",
    "FORMAT_VERSION",
    "SDXLArtistConditioningLibrary",
    "apply_artist_conditioning_to_text_conds",
    "build_manifest",
    "configure_artist_conditioning_training",
    "content_position_count",
    "dataset_group_uses_artist_conditioning",
    "format_artist_prompts",
    "load_artist_conditioning_library",
    "manifest_path_for_library",
    "normalize_artist_name",
    "pack_artist_conditioning_batch",
    "read_artist_names",
    "save_artist_conditioning_library",
    "validate_artist_format",
]
