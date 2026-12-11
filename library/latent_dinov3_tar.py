"""Pair existing raw FLUX.2 NPZ TAR caches with source images for DINO targets.

Local archives use a one-time header index. Download remote shards before
preparation. No archive members are extracted.
"""

from collections import defaultdict
from dataclasses import asdict
import io
import json
from pathlib import Path, PurePosixPath
import tarfile

import numpy as np
import torch

from library.latent_dinov3_data import PlanningProgress, image_sources, resolution_pair


def is_remote(path):
    return str(path).startswith("hf://")


def resolve_path(value, base):
    if is_remote(value):
        raise ValueError("Latent DINO preparation requires local archives/metadata; download hf:// shards first.")
    path = Path(value).expanduser()
    return str((path if path.is_absolute() else Path(base) / path).resolve())


def read_text(path):
    if is_remote(path):
        raise ValueError("Latent DINO preparation requires local metadata; download hf:// shards first.")
    return Path(path).read_text(encoding="utf-8-sig")


def path_signature(path):
    if is_remote(path):
        raise ValueError("Latent DINO preparation requires local archives/metadata.")
    stat = Path(path).stat()
    return {"path": str(Path(path).resolve()), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def archive_paths(path):
    if str(path).lower().endswith(".tar"):
        return [path]
    if is_remote(path):
        raise ValueError("Latent DINO preparation requires local archives; download hf:// shards first.")
    else:
        result = [str(p.resolve()) for p in sorted(Path(path).glob("*.tar"))]
    if not result:
        raise ValueError(f"No latent .tar archives found in {path}")
    return result


def member_range(row):
    offset = next((row[k] for k in ("offset_data", "data_offset", "tar_data_offset", "offset") if row.get(k) is not None), None)
    size = next((row[k] for k in ("size", "file_size", "length", "bytes") if row.get(k) is not None), None)
    if offset is None or size is None:
        return None
    offset, size = int(offset), int(size)
    if offset <= 0 or size <= 0:
        raise ValueError("Latent TAR byte offset and size must be positive.")
    return offset, size


def index_archive(path, progress=None):
    status = PlanningProgress(progress)
    status.update(f"Indexing latent TAR headers: {path}", force=True)
    if is_remote(path):
        raise ValueError("Latent DINO preparation requires local archives; download hf:// shards first.")
    with tarfile.open(path, "r:") as archive:
        return _index_members(archive, path, status)


def _index_members(archive, path, status):
    result = {}
    for m in archive:
        if m.isfile() and m.name.lower().endswith(".npz"):
            if m.name in result:
                raise ValueError(f"Duplicate NPZ member {m.name} in {path}")
            result[m.name] = (m.offset_data, m.size)
        status.update(f"Indexing latent TAR: {len(result):,} NPZ members found")
    status.update(f"Indexed {len(result):,} NPZ members in {path}", force=True)
    return result


def read_npz(source):
    if is_remote(source["path"]):
        raise ValueError("Latent DINO preparation requires local archives; download hf:// shards first.")
    else:
        with open(source["path"], "rb") as stream:
            stream.seek(source["offset_data"])
            payload = stream.read(source["size"])
    if len(payload) != source["size"] or not payload.startswith(b"PK"):
        raise ValueError(f"Invalid NPZ byte range for {source['member']} in {source['path']}")
    return np.load(io.BytesIO(payload), allow_pickle=False)


def restore_latent(array, dtype=None):
    array = np.array(array, copy=True)
    if dtype == "bfloat16" or (dtype is None and array.dtype == np.uint16):
        if array.dtype != np.uint16:
            raise ValueError("A bfloat16 NPZ must store uint16 payloads.")
        tensor = torch.from_numpy(array).view(torch.bfloat16).float()
    elif array.dtype in (np.float16, np.float32, np.float64):
        tensor = torch.from_numpy(array).float()
    else:
        raise ValueError(f"Unsupported latent NPZ dtype: {array.dtype}")
    if tensor.ndim == 4 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != 3 or tensor.shape[0] != 32 or not torch.isfinite(tensor).all():
        raise ValueError("Latent TAR requires finite raw unpacked [32,H/8,W/8] FLUX.2 latents.")
    return tensor


def load_cached_latent(record):
    source = record["latent_source"]
    with read_npz(source) as data:
        key = "latents_flipped" if record["flip"] else "latents"
        if key not in data:
            raise ValueError(f"Missing {key} in {source['member']}; disable flip_aug or regenerate real flipped VAE latents.")
        dtype = str(data["latents_dtype"].item()) if "latents_dtype" in data else source.get("latents_dtype")
        latent = restore_latent(data[key], dtype)
        if tuple(latent.shape) != (32, record["height"] // 8, record["width"] // 8):
            raise ValueError(f"NPZ shape disagrees with metadata for {source['member']}; latents are never resized.")
        return latent


def image_index(root, progress=None):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"Cached latent subsets require a source image DIRECTORY: {root}")
    exact, stems, names = defaultdict(list), defaultdict(list), defaultdict(list)
    status = PlanningProgress(progress)
    sources = image_sources(root, progress=progress)
    for i, source in enumerate(sources, 1):
        rel = Path(source.path).relative_to(root).as_posix()
        exact[rel].append(source)
        stems[str(PurePosixPath(rel).with_suffix(""))].append(source)
        names[PurePosixPath(rel).stem].append(source)
        status.update(f"Indexing pixel filenames for latent matching: {i:,}/{len(sources):,}")
    return exact, stems, names


def match_image(row, index):
    exact, stems, names = index
    # An explicit pixel mapping is authoritative: a typo must not silently fall
    # back to a differently named image selected from the latent's basename.
    candidates = [row.get(k) for k in ("image_filename", "image_path", "original_filename", "source_image")]
    candidates = [v for v in candidates if isinstance(v, str) and v]
    candidates = candidates[:1] if candidates else [row.get("filename")]
    for value in candidates:
        if not isinstance(value, str) or not value:
            continue
        name = value.replace("\\", "/").removeprefix("./")
        if name.lower().endswith(".npz"):
            name = name[:-4]
        hits = exact.get(name, [])
        if not hits:
            key = str(PurePosixPath(name).with_suffix("")) if PurePosixPath(name).suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"} else name
            hits = stems.get(key, [])
            if not hits:
                hits = names.get(PurePosixPath(key).name, [])
        if len(hits) > 1:
            raise ValueError(f"Ambiguous image match for {value}; provide a unique relative image_filename in JSONL.")
        if hits:
            return hits[0]
    raise ValueError(f"No source image matches latent {row.get('filename')}; set image_filename to its relative pixel path.")


def normalize_metadata(row, source):
    """Older JSONL may omit shapes/original_size; recover them from its NPZ."""
    original = row.get("original_size")
    bucket = row.get("bucket_reso")
    shape = row.get("latent_shape") or row.get("latents_shape")
    if bucket is None and shape:
        if len(shape) not in (3, 4):
            raise ValueError("latent_shape must be [32,H,W] or [1,32,H,W].")
        bucket = [int(shape[-1]) * 8, int(shape[-2]) * 8]
    if original is None or bucket is None:
        with read_npz(source) as data:
            if original is None and "original_size" in data:
                original = data["original_size"].tolist()
            if bucket is None:
                latent = restore_latent(data["latents"], str(data["latents_dtype"].item()) if "latents_dtype" in data else row.get("latents_dtype"))
                bucket = [latent.shape[-1] * 8, latent.shape[-2] * 8]
    if not isinstance(original, (list, tuple)) or len(original) != 2 or min(original) <= 0:
        raise ValueError(f"Missing/invalid original_size for {row.get('filename')}")
    width, height = resolution_pair(bucket)
    return [int(v) for v in original], width, height


def build_cached_plan(settings, base, repeats, batch_size, subset, progress=None):
    """Canonical: latent_tar + image_dir. Legacy: image_dir TAR + source_image_dir."""
    latent_path = settings.get("latent_tar") or settings["image_dir"]
    pixels_path = settings.get("source_image_dir") or settings.get("latent_image_dir") or (settings.get("image_dir") if settings.get("latent_tar") else None)
    if not pixels_path:
        raise ValueError("Latent TAR subsets need image_dir with latent_tar, or source_image_dir with a TAR image_dir.")
    latent_path = resolve_path(latent_path, base)
    pixels_path = resolve_path(pixels_path, base)
    if is_remote(pixels_path):
        raise ValueError("source_image_dir must be a local image directory.")
    status = PlanningProgress(progress)
    index = image_index(pixels_path, progress=progress)
    archives = archive_paths(latent_path)
    metadata_override = settings.get("latent_metadata") or settings.get("metadata_file")
    if metadata_override and len(archives) != 1:
        raise ValueError("An explicit latent_metadata file requires exactly one TAR; use sibling JSONLs for a directory.")
    mode = settings.get("latent_crop_mode", "sd_scripts_center")
    interpolation = settings.get("latent_resize_interpolation", "area")
    if mode not in ("sd_scripts_center", "metadata", "preprocessed") or interpolation not in ("area", "lanczos", "bicubic", "bilinear"):
        raise ValueError("Invalid latent_crop_mode or latent_resize_interpolation.")
    records = []
    for archive_path in archives:
        metadata_path = resolve_path(metadata_override, base) if metadata_override else archive_path[:-4] + "_metadata.jsonl"
        status.update(f"Reading latent metadata JSONL: {metadata_path}", force=True)
        rows = [json.loads(line) for line in read_text(metadata_path).splitlines() if line.strip()]
        # Local indexing checks metadata ranges against actual member identity.
        ranges = index_archive(archive_path, progress=progress) if not is_remote(archive_path) or any(member_range(r) is None for r in rows) else None
        archive_signature = path_signature(archive_path)
        metadata_signature = path_signature(metadata_path)
        seen = set()
        status.update(f"Matching {len(rows):,} latent records with pixel images", force=True)
        for row_index, row in enumerate(rows, 1):
            filename = row.get("filename")
            if not isinstance(filename, str) or not filename.lower().endswith(".npz") or filename in seen:
                raise ValueError(f"Invalid/duplicate NPZ filename in {metadata_path}: {filename}")
            seen.add(filename)
            byte_range = member_range(row)
            if ranges is not None:
                actual = ranges.get(filename)
                if actual is None or (byte_range is not None and byte_range != actual):
                    raise ValueError(f"Latent metadata/member mismatch for {filename} in {archive_path}")
                byte_range = actual
            source = {"path": archive_path, "member": filename, "offset_data": byte_range[0], "size": byte_range[1],
                      "latents_dtype": row.get("latents_dtype")}
            original, width, height = normalize_metadata(row, source)
            image = match_image(row, index)
            geometry = {"mode": mode, "interpolation": interpolation, "original_size": original,
                        "resized_size": row.get("resized_size"), "crop_box": row.get("crop_box")}
            if row.get("random_crop") and mode != "preprocessed" and (mode != "metadata" or not geometry["crop_box"]):
                raise ValueError("Random-crop latents need actual resized_size/crop_box metadata or preprocessed images.")
            if mode == "metadata" and (not geometry["resized_size"] or not geometry["crop_box"]):
                raise ValueError("latent_crop_mode=metadata requires resized_size and crop_box in resized pixel coordinates.")
            for flip in range(2 if settings.get("flip_aug", False) else 1):
                records.append({"source": asdict(image), "source_id": image.identity, "source_signature": image.signature(),
                                "width": width, "height": height, "flip": bool(flip), "repeats": repeats,
                                "batch_size": batch_size, "subset": subset, "latent_source": source,
                                "latent_signature": {"archive": archive_signature, "metadata": metadata_signature,
                                                     "row": row}, "cached_geometry": geometry})
            status.update(f"Matching latent records: {row_index:,}/{len(rows):,} in {archive_path}")
        if not rows:
            raise ValueError(f"Empty latent metadata JSONL: {metadata_path}")
        status.update(f"Matched {len(rows):,} latent records from {archive_path}", force=True)
    return records


def cached_pixels(image, record):
    """Reconstruct the cached view; crop_ltrb is deliberately NOT a pixel crop."""
    from PIL import Image
    geometry = record["cached_geometry"]
    target = (record["width"], record["height"])
    if geometry["mode"] == "preprocessed":
        if image.size != target:
            raise ValueError(f"Preprocessed image must already have cached bucket size {target}, got {image.size}.")
        return image
    if list(image.size) != geometry["original_size"]:
        raise ValueError(f"Source dimensions {image.size} do not match cached original_size {geometry['original_size']}.")
    if geometry["mode"] == "metadata":
        resized = tuple(int(v) for v in geometry["resized_size"])
        box = tuple(int(v) for v in geometry["crop_box"])
        if len(resized) != 2 or min(resized) <= 0 or len(box) != 4 or not (0 <= box[0] < box[2] <= resized[0] and 0 <= box[1] < box[3] <= resized[1]) or (box[2] - box[0], box[3] - box[1]) != target:
            raise ValueError("Invalid resized_size/crop_box metadata for the cached bucket.")
    else:
        w, h = image.size
        scale = max(target[0] / w, target[1] / h)
        resized = (int(w * scale + 0.5), int(h * scale + 0.5))
        left, top = (resized[0] - target[0]) // 2, (resized[1] - target[1]) // 2
        box = (left, top, left + target[0], top + target[1])
    if image.size != resized:
        if geometry["interpolation"] == "area":
            import cv2
            image = Image.fromarray(cv2.resize(np.array(image), resized, interpolation=cv2.INTER_AREA))
        else:
            method = {"lanczos": Image.Resampling.LANCZOS, "bicubic": Image.Resampling.BICUBIC,
                      "bilinear": Image.Resampling.BILINEAR}[geometry["interpolation"]]
            image = image.resize(resized, method)
    return image.crop(box)
