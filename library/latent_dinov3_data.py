"""Aligned, resolution-aware offline distillation data (independent of caption code)."""

from collections import defaultdict
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import math
from pathlib import Path
import random
import tarfile
import time

import numpy as np
from PIL import Image, ImageEnhance, ImageOps
import torch
from torch.utils.data import Dataset, Sampler
from safetensors import safe_open
from safetensors.torch import load_file, save_file
import toml


CACHE_FORMAT = "flux2_dinov3_pairs_v1"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


class PlanningProgress:
    """Optional, time-throttled messages for work before the batch loader starts."""

    def __init__(self, callback=None, interval=2.0):
        self.callback, self.interval, self.last = callback, interval, 0.0

    def update(self, message, force=False):
        now = time.monotonic()
        if self.callback is not None and (force or now - self.last >= self.interval):
            self.callback(message)
            self.last = now


def oriented_header_size(image):
    """Match EXIF-transposed dimensions without loading/decoding image pixels.

    PNG's getexif override calls load() when EXIF is absent from its initial
    info. Read PNG eXIf chunks by seeking over IDAT instead, including EXIF
    after IDAT, and use the base metadata reader for other formats.
    """
    if image.format == "PNG" and "exif" not in image.info:
        exif = Image.Exif()
        stream, position = image.fp, image.fp.tell()
        try:
            stream.seek(8)
            while True:
                header = stream.read(8)
                if len(header) != 8:
                    break
                length, kind = int.from_bytes(header[:4], "big"), header[4:]
                if kind == b"eXIf":
                    exif.load(stream.read(length))
                    break
                if kind == b"IEND":
                    break
                stream.seek(length + 4, 1)  # payload + CRC, no decompression
        finally:
            stream.seek(position)
    else:
        exif = Image.Image.getexif(image)
    return image.size[::-1] if exif.get(274) in (5, 6, 7, 8) else image.size


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


@dataclass(frozen=True)
class ImageSource:
    path: str
    member: str = ""

    @property
    def identity(self):
        return digest(asdict(self))

    def signature(self):
        stat = Path(self.path).stat()
        return {**asdict(self), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}

    def open(self):
        if self.member:
            with tarfile.open(self.path, "r:*") as archive:
                with archive.extractfile(self.member) as stream:
                    data = stream.read()
            with Image.open(io.BytesIO(data)) as image:
                return ImageOps.exif_transpose(image).convert("RGB")
        with Image.open(self.path) as image:
            return ImageOps.exif_transpose(image).convert("RGB")

    def size(self):
        """Read orientation-aware dimensions without exif_transpose/convert/load."""
        if self.member:
            with tarfile.open(self.path, "r:*") as archive:
                with archive.extractfile(self.member) as stream, Image.open(stream) as image:
                    return oriented_header_size(image)
        with Image.open(self.path) as image:
            return oriented_header_size(image)


def image_sources(path, progress=None):
    path = Path(path).resolve()
    status = PlanningProgress(progress)
    status.update(f"Scanning image filenames: {path}", force=True)
    if path.is_file() and tarfile.is_tarfile(path):
        with tarfile.open(path, "r:*") as archive:
            sources = []
            for member in archive:
                if member.isfile() and Path(member.name).suffix.lower() in IMAGE_EXTENSIONS:
                    sources.append(ImageSource(str(path), member.name))
                status.update(f"Scanning image TAR: {len(sources):,} image filenames found")
            sources.sort(key=lambda s: s.member)
    elif path.is_dir():
        sources = []
        for p in path.rglob("*"):
            if p.suffix.lower() in IMAGE_EXTENSIONS and p.is_file():
                sources.append(ImageSource(str(p.resolve())))
            status.update(f"Scanning image filenames: {len(sources):,} found in {path}")
        sources.sort(key=lambda s: Path(s.path))
    else:
        raise ValueError(f"Expected an image directory or TAR containing source pixels: {path}")
    status.update(f"Found {len(sources):,} image files in {path}", force=True)
    return sources


def resolution_pair(value):
    if isinstance(value, int):
        value = (value, value)
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("resolution must be an integer or [width, height].")
    if any(not isinstance(v, int) or isinstance(v, bool) or v < 16 or v % 16 for v in value):
        raise ValueError("Image resolutions must be positive multiples of 16.")
    return tuple(value)


def select_resolution(size, settings):
    """Fixed crop or aspect bucket under the configured pixel area budget."""
    base = resolution_pair(settings.get("resolution", 704))
    iw, ih = size
    if not settings.get("enable_bucket", False):
        return base
    step = int(settings.get("bucket_reso_steps", 64))
    lo = int(settings.get("min_bucket_reso", 256))
    hi = int(settings.get("max_bucket_reso", 1536))
    if step < 16 or step % 16 or lo < 16 or hi < lo:
        raise ValueError("Invalid bucket bounds/step; step must be a multiple of 16.")
    area = base[0] * base[1]
    no_upscale = settings.get("bucket_no_upscale", False)
    if no_upscale:
        # Start at the source aspect and scale down only. A small rounding crop
        # avoids ever interpolating a latent or stretching a small image.
        factor = min(1.0, math.sqrt(area / (iw * ih)), hi / max(iw, ih))
        width, height = int(iw * factor) // 16 * 16, int(ih * factor) // 16 * 16
        if min(width, height) < 16:
            raise ValueError(f"Image too small for no-upscale buckets: {size}")
        return width, height
    sizes = [(w, h) for w in range(math.ceil(lo / step) * step, hi + 1, step)
             for h in range(math.ceil(lo / step) * step, hi + 1, step) if w * h <= area]
    if not sizes:
        raise ValueError("No buckets fit the configured area and bounds.")
    aspect = iw / ih
    return min(sizes, key=lambda s: (abs(math.log((s[0] / s[1]) / aspect)), -s[0] * s[1]))


def build_image_plan(config_path, default_batch_size=4, allow_remote=True, progress=None, online_encoding=False):
    """Read sd-scripts-style general / datasets / subsets settings.

    Caption settings have no effect here. Dynamic crop/color augmentation is
    online-only; flip_aug creates another view in both input modes.
    Relative paths are resolved against the dataset config, not the shell cwd.
    """
    config_path = Path(config_path).resolve()
    status = PlanningProgress(progress)
    status.update(f"Reading dataset config: {config_path}", force=True)
    config = toml.load(config_path)
    records, header_sizes, signatures = [], {}, {}
    for di, dataset in enumerate(config.get("datasets", [])):
        for si, subset in enumerate(dataset.get("subsets", [])):
            settings = {**config.get("general", {}), **{k: v for k, v in dataset.items() if k != "subsets"}, **subset}
            label = f"dataset {di + 1}, subset {si + 1}"
            status.update(f"Planning {label}: {settings.get('image_dir', '')}", force=True)
            for unsupported in ("face_crop_aug_range", "alpha_mask"):
                if settings.get(unsupported):
                    raise ValueError(f"{unsupported} is unsupported in latent-DINO distillation; disable it.")
            random_crop = bool(settings.get("random_crop", False))
            color_aug = bool(settings.get("color_aug", False))
            for name, enabled in (("random_crop", random_crop), ("color_aug", color_aug)):
                if enabled and not online_encoding:
                    raise ValueError(f"{name} is unsupported in aligned offline distillation; disable it or use --online_encoding for image-only training.")
            color_params = None
            if color_aug:
                color_params = {name: float(settings.get(f"color_aug_{name}", default)) for name, default in
                                (("brightness", 0.1), ("contrast", 0.1), ("saturation", 0.1), ("hue", 0.02))}
                if any(not math.isfinite(v) or v < 0 or v > (0.5 if k == "hue" else 1) for k, v in color_params.items()):
                    raise ValueError("color_aug brightness/contrast/saturation must be in [0,1], hue in [0,0.5].")
            repeats = int(settings.get("num_repeats", 1))
            batch_size = int(settings.get("batch_size", default_batch_size))
            if repeats <= 0 or batch_size <= 0:
                raise ValueError("num_repeats and batch_size must be positive.")
            if not settings.get("image_dir"):
                raise ValueError("Each subset needs image_dir (directory or image TAR).")
            if (settings.get("latent_tar") or settings.get("downloaded_huggingface_tar") or
                    settings.get("source_image_dir") or settings.get("latent_image_dir")):
                if random_crop or color_aug:
                    raise ValueError("Online pixel augmentations require image-only subsets; cached latent views cannot be resampled or recolored.")
                if not allow_remote and any(str(settings.get(k, "")).startswith("hf://") for k in
                                            ("latent_tar", "image_dir", "latent_metadata", "metadata_file")):
                    raise ValueError("--local_files_only cannot read remote latent archives/metadata; use downloaded files.")
                from library.latent_dinov3_tar import build_cached_plan
                records.extend(build_cached_plan(settings, config_path.parent, repeats, batch_size, f"{di}:{si}", progress=progress))
                continue
            if settings.get("metadata_file"):
                raise ValueError("metadata_file is supported only as latent TAR JSONL metadata; specify latent_tar.")
            root = Path(settings["image_dir"]).expanduser()
            if not root.is_absolute():
                root = config_path.parent / root
            sources = image_sources(root, progress=progress)
            if not sources:
                raise ValueError(f"No source images in {root}; latent-only archives need an already prepared pair cache.")
            bucketed = settings.get("enable_bucket", False)
            fixed = None if bucketed else resolution_pair(settings.get("resolution", 704))
            status.update(f"Planning {len(sources):,} images for {label} "
                          f"({'orientation-aware headers only' if bucketed else 'fixed resolution; no image reads'})", force=True)
            for index, source in enumerate(sources, 1):
                if bucketed:
                    if source not in header_sizes:
                        header_sizes[source] = source.size()
                    width, height = select_resolution(header_sizes[source], settings)
                else:
                    width, height = fixed
                if source not in signatures:
                    signatures[source] = source.signature()
                identity = source.identity
                for flip in range(2 if settings.get("flip_aug", False) else 1):
                    record = {"source": asdict(source), "source_id": identity,
                              "source_signature": signatures[source], "width": width, "height": height,
                              "flip": bool(flip), "repeats": repeats, "batch_size": batch_size,
                              "subset": f"{di}:{si}"}
                    # Omit this key for nonaugmented runs so their existing
                    # manifest identities and exact-resume behavior stay stable.
                    if random_crop:
                        record["random_crop"] = True
                    if color_aug:
                        record.update(color_aug=True, color_aug_params=color_params)
                    records.append(record)
                status.update(f"Planning {label}: {index:,}/{len(sources):,} images")
            status.update(f"Planned {label}: {len(sources):,} images", force=True)
    if not records:
        raise ValueError("dataset_config must contain at least one datasets.subsets entry.")
    status.update(f"Image plan ready: {len(records):,} views across all subsets", force=True)
    return records


def jitter_colors(image, rng, params):
    """Mild PIL RGB color jitter; the sampled result feeds BOTH frozen encoders."""
    operations = []
    for name in ("brightness", "contrast", "saturation"):
        if params[name]:
            operations.append((name, rng.uniform(1 - params[name], 1 + params[name])))
    if params["hue"]:
        operations.append(("hue", int(round(rng.uniform(-params["hue"], params["hue"]) * 255))))
    rng.shuffle(operations)
    for name, factor in operations:
        if name == "hue":
            hsv = np.array(image.convert("HSV"), copy=True)
            hsv[..., 0] = (hsv[..., 0].astype(np.int16) + factor) % 256
            image = Image.frombytes("HSV", image.size, hsv.tobytes()).convert("RGB")
        else:
            enhancer = {"brightness": ImageEnhance.Brightness, "contrast": ImageEnhance.Contrast,
                        "saturation": ImageEnhance.Color}[name]
            image = enhancer(image).enhance(factor)
    return image


def crop_pixels(record, rng=None):
    source = ImageSource(**record["source"])
    with source.open() as image:
        if "cached_geometry" in record:
            from library.latent_dinov3_tar import cached_pixels
            image = cached_pixels(image, record)
        else:
            centering = (rng.random(), rng.random()) if record.get("random_crop") and rng is not None else (0.5, 0.5)
            image = ImageOps.fit(image, (record["width"], record["height"]), method=Image.Resampling.LANCZOS,
                                centering=centering)
        if record["flip"]:
            image = ImageOps.mirror(image)
        if record.get("color_aug") and rng is not None:
            image = jitter_colors(image, rng, record["color_aug_params"])
        pixels = torch.from_numpy(np.array(image, dtype=np.uint8, copy=True)).permute(2, 0, 1).float() / 255
    return pixels


class PreparationDataset(Dataset):
    """CPU pixel/NPZ work can run in DataLoader workers; GPU models stay in main."""

    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        pixels = crop_pixels(record)
        latent = None
        if "latent_source" in record:
            from library.latent_dinov3_tar import load_cached_latent
            latent = load_cached_latent(record)
        return record, pixels, latent


def preparation_batches(records, batch_size):
    if batch_size <= 0:
        raise ValueError("cache_batch_size must be positive.")
    groups = defaultdict(list)
    for i, record in enumerate(records):
        groups[(record["height"], record["width"], "latent_source" in record)].append(i)
    return [ids[i:i + batch_size] for _, ids in sorted(groups.items()) for i in range(0, len(ids), batch_size)]


def collate_preparation(items):
    records, pixels, latents = zip(*items)
    return list(records), torch.stack(pixels), list(latents)


def validate_pair(tensors, width, height, teacher_dim):
    expected = {"latents": (32, height // 8, width // 8),
                "patch_tokens": ((height // 16) * (width // 16), teacher_dim), "cls_token": (teacher_dim,)}
    if set(tensors) != set(expected):
        raise ValueError("Incomplete or unexpected aligned feature-cache keys.")
    for key, shape in expected.items():
        value = tensors[key]
        if tuple(value.shape) != shape or not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError(f"Invalid cached {key}; expected finite floating tensor {shape}, got {tuple(value.shape)}.")


def save_pair(path, tensors, record, provenance_id, teacher_dim):
    validate_pair(tensors, record["width"], record["height"], teacher_dim)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    save_file({k: v.detach().to(device="cpu", dtype=torch.bfloat16).contiguous() for k, v in tensors.items()},
              str(tmp), metadata={"format": CACHE_FORMAT, "provenance_id": provenance_id,
                                  "view_id": record["view_id"]})
    tmp.replace(path)


class OnlineDINODataset(Dataset):
    """CPU image views only; frozen GPU encoders run in the training process."""

    def __init__(self, records, manifest, split="train", validation_fraction=0.02, seed=42):
        if split not in ("train", "validation", "all") or not 0 <= validation_fraction < 1:
            raise ValueError("Invalid split or validation_fraction.")
        if any("latent_source" in r for r in records):
            raise ValueError("Online VAE encoding requires image-only subsets; remove latent_tar/downloaded_huggingface_tar.")
        self.manifest = manifest
        self.seed = seed
        self.records = []
        for record in records:
            value = int(digest([record["source_id"], seed])[:16], 16) / 2**64
            if split == "all" or (value < validation_fraction) == (split == "validation"):
                self.records.append(record)
        self.training_random_crops = split == "train" and any(r.get("random_crop") for r in self.records)
        self.training_augmentations = split == "train" and any(r.get("random_crop") or r.get("color_aug") for r in self.records)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        # Sampler-supplied epoch/draw indices keep augmentations reproducible across
        # workers, prefetch, and exact checkpoint resume (without worker RNG state).
        draw = None
        if isinstance(index, tuple):
            index, epoch, ordinal = index
            draw = (epoch, ordinal)
        record = self.records[index]
        view = {k: record[k] for k in ("source_signature", "width", "height", "flip")}
        rng = None
        if self.training_augmentations and (record.get("random_crop") or record.get("color_aug")):
            augmentation_seed = (int(digest(["online_augmentation_v1", self.seed, view, draw])[:16], 16)
                                 if draw is not None else random.getrandbits(64))
            rng = random.Random(augmentation_seed)
            view["augmentation_seed"] = augmentation_seed
        return {"pixels": crop_pixels(record, rng=rng), "view_seed": int(digest(view)[:16], 16) % (2**63)}


class CachedDINODataset(Dataset):
    def __init__(self, manifest_path, split="train", validation_fraction=0.02, seed=42):
        if split not in ("train", "validation", "all") or not 0 <= validation_fraction < 1:
            raise ValueError("Invalid split or validation_fraction.")
        self.path = Path(manifest_path).resolve()
        self.manifest = json.loads(self.path.read_text(encoding="utf-8"))
        if self.manifest.get("format") != CACHE_FORMAT:
            raise ValueError("Expected an aligned FLUX.2 / DINOv3 pair manifest.")
        self.records = []
        for record in self.manifest["records"]:
            # Every resolution, repeat, and flip of a source stays in one split.
            value = int(digest([record["source_id"], seed])[:16], 16) / 2**64
            is_val = value < validation_fraction
            if split == "all" or is_val == (split == "validation"):
                self.records.append(record)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        path = self.path.parent / record["cache_file"]
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            meta = handle.metadata() or {}
        if meta.get("format") != CACHE_FORMAT or meta.get("provenance_id") != self.manifest["provenance_id"] or meta.get("view_id") != record["view_id"]:
            raise ValueError(f"Stale or mismatched feature cache: {path}")
        tensors = load_file(str(path))
        validate_pair(tensors, record["width"], record["height"], self.manifest["teacher_dim"])
        return tensors


class ResolutionBatchSampler(Sampler):
    """Shuffle complete homogeneous batches; support per-dataset batch sizes."""

    def __init__(self, dataset, seed=42, shuffle=True, repeats=True):
        self.dataset, self.seed, self.shuffle, self.repeats = dataset, seed, shuffle, repeats
        self.epoch, self.start_batch = 0, 0

    def batches(self):
        groups = defaultdict(list)
        for i, r in enumerate(self.dataset.records):
            groups[(r["height"], r["width"], r["batch_size"])].extend([i] * (r["repeats"] if self.repeats else 1))
        rng = random.Random(self.seed + self.epoch)
        batches = []
        for (_, _, batch_size), ids in sorted(groups.items()):
            if self.shuffle:
                rng.shuffle(ids)
            batches.extend(ids[i:i + batch_size] for i in range(0, len(ids), batch_size))
        if self.shuffle:
            rng.shuffle(batches)
        if getattr(self.dataset, "training_augmentations", False):
            ordinal = 0
            augmented = []
            for batch in batches:
                entries = []
                for index in batch:
                    record = self.dataset.records[index]
                    entries.append((index, self.epoch, ordinal) if record.get("random_crop") or record.get("color_aug") else index)
                    ordinal += 1
                augmented.append(entries)
            batches = augmented
        return batches

    def __iter__(self):
        yield from self.batches()[self.start_batch:]

    def __len__(self):
        return max(0, len(self.batches()) - self.start_batch)
