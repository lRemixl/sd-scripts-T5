"""Prepare aligned FLUX.2/DINOv3 pairs, then train a reusable latent feature encoder.

Run `python train_latent_dinov3.py prepare --help` or `... train --help`.
Cached training needs no teacher/VAE; --online_encoding runs both on the fly.
Single CPU/CUDA device.
"""

import argparse
from contextlib import nullcontext
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import torch
from torch.utils.data import DataLoader
from safetensors import safe_open

from library.latent_dinov3 import (
    LatentDINOConfig, LatentDINOEncoder, V2_FIELDS, canonical_encoder_inputs,
    distillation_loss, extract_teacher_features, validate_encoding_geometry,
)
from library.latent_dinov3_data import (
    CACHE_FORMAT, CachedDINODataset, OnlineDINODataset, PlanningProgress, PreparationDataset, ResolutionBatchSampler, build_image_plan,
    collate_preparation, digest, preparation_batches, save_pair, validate_pair, write_json,
)


def model_signature(value):
    """Local replacement detection without reading multi-GB weights a second time."""
    path = Path(value).expanduser()
    if not path.exists():
        return {"id": str(value)}
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file() and
                                               p.suffix in {".json", ".safetensors", ".bin", ".pth", ".pt"})
    return {"path": str(path.resolve()), "files": [
        [str(p.relative_to(path)) if path.is_dir() else p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in files]}


def device_and_dtype(args):
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("This trainer supports CPU and CUDA.")
    dtype = {"no": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[args.mixed_precision]
    if device.type == "cpu" and dtype == torch.float16:
        raise ValueError("Use --mixed_precision no or bf16 on CPU.")
    if device.type == "cuda" and dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU does not support bf16; use fp16 or no.")
    return device, dtype


def autocast(device, dtype):
    return nullcontext() if dtype == torch.float32 else torch.autocast(device.type, dtype=dtype)


def preparation_message(message):
    print(f"[prepare] {message}", flush=True)


def teacher_model_location(args):
    """HF from_pretrained needs a directory/ID, not a single weight file."""
    value = args.teacher_model
    if args.teacher_backend != "hf":
        return value
    path = Path(value).expanduser()
    if path.is_file():
        if path.name not in ("model.safetensors", "pytorch_model.bin"):
            raise ValueError("--teacher_model needs a Hugging Face model directory, or its model.safetensors file. "
                             "For official Meta .pth files use --teacher_backend torch_hub with --teacher_weights.")
        if not (path.parent / "config.json").is_file():
            raise ValueError(f"{path} needs its matching config.json and processor config in {path.parent}; "
                             "a standalone safetensors file does not describe the teacher architecture.")
        return str(path.parent)
    if path.suffix.lower() in (".safetensors", ".pth", ".pt", ".bin"):
        raise FileNotFoundError(f"Teacher checkpoint does not exist: {path}")
    return value


def load_teacher(args, device, dtype):
    location = teacher_model_location(args)
    if args.teacher_backend == "hf":
        from transformers import AutoImageProcessor, AutoModel
        options = {"local_files_only": args.local_files_only}
        if args.teacher_revision:
            options["revision"] = args.teacher_revision
        processor = AutoImageProcessor.from_pretrained(location, **options)
        model = AutoModel.from_pretrained(location, dtype=dtype, **options)
        if getattr(model.config, "model_type", None) != "dinov3_vit" or model.config.patch_size != 16:
            raise ValueError("Use a DINOv3 ViT patch16 teacher, not ConvNeXt or DINOv2.")
        dim = model.config.hidden_size
        mean, std = processor.image_mean, processor.image_std
        if not getattr(processor, "do_normalize", True):
            mean, std = [0.0] * 3, [1.0] * 3
        revision = getattr(model.config, "_commit_hash", None)
    else:
        if not args.teacher_repo or not args.teacher_weights:
            raise ValueError("torch_hub requires --teacher_repo (local DINOv3 checkout) and --teacher_weights.")
        model = torch.hub.load(args.teacher_repo, args.teacher_model, source="local", weights=args.teacher_weights)
        patch = getattr(model, "patch_size", None)
        if patch not in (16, (16, 16)) or not hasattr(model, "forward_features"):
            raise ValueError("Use a DINOv3 ViT patch16 teacher.")
        dim = model.embed_dim
        mean, std = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
        revision = None
        model.to(dtype=dtype)
    if len(mean) != 3 or len(std) != 3 or any(not math.isfinite(v) for v in (*mean, *std)) or min(std) <= 0:
        raise ValueError("Teacher checkpoint must define finite RGB normalization with positive standard deviations.")
    model.requires_grad_(False).eval().to(device=device)
    spec = {"backend": args.teacher_backend, "model": model_signature(location),
            "revision": revision or args.teacher_revision,
            "weights": model_signature(args.teacher_weights) if args.teacher_weights else None,
            "mean": list(mean), "std": list(std), "dim": int(dim), "patch_size": 16,
            "features": "final_normalized_patch_and_cls"}
    return model, int(dim), mean, std, spec


def load_vae(args, device, dtype):
    try:
        from diffusers import AutoencoderKLFlux2
    except ImportError as exc:
        raise ImportError("Preparation requires Diffusers with AutoencoderKLFlux2 support.") from exc
    options = {"torch_dtype": dtype, "local_files_only": args.local_files_only}
    if args.vae_revision:
        options["revision"] = args.vae_revision
    if args.vae_subfolder:
        options["subfolder"] = args.vae_subfolder
    if Path(args.vae).is_file():
        if not args.vae_config:
            raise ValueError("A single-file VAE needs --vae_config pointing to its Diffusers config directory.")
        vae = AutoencoderKLFlux2.from_single_file(args.vae, config=args.vae_config, **options)
    else:
        vae = AutoencoderKLFlux2.from_pretrained(args.vae, **options)
    # Preserve Diffusers' fp32-sensitive modules: no blanket dtype cast here.
    vae.requires_grad_(False).eval().to(device=device)
    if vae.config.latent_channels != 32 or 2 ** (len(vae.config.block_out_channels) - 1) != 8:
        raise ValueError("Expected raw 32-channel FLUX.2 VAE with spatial downsampling factor 8.")
    return vae


def encoding_provenance(args, dtype, teacher_spec, vae):
    return {"teacher": teacher_spec, "vae": model_signature(args.vae) if args.vae else None,
            "vae_config": model_signature(args.vae_config) if args.vae_config else None,
            "vae_revision": (getattr(vae.config, "_commit_hash", None) if vae is not None else None) or args.vae_revision,
            "vae_subfolder": args.vae_subfolder, "posterior": args.posterior, "seed": args.seed,
            "compute_dtype": str(dtype), "cache_dtype": "bfloat16", "geometry": "exif_rgb_center_crop_lanczos_v1",
            "latent_space": "raw_unpacked_32ch_stride8"}


def provenance_differences(previous, current, prefix=""):
    """List changed field paths, without dumping model metadata or credentials."""
    if isinstance(previous, dict) and isinstance(current, dict):
        result = []
        for key in sorted(set(previous) | set(current)):
            path = f"{prefix}.{key}" if prefix else key
            if key not in previous or key not in current:
                result.append(path)
            else:
                result.extend(provenance_differences(previous[key], current[key], path))
        return result
    return [] if previous == current else [prefix]


def check_init_provenance(previous, manifest, allow_mismatch=False, resume=False):
    if previous.get("cache_provenance_id") == manifest["provenance_id"]:
        return
    changes = provenance_differences(previous.get("cache_provenance", {}), manifest["provenance"])
    details = ", ".join(changes) or "provenance ID (full previous metadata unavailable)"
    message = f"Checkpoint and current teacher/VAE provenance differ. Changed fields: {details}."
    if allow_mismatch and not resume:
        print(f"[init] {message} Continuing weight initialization as explicitly requested; optimizer starts fresh.", flush=True)
        return
    hint = (" Exact resume requires identical provenance; use --init_from for a new stage." if resume else
            " Paths, file timestamps, compute dtype, seed, and posterior mode also affect this ID. "
            "For intentional weight transfer, use --init_from with --allow_init_provenance_mismatch. "
            "Student architecture and feature dimensions must still match.")
    raise ValueError(message + hint)


class OnlineEncoding:
    def __init__(self, args, device, dtype):
        self.args, self.device, self.dtype = args, device, dtype
        print("[online] Loading frozen DINOv3 and FLUX.2 VAE", flush=True)
        self.teacher, self.dim, mean, std, spec = load_teacher(args, device, dtype)
        self.vae = load_vae(args, device, dtype)
        for module in (self.teacher, self.vae):
            module.requires_grad_(False).eval()
        self.mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device).view(1, 3, 1, 1)
        self.provenance = encoding_provenance(args, dtype, spec, self.vae)

    @torch.no_grad()
    def __call__(self, batch, training=True):
        result = {k: [] for k in ("latents", "patch_tokens", "cls_token")}
        pixels = batch["pixels"]
        for start in range(0, pixels.shape[0], self.args.encoding_batch_size):
            end = start + self.args.encoding_batch_size
            view = pixels[start:end].to(self.device, non_blocking=True)
            teacher_pixels, vae_pixels = canonical_encoder_inputs(view, self.mean, self.std, self.dtype)
            features = extract_teacher_features(self.teacher, teacher_pixels, self.args.teacher_backend)
            posterior = self.vae.encode(vae_pixels).latent_dist
            if self.args.posterior == "mode":
                raw = posterior.mode()
            elif training:
                raw = posterior.mean + posterior.std * torch.randn_like(posterior.mean)
            else:
                # Stable validation noise, independent of chunk size and visits.
                noise = []
                for seed in batch["view_seed"][start:end].tolist():
                    generator = torch.Generator(device=self.device).manual_seed((seed + self.args.seed) % (2**63))
                    noise.append(torch.randn(posterior.mean.shape[1:], device=self.device, dtype=posterior.mean.dtype, generator=generator))
                raw = posterior.mean + posterior.std * torch.stack(noise)
            validate_encoding_geometry(view, raw, features)
            result["latents"].append(raw.float())
            for key in features:
                result[key].append(features[key].float())
        return {k: torch.cat(v) for k, v in result.items()}


def training_batch(batch, device, online=None, training=True):
    if online is not None:
        return online(batch, training=training)
    return {k: v.to(device=device, dtype=torch.float32, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def prepare(args):
    preparation_message(f"Starting preparation; dataset={args.dataset_config}")
    skip_existing = args.skip_existing or args.skip_existing_fast
    device, dtype = device_and_dtype(args)
    location = teacher_model_location(args)  # fail fast before a large dataset scan
    if location != args.teacher_model:
        preparation_message(f"Using Hugging Face model directory beside weights: {location}")
    preparation_message(f"Planning inputs on CPU; device={device}, cache_batch_size={args.cache_batch_size}, "
                        f"cache_num_workers={args.cache_num_workers} (workers start after planning)")
    plan = build_image_plan(args.dataset_config, args.batch_size, allow_remote=not args.local_files_only,
                            progress=preparation_message)
    needs_vae = any("latent_source" not in record for record in plan)
    has_cached = any("latent_source" in record for record in plan)
    if needs_vae and not args.vae:
        raise ValueError("--vae is required for image-only subsets; latent TAR subsets do not need a VAE.")
    preparation_message(f"Loading DINOv3 teacher: {location}")
    teacher, dim, mean, std, teacher_spec = load_teacher(args, device, dtype)
    preparation_message(f"Teacher ready; feature dimension={dim}")
    preparation_message(f"Loading VAE: {args.vae}" if needs_vae else "All latents supplied by TARs; no VAE will be loaded")
    vae = load_vae(args, device, dtype) if needs_vae else None
    provenance = encoding_provenance(args, dtype, teacher_spec, vae)
    if has_cached:
        provenance["cached_latents"] = "external_raw_npz_with_explicit_geometry_v1"
        if not needs_vae:
            provenance["posterior"] = "external_cache"
    provenance_id = digest(provenance)
    root = Path(args.cache_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    records, unique = [], {}
    status = PlanningProgress(preparation_message)
    status.update(f"Building view identities for {len(plan):,} planned views", force=True)
    for index, record in enumerate(plan, 1):
        view_id = digest({k: record[k] for k in ("source_signature", "width", "height", "flip",
                                               "latent_source", "latent_signature", "cached_geometry") if k in record})
        record = {**record, "view_id": view_id,
                  "cache_file": f"pairs/{provenance_id[:20]}/{view_id}.safetensors"}
        records.append(record)
        unique.setdefault(view_id, record)
        status.update(f"Building view identities: {index:,}/{len(plan):,}")
    mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)
    total, done, pending = len(unique), 0, []
    status.update(f"Checking {total:,} unique views for existing pair caches", force=True)
    if args.skip_existing_fast:
        preparation_message("Fast reuse: checking file presence only; existing pair contents will not be opened or validated")
    for index, record in enumerate(unique.values(), 1):
        path = root / record["cache_file"]
        if skip_existing and path.is_file():
            if not args.skip_existing_fast:
                # Default: validate metadata and full tensor contents before reuse.
                from safetensors.torch import load_file
                with safe_open(str(path), framework="pt", device="cpu") as handle:
                    meta = handle.metadata() or {}
                if meta.get("format") != CACHE_FORMAT or meta.get("provenance_id") != provenance_id or meta.get("view_id") != record["view_id"]:
                    raise ValueError(f"Mismatched existing pair cache: {path}")
                validate_pair(load_file(str(path)), record["width"], record["height"], dim)
            done += 1
        else:
            pending.append(record)
        status.update(f"Checking pair caches: {index:,}/{total:,}; {done:,} reusable, {len(pending):,} pending")
    status.update(f"Cache check complete: {done:,} reusable, {len(pending):,} pending", force=True)
    if pending:
        preparation_message(f"Starting cache batches; waiting for first batch ({args.cache_num_workers} CPU workers; "
                            f"up to {args.cache_batch_size} views per batch)")
    loader = DataLoader(PreparationDataset(pending), batch_sampler=preparation_batches(pending, args.cache_batch_size),
                        collate_fn=collate_preparation, num_workers=args.cache_num_workers,
                        pin_memory=device.type == "cuda")
    for batch_records, pixels, cached_latents in loader:
        pixels = pixels.to(device, non_blocking=True)
        if done == total - len(pending):
            preparation_message(f"First batch ready: {len(batch_records)} views, "
                                f"{pixels.shape[-1]}x{pixels.shape[-2]}; encoding DINO targets")
        # No teacher processor resize/crop: both branches see matching pixels.
        teacher_pixels, vae_pixels = canonical_encoder_inputs(pixels, mean_t, std_t, dtype)
        features = extract_teacher_features(teacher, teacher_pixels, args.teacher_backend)
        if "latent_source" in batch_records[0]:
            raw = cached_latents
        else:
            posterior = vae.encode(vae_pixels).latent_dist
            if args.posterior == "mode":
                raw = posterior.mode()
            else:
                # One RNG stream per view makes sampling independent of batch
                # size, worker count, order, and which views were skipped.
                noise = []
                for record in batch_records:
                    generator = torch.Generator(device=device).manual_seed((int(record["view_id"][:16], 16) + args.seed) % (2**63))
                    noise.append(torch.randn(posterior.mean.shape[1:], device=device, dtype=posterior.mean.dtype, generator=generator))
                raw = posterior.mean + posterior.std * torch.stack(noise)
        validate_encoding_geometry(pixels, raw, features)
        for index, record in enumerate(batch_records):
            path = root / record["cache_file"]
            tensors = {"latents": raw[index], **{k: v[index] for k, v in features.items()}}
            save_pair(path, tensors, record, provenance_id, dim)
        previous, done = done, done + len(batch_records)
        if previous == 0 or done // args.log_every != previous // args.log_every or done == total:
            print(f"Prepared {done}/{total} unique views (batch {len(batch_records)})", flush=True)
    if not pending:
        print(f"Reused {done}/{total} cached views", flush=True)
    write_json(manifest_path, {"format": CACHE_FORMAT, "provenance": provenance, "provenance_id": provenance_id,
                               "teacher_dim": dim, "dataset_config": str(Path(args.dataset_config).resolve()), "records": records})
    print(f"Aligned cache manifest: {manifest_path}", flush=True)


def loss_options(args):
    return {"patch_weight": args.patch_loss_weight, "cls_weight": args.cls_loss_weight,
            "magnitude_weight": args.magnitude_loss_weight, "relation_weight": args.relation_loss_weight,
            "relation_tokens": args.relation_tokens}


def make_loader(dataset, sampler, args):
    return DataLoader(dataset, batch_sampler=sampler, num_workers=args.num_workers,
                      pin_memory=torch.device(args.device).type == "cuda",
                      persistent_workers=args.num_workers > 0,
                      generator=torch.Generator().manual_seed(args.seed))


@torch.no_grad()
def evaluate(model, loader, device, dtype, args, online=None):
    model.eval()
    sums, count, by_resolution = {}, 0, {}
    for i, batch in enumerate(loader):
        if args.validation_batches and i >= args.validation_batches:
            break
        batch = training_batch(batch, device, online, training=False)
        with autocast(device, dtype):
            pred = model(batch["latents"])
            loss, metrics = distillation_loss(pred, batch, **loss_options(args))
        n = batch["latents"].shape[0]
        count += n
        resolution = f"{batch['latents'].shape[-1] * 8}x{batch['latents'].shape[-2] * 8}"
        bucket = by_resolution.setdefault(resolution, {"samples": 0, "sums": {}})
        bucket["samples"] += n
        for key, value in {"loss": loss, **metrics}.items():
            sums[key] = sums.get(key, 0.0) + float(value) * n
            bucket["sums"][key] = bucket["sums"].get(key, 0.0) + float(value) * n
    model.train()
    if not count:
        return {}
    return {**{k: v / count for k, v in sums.items()}, "by_resolution": {
        key: {"samples": bucket["samples"], **{k: v / bucket["samples"] for k, v in bucket["sums"].items()}}
        for key, bucket in by_resolution.items()}}


def learning_rate(step, args):
    if step < args.warmup_steps:
        return args.learning_rate * (step + 1) / max(1, args.warmup_steps)
    if args.lr_scheduler == "constant":
        return args.learning_rate
    progress = min(1.0, max(0.0, (step - args.warmup_steps) / max(1, args.max_train_steps - args.warmup_steps)))
    if args.lr_scheduler == "linear":
        decay = 1 - progress
    elif args.lr_scheduler == "cosine":
        decay = 0.5 * (1 + math.cos(math.pi * progress))
    else:
        raise ValueError(f"Unknown lr_scheduler: {args.lr_scheduler}")
    return args.learning_rate * (args.min_lr_ratio + (1 - args.min_lr_ratio) * decay)


def train(args):
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise ValueError("This is a single-device trainer; do not launch it with multi-process torchrun/accelerate.")
    if args.allow_init_provenance_mismatch and (not args.init_from or args.resume):
        raise ValueError("--allow_init_provenance_mismatch requires --init_from and cannot be used with --resume.")
    device, dtype = device_and_dtype(args)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    online = None
    if args.online_encoding:
        if args.cache_manifest or not args.dataset_config or not args.teacher_model or not args.vae:
            raise ValueError("--online_encoding requires --dataset_config, --teacher_model and --vae, without --cache_manifest.")
        if args.encoding_batch_size <= 0:
            raise ValueError("encoding_batch_size must be positive.")
        teacher_model_location(args)
        plan = build_image_plan(args.dataset_config, args.batch_size, allow_remote=not args.local_files_only,
                                progress=lambda message: print(f"[online] {message}", flush=True), online_encoding=True)
        if any("latent_source" in r for r in plan):
            raise ValueError("Online VAE encoding needs image-only subsets; remove latent_tar/downloaded_huggingface_tar.")
        online = OnlineEncoding(args, device, dtype)
        manifest = {"format": "flux2_dinov3_online_v1", "provenance": online.provenance,
                    "provenance_id": digest(online.provenance), "teacher_dim": online.dim, "records": plan}
        manifest_hash = digest(manifest)
        dataset = OnlineDINODataset(plan, manifest, "train", args.validation_fraction, args.seed)
        validation = OnlineDINODataset(plan, manifest, "validation", args.validation_fraction, args.seed)
    else:
        if not args.cache_manifest or args.dataset_config:
            raise ValueError("Cached training requires --cache_manifest; use --online_encoding with --dataset_config.")
        manifest_path = Path(args.cache_manifest).resolve()
        manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        dataset = CachedDINODataset(manifest_path, "train", args.validation_fraction, args.seed)
        validation = CachedDINODataset(manifest_path, "validation", args.validation_fraction, args.seed)
    if not len(dataset):
        raise ValueError("Empty training split; reduce validation_fraction or add images.")
    if args.validation_fraction and not len(validation):
        raise ValueError("Empty validation split; add images, increase validation_fraction, or explicitly set it to 0.")
    config = asdict(LatentDINOConfig(teacher_dim=dataset.manifest["teacher_dim"]))
    for key in config:
        if getattr(args, key, None) is not None:
            config[key] = getattr(args, key)
    resume = None
    if args.resume:
        resume = torch.load(args.resume, map_location="cpu", weights_only=True)
        weights_path = Path(args.resume).parent / resume["weights_file"]
    else:
        weights_path = Path(args.init_from) if args.init_from else None
    if weights_path:
        v2_options = {key: getattr(args, key) for key in V2_FIELDS if getattr(args, key) is not None}
        model = LatentDINOEncoder.from_pretrained(weights_path, encoder_version=args.encoder_version,
                                                 **v2_options)
        with safe_open(str(weights_path), framework="pt", device="cpu") as handle:
            prior = json.loads(handle.metadata()["provenance"])
        check_init_provenance(prior, dataset.manifest, args.allow_init_provenance_mismatch, resume=bool(resume))
        requested = LatentDINOConfig(**config)
        for key in config:
            if getattr(args, key, None) is not None and getattr(requested, key) != getattr(model.config, key):
                raise ValueError(f"Checkpoint architecture/normalization mismatch: {key}")
        if model.config.teacher_dim != dataset.manifest["teacher_dim"]:
            raise ValueError("Checkpoint teacher feature dimension mismatch.")
    else:
        model = LatentDINOEncoder(LatentDINOConfig(**config))
    model.to(device)
    model.gradient_checkpointing = args.gradient_checkpointing
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and dtype == torch.float16)
    sampler = ResolutionBatchSampler(dataset, args.seed)
    loader = make_loader(dataset, sampler, args)
    val_loader = make_loader(validation, ResolutionBatchSampler(validation, args.seed, shuffle=False, repeats=False), args)
    schedule = {k: getattr(args, k) for k in ("seed", "learning_rate", "weight_decay", "warmup_steps", "max_train_steps",
                "min_lr_ratio", "lr_scheduler", "gradient_accumulation_steps", "validation_fraction", "max_grad_norm", "mixed_precision")}
    schedule.update(loss_options(args))
    if online is not None:
        schedule.update(input_mode="online", encoding_batch_size=args.encoding_batch_size)
    step, epoch, batch_index = 0, 0, 0
    if resume:
        previous_schedule = dict(resume["schedule"])
        previous_schedule.setdefault("lr_scheduler", "cosine")  # pre-selector checkpoints always used cosine
        if resume["manifest_hash"] != manifest_hash or previous_schedule != schedule:
            raise ValueError("Resume requires the same cache manifest, split, losses and optimizer schedule; use --init_from for a new stage.")
        optimizer.load_state_dict(resume["optimizer"])
        scaler.load_state_dict(resume["scaler"])
        step, epoch, batch_index = resume["step"], resume["epoch"], resume["batch_index"]
        torch.set_rng_state(resume["torch_rng"])
        random.setstate(resume["python_rng"])
        if device.type == "cuda" and resume.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(resume["cuda_rng"])
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if online is not None:
        write_json(output / "online_dataset_manifest.json", dataset.manifest)
    provenance = {"cache_provenance_id": dataset.manifest["provenance_id"],
                  "cache_manifest_hash": manifest_hash, "cache_provenance": dataset.manifest["provenance"]}
    write_json(output / "training_config.json", {"arguments": vars(args), "model": asdict(model.config),
                                                **provenance})
    print(f"Student: {sum(p.numel() for p in model.parameters()):,} parameters; train={len(dataset)}, validation={len(validation)} views", flush=True)

    def save():
        name = f"{args.output_name}-{step:07d}"
        model.save_pretrained(output / f"{name}.safetensors", provenance)
        state = {"weights_file": f"{name}.safetensors", "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                 "step": step, "epoch": epoch, "batch_index": batch_index, "manifest_hash": manifest_hash,
                 "schedule": schedule, "torch_rng": torch.get_rng_state(), "python_rng": random.getstate(),
                 "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None}
        tmp = output / f"{name}.state.tmp"
        torch.save(state, tmp)
        tmp.replace(output / f"{name}.state.pt")

    sampler.epoch, sampler.start_batch = epoch, batch_index
    iterator = iter(loader)
    model.train()
    started = time.monotonic()
    skipped_updates = 0
    while step < args.max_train_steps:
        optimizer.zero_grad(set_to_none=True)
        metrics_sum = {}
        for _ in range(args.gradient_accumulation_steps):
            try:
                batch = next(iterator)
            except StopIteration:
                epoch += 1
                batch_index = 0
                sampler.epoch, sampler.start_batch = epoch, 0
                iterator = iter(loader)
                batch = next(iterator)
            batch_index += 1
            batch = training_batch(batch, device, online)
            with autocast(device, dtype):
                pred = model(batch["latents"])
                loss, metrics = distillation_loss(pred, batch, **loss_options(args))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}; no checkpoint was written for this update.")
            scaler.scale(loss / args.gradient_accumulation_steps).backward()
            for key, value in {"loss": loss.detach(), **metrics}.items():
                metrics_sum[key] = metrics_sum.get(key, 0.0) + float(value) / args.gradient_accumulation_steps
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        if not torch.isfinite(grad_norm):
            if not scaler.is_enabled():
                raise FloatingPointError(f"Nonfinite gradients at step {step}.")
            # GradScaler must lower its scale, but a skipped optimizer update
            # must not advance the successful-step count or LR schedule.
            scaler.step(optimizer)
            scaler.update()
            skipped_updates += 1
            if skipped_updates >= 50:
                raise FloatingPointError("50 consecutive fp16 overflows; use bf16/no or reduce learning rate.")
            print(f"Skipped fp16 overflow at step {step}; new scale={scaler.get_scale()}", flush=True)
            continue
        skipped_updates = 0
        for group in optimizer.param_groups:
            group["lr"] = learning_rate(step, args)
        scaler.step(optimizer)
        scaler.update()
        step += 1
        if step % args.log_every == 0 or step == 1 or step == args.max_train_steps:
            report = {"step": step, "epoch": epoch, "seconds": round(time.monotonic() - started, 2),
                      "lr": optimizer.param_groups[0]["lr"], **metrics_sum}
            print(json.dumps(report), flush=True)
            with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(report) + "\n")
        if len(validation) and args.validate_every and (step % args.validate_every == 0 or step == args.max_train_steps):
            report = {"step": step, "validation": evaluate(model, val_loader, device, dtype, args, online)}
            print(json.dumps(report), flush=True)
            with (output / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(report) + "\n")
        if step % args.save_every == 0 or step == args.max_train_steps:
            save()


def add_encoding_arguments(prep, required=False):
    prep.add_argument("--teacher_model", required=required, help="HF model ID/directory, or local torch.hub entrypoint name.")
    prep.add_argument("--teacher_backend", choices=("hf", "torch_hub"), default="hf")
    prep.add_argument("--teacher_revision")
    prep.add_argument("--teacher_repo", help="Local facebookresearch/dinov3 checkout (torch_hub backend).")
    prep.add_argument("--teacher_weights", help="Local official .pth weights (torch_hub backend).")
    prep.add_argument("--vae", help="FLUX.2 VAE directory/model ID/checkpoint; required only for image-only subsets.")
    prep.add_argument("--vae_subfolder", default=None, help="Use 'vae' for a full FLUX.2 Diffusers repository.")
    prep.add_argument("--vae_revision")
    prep.add_argument("--vae_config", help="Diffusers config directory for --vae single-file loading.")
    prep.add_argument("--local_files_only", action="store_true")
    prep.add_argument("--posterior", choices=("mode", "sample"), default="mode")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Cache aligned raw VAE latents and frozen DINOv3 targets.")
    prep.add_argument("--dataset_config", required=True)
    prep.add_argument("--cache_dir", required=True)
    add_encoding_arguments(prep, required=True)
    prep.add_argument("--skip_existing", action="store_true", help="Reuse existing pair files after validating metadata, shapes, and finite values.")
    prep.add_argument("--skip_existing_fast", action="store_true",
                      help="Implies --skip_existing; trust existing pair files by presence only, without opening or validating them.")
    prep.add_argument("--batch_size", type=int, default=4, help="Default TRAIN batch size when absent from dataset config.")
    prep.add_argument("--cache_batch_size", type=int, default=4, help="Maximum preparation batch size; grouped by resolution and latent source type.")
    prep.add_argument("--cache_num_workers", type=int, default=0, help="CPU workers for preparation image/NPZ reads.")
    fit = commands.add_parser("train", help="Train from a cache manifest or encode image batches online.")
    fit.add_argument("--cache_manifest")
    fit.add_argument("--online_encoding", action="store_true", help="Run frozen DINOv3 and VAE on each image batch during training.")
    fit.add_argument("--dataset_config", help="Image dataset TOML for --online_encoding.")
    fit.add_argument("--batch_size", type=int, default=4, help="Default online training batch size; dataset settings take precedence.")
    fit.add_argument("--encoding_batch_size", type=int, default=4, help="Maximum images per frozen DINO/VAE forward; independent of student batch size.")
    add_encoding_arguments(fit)
    fit.add_argument("--output_dir", required=True)
    fit.add_argument("--output_name", default="latent_dinov3")
    initial = fit.add_mutually_exclusive_group()
    initial.add_argument("--init_from", help="Student safetensors for a new training/resolution stage; reset optimizer.")
    initial.add_argument("--resume", help="Exact .state.pt resume, alongside its student safetensors.")
    fit.add_argument("--encoder_version", choices=("v2",), default="v2",
                     help="This release supports only the V2 latent DINO encoder.")
    fit.add_argument("--v2_context_grids", type=int, nargs="+", default=None, help="V2 multi-scale memory grids, default 8 16 32.")
    fit.add_argument("--v2_summary_tokens", type=int, default=None, help="Learned full-dense attention-pooling queries, default 64.")
    fit.add_argument("--v2_readout_depth", type=int, default=None, help="Extra gated dense readouts, default 1.")
    fit.add_argument("--v2_mlp_ratio", type=int, default=None, help="Expansion in new V2 branches, default 2.")
    fit.add_argument("--allow_init_provenance_mismatch", action="store_true",
                     help="With --init_from only, allow teacher/VAE provenance changes for a new stage; log changed fields. Architecture checks remain enforced.")
    for field in ("width", "heads", "context_depth", "readout_depth", "context_grid", "mlp_ratio"):
        fit.add_argument(f"--{field}", type=int, default=None)
    fit.add_argument("--latent_scale", type=float, default=None)
    fit.add_argument("--latent_shift", type=float, default=None)
    fit.add_argument("--gradient_checkpointing", action="store_true")
    fit.add_argument("--learning_rate", type=float, default=2e-4)
    fit.add_argument("--lr_scheduler", choices=("cosine", "linear", "constant"), default="cosine",
                     help="LR after linear warmup: cosine/linear decay to min_lr_ratio, or constant at learning_rate.")
    fit.add_argument("--weight_decay", type=float, default=0.01)
    fit.add_argument("--warmup_steps", type=int, default=500, help="Linear warmup optimizer steps for every scheduler; 0 disables warmup.")
    fit.add_argument("--max_train_steps", type=int, default=20000)
    fit.add_argument("--min_lr_ratio", type=float, default=0.1, help="Final/base LR ratio for cosine and linear; unused by constant.")
    fit.add_argument("--max_grad_norm", type=float, default=1.0)
    fit.add_argument("--gradient_accumulation_steps", type=int, default=1)
    fit.add_argument("--patch_loss_weight", type=float, default=1.0)
    fit.add_argument("--cls_loss_weight", type=float, default=0.25)
    fit.add_argument("--magnitude_loss_weight", type=float, default=0.1)
    fit.add_argument("--relation_loss_weight", type=float, default=0.1)
    fit.add_argument("--relation_tokens", type=int, default=128)
    fit.add_argument("--validation_fraction", type=float, default=0.02)
    fit.add_argument("--validate_every", type=int, default=500)
    fit.add_argument("--validation_batches", type=int, default=0, help="0 evaluates the whole held-out split.")
    fit.add_argument("--save_every", type=int, default=1000)
    fit.add_argument("--num_workers", type=int, default=0)
    for sub in (prep, fit):
        sub.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        sub.add_argument("--mixed_precision", choices=("no", "bf16", "fp16"), default="bf16" if torch.cuda.is_available() else "no")
        sub.add_argument("--seed", type=int, default=42)
        sub.add_argument("--log_every", type=int, default=20)
    return parser


def main():
    args = build_parser().parse_args()
    for name in ("log_every", "batch_size", "cache_batch_size", "max_train_steps", "save_every", "gradient_accumulation_steps"):
        if getattr(args, name, 1) <= 0:
            raise ValueError(f"--{name} must be positive.")
    if args.command == "train":
        if args.num_workers < 0 or args.warmup_steps < 0 or args.validate_every < 0 or args.validation_batches < 0:
            raise ValueError("Worker, warmup, and validation counts cannot be negative.")
        if not 0 <= args.min_lr_ratio <= 1 or args.learning_rate <= 0 or args.max_grad_norm <= 0 or args.weight_decay < 0:
            raise ValueError("Invalid optimizer settings.")
        train(args)
    else:
        if args.cache_num_workers < 0:
            raise ValueError("cache_num_workers cannot be negative.")
        prepare(args)


if __name__ == "__main__":
    main()
