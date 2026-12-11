"""Visualize canonical geometry and teacher/student patch alignment (V2).

Use an asymmetric synthetic image by default, or a real dataset view including
an imported latent. Writes alignment.png and metrics.json. Needs matplotlib.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from torch.nn import functional as F

from library.latent_dinov3 import (
    LatentDINOEncoder, canonical_encoder_inputs, extract_teacher_features, validate_encoding_geometry,
)
from library.latent_dinov3_data import build_image_plan, crop_pixels, write_json
from train_latent_dinov3 import add_encoding_arguments, autocast, device_and_dtype, load_teacher, load_vae


def diagnostic_pixels(width, height):
    if min(width, height) < 64 or width % 16 or height % 16:
        raise ValueError("Diagnostic dimensions must be >=64 and divisible by 16.")
    y, x = np.mgrid[:height, :width]
    colors = np.array([[230, 45, 35], [35, 190, 65], [35, 80, 225], [240, 200, 35]], dtype=np.uint8)
    regions = (y >= height // 2).astype(int) * 2 + (x >= width // 2)
    image = colors[regions]
    # Asymmetric circles, stripes, and checkerboard distinguish rotations/flips.
    image[(x - width // 4)**2 + (y - height // 4)**2 < (min(width, height) // 10)**2] = [255, 255, 255]
    image[(x > 3 * width // 4) & ((y // 16) % 2 == 0)] = [15, 15, 15]
    checker = ((x // 16 + y // 16) % 2 == 0) & (x < width // 3) & (y > 2 * height // 3)
    image[checker] = [230, 60, 190]
    return torch.from_numpy(image.copy()).permute(2, 0, 1).float() / 255


def alignment_metrics(student, teacher, grid):
    h, w = grid
    s, t = F.normalize(student.float(), dim=-1), F.normalize(teacher.float(), dim=-1)
    if s.shape != t.shape or s.ndim != 2 or s.shape[0] != h * w:
        raise ValueError("Diagnostic requires equal patch sequences matching a known grid.")
    spatial = t.reshape(h, w, -1)
    return {"corresponding_patch_cosine": float((s * t).sum(-1).mean()),
            "horizontal_flip_target_cosine": float((s * spatial.flip(1).reshape_as(t)).sum(-1).mean()),
            "vertical_flip_target_cosine": float((s * spatial.flip(0).reshape_as(t)).sum(-1).mean()),
            "one_patch_shift_target_cosine": float((s * spatial.roll(1, 1).reshape_as(t)).sum(-1).mean())}


def render_alignment(path, pixels, reconstruction, student, teacher, grid):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, w = grid
    s, t = F.normalize(student.float(), dim=-1).cpu(), F.normalize(teacher.float(), dim=-1).cpu()
    fig, axes = plt.subplots(5, 3, figsize=(13, 17), constrained_layout=True)
    axes[0, 0].imshow(pixels.permute(1, 2, 0).cpu().clamp(0, 1))
    axes[0, 0].set_title("Canonical RGB view")
    axes[0, 1].imshow(reconstruction.permute(1, 2, 0).cpu().clamp(0, 1))
    axes[0, 1].set_title("VAE decode of student input")
    panel = axes[0, 2].imshow((s * t).sum(-1).reshape(h, w), vmin=-1, vmax=1, cmap="viridis")
    axes[0, 2].set_title("Corresponding patch cosine")
    fig.colorbar(panel, ax=axes[0, 2], shrink=0.7)
    for row, (yf, xf) in enumerate(((0.25, 0.25), (0.25, 0.75), (0.75, 0.25), (0.75, 0.75)), 1):
        y, x = min(h - 1, int(h * yf)), min(w - 1, int(w * xf))
        anchor = t[y * w + x]
        tm, sm = (t @ anchor).reshape(h, w), (s @ anchor).reshape(h, w)
        axes[row, 0].imshow(tm, vmin=-1, vmax=1, cmap="viridis")
        axes[row, 1].imshow(sm, vmin=-1, vmax=1, cmap="viridis")
        axes[row, 2].imshow((sm - tm).abs(), vmin=0, vmax=1, cmap="magma")
        for col, label in enumerate(("Teacher → teacher", "Teacher → student", "Absolute difference")):
            axes[row, col].set_title(f"{label}, anchor ({x},{y})")
            axes[row, col].plot(x, y, "+", color="red", markersize=10)
    for ax in axes.flat:
        ax.set_axis_off()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--dataset_config", help="Optional real dataset view; omit for asymmetric synthetic diagnostic.")
    parser.add_argument("--sample_index", type=int, default=0)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--mixed_precision", choices=("no", "bf16", "fp16"), default="no")
    parser.add_argument("--seed", type=int, default=42)
    add_encoding_arguments(parser, required=True)
    return parser


@torch.no_grad()
def diagnose(args):
    if not args.vae:
        raise ValueError("--vae is required to visualize the latent reconstruction, including imported latents.")
    device, dtype = device_and_dtype(args)
    print("Loading teacher, VAE, and student", flush=True)
    teacher, dim, mean, std, spec = load_teacher(args, device, dtype)
    vae = load_vae(args, device, dtype)
    student = LatentDINOEncoder.from_pretrained(args.checkpoint, device).eval()
    if dim != student.config.teacher_dim:
        raise ValueError("Diagnostic teacher feature dimension differs from student; use its training teacher.")
    record = None
    if args.dataset_config:
        plan = build_image_plan(args.dataset_config, allow_remote=not args.local_files_only, progress=print)
        if not 0 <= args.sample_index < len(plan):
            raise ValueError("sample_index is outside the dataset plan.")
        record = plan[args.sample_index]
        pixels = crop_pixels(record)
    else:
        pixels = diagnostic_pixels(args.width, args.height)
    pixels = pixels[None].to(device)
    mean = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(std, device=device).view(1, 3, 1, 1)
    teacher_pixels, vae_pixels = canonical_encoder_inputs(pixels, mean, std, dtype)
    target = extract_teacher_features(teacher, teacher_pixels, args.teacher_backend)
    if record is not None and "latent_source" in record:
        from library.latent_dinov3_tar import load_cached_latent
        raw = load_cached_latent(record)[None].to(device=device, dtype=dtype)
    else:
        posterior = vae.encode(vae_pixels).latent_dist
        if args.posterior == "mode":
            raw = posterior.mode()
        else:
            generator = torch.Generator(device=device).manual_seed(args.seed)
            raw = posterior.mean + posterior.std * torch.randn(posterior.mean.shape, device=device, dtype=posterior.mean.dtype, generator=generator)
    validate_encoding_geometry(pixels, raw, target)
    with autocast(device, dtype):
        prediction = student(raw.float())
    reconstruction = (vae.decode(raw).sample.float() + 1) / 2
    if reconstruction.shape != pixels.shape:
        raise ValueError("VAE reconstruction changed image dimensions.")
    # A separate reconstruction target helps distinguish VAE information loss
    # from student error; it is not a hard lower bound on achievable loss.
    decoded_teacher_pixels, _ = canonical_encoder_inputs(reconstruction.clamp(0, 1), mean, std, dtype)
    decoded_target = extract_teacher_features(teacher, decoded_teacher_pixels, args.teacher_backend)
    metrics = alignment_metrics(prediction["patch_tokens"][0], target["patch_tokens"][0], prediction["grid_size"])
    metrics.update(cls_cosine=float(F.cosine_similarity(prediction["cls_token"].float(), target["cls_token"].float()).mean()),
                   decoded_vs_original_patch_cosine=float(F.cosine_similarity(decoded_target["patch_tokens"].float(), target["patch_tokens"].float(), dim=-1).mean()),
                   encoder_version=student.config.encoder_version, teacher=spec, grid_size=prediction["grid_size"],
                   source=record["source"] if record else "asymmetric synthetic pattern")
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    render_alignment(output / "alignment.png", pixels[0], reconstruction[0], prediction["patch_tokens"][0], target["patch_tokens"][0], prediction["grid_size"])
    write_json(output / "metrics.json", metrics)
    print(json.dumps({k: v for k, v in metrics.items() if k != "teacher"}, indent=2), flush=True)
    print(f"Wrote {output / 'alignment.png'}", flush=True)


if __name__ == "__main__":
    diagnose(build_parser().parse_args())
