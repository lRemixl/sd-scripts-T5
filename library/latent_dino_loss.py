"""Frozen latent DINO loss shared by native RF SDXL fine-tuning and LoRA."""

from contextlib import nullcontext
import math

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from library.latent_dinov3 import LatentDINOEncoder


def add_arguments(parser):
    group = parser.add_argument_group("Latent DINO RF perceptual loss")
    group.add_argument("--latent_dino_encoder", help="Frozen V2 latent-DINO safetensors; only loaded if weight > 0.")
    group.add_argument("--latent_dino_weight", type=float, default=0.0)
    group.add_argument("--latent_dino_patch_weight", type=float, default=1.0)
    group.add_argument("--latent_dino_cls_weight", type=float, default=0.0)
    group.add_argument("--latent_dino_sigma_min", type=float, default=0.0)
    group.add_argument("--latent_dino_sigma_max", type=float, default=0.6, help="Exclusive upper cutoff on actual RF sigma, not timestep index.")
    group.add_argument("--latent_dino_schedule", choices=("constant", "signal_power", "cutoff_power"), default="signal_power")
    group.add_argument("--latent_dino_sigma_power", type=float, default=2.0)
    group.add_argument("--latent_dino_batch_size", type=int, default=1, help="Maximum active images per frozen encoder call.")
    group.add_argument("--latent_dino_checkpointing", action="store_true", help="Recompute predicted-feature encoder in backward to reduce saved activations.")


def enabled(args):
    return float(getattr(args, "latent_dino_weight", 0.0)) > 0


def validate_args(args, is_sdxl=True):
    for key in ("latent_dino_weight", "latent_dino_patch_weight", "latent_dino_cls_weight", "latent_dino_sigma_power"):
        value = float(getattr(args, key, {"latent_dino_patch_weight": 1, "latent_dino_sigma_power": 2}.get(key, 0)))
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative.")
    if not enabled(args):
        return
    if not is_sdxl or not getattr(args, "flow_model", False) or getattr(args, "l2p_sdxl", False):
        raise ValueError("Latent DINO loss requires native latent RF SDXL training.")
    if getattr(args, "latent_channels", None) not in (None, 32):
        raise ValueError("Latent DINO loss requires 32-channel raw FLUX.2-compatible latents.")
    if not getattr(args, "latent_dino_encoder", None):
        raise ValueError("Positive latent_dino_weight requires --latent_dino_encoder.")
    lo, hi = args.latent_dino_sigma_min, args.latent_dino_sigma_max
    if not (0 <= lo < hi <= 1) or args.latent_dino_batch_size <= 0:
        raise ValueError("Require 0 <= latent_dino_sigma_min < sigma_max <= 1 and positive batch size.")
    if args.latent_dino_patch_weight + args.latent_dino_cls_weight <= 0:
        raise ValueError("At least one latent DINO feature weight must be positive.")
    for name in ("do_signal_correction_v5", "tdm", "flow_grpo", "masked_loss", "do_signal_correction_noise_v3",
                 "self_flow_single_network"):
        if getattr(args, name, False):
            raise ValueError(f"Latent DINO loss does not support {name}; use the standard linear RF objective.")
    if getattr(args, "unroll_steps", 0):
        raise ValueError("Latent DINO loss does not support unrolled training.")


def sigma_weights(sigmas, args):
    s = sigmas.detach().float().reshape(-1)
    if not torch.isfinite(s).all() or torch.any((s < 0) | (s > 1)):
        raise ValueError("Expected actual finite RF sigmas in [0,1].")
    active = (s >= args.latent_dino_sigma_min) & (s < args.latent_dino_sigma_max)
    if args.latent_dino_schedule == "constant":
        weight = torch.ones_like(s)
    elif args.latent_dino_schedule == "signal_power":
        weight = (1 - s).pow(args.latent_dino_sigma_power)
    else:
        weight = (1 - s / args.latent_dino_sigma_max).clamp_min(0).pow(args.latent_dino_sigma_power)
    return weight * active


class LatentDINOLoss:
    def __init__(self, args, device, dtype, model_scale, model_shift, encoder=None):
        self.args, self.device, self.dtype = args, device, dtype
        if not math.isfinite(model_scale) or model_scale <= 0 or not math.isfinite(model_shift):
            raise ValueError("Invalid diffusion model latent scale/shift.")
        self.scale, self.shift = model_scale, model_shift
        if encoder is None:
            # Loading a frozen teacher must not advance the training RNG merely
            # because its modules initialize before checkpoint tensors are read.
            with torch.random.fork_rng(devices=[]):
                encoder = LatentDINOEncoder.from_pretrained(args.latent_dino_encoder)
        if encoder.config.encoder_version != "v2":
            raise ValueError("Latent DINO loss supports only the V2 encoder.")
        if torch.count_nonzero(encoder.stem[0].weight.detach()).item() == 0:
            raise ValueError(
                "Frozen V2 latent DINO encoder has an all-zero input stem; its features cannot depend on "
                "input latents, so this checkpoint cannot supply a perceptual training gradient."
            )
        self.encoder = encoder.to(device)
        self.encoder.eval().requires_grad_(False)

    def encode(self, raw):
        context = nullcontext() if self.dtype == torch.float32 else torch.autocast(self.device.type, dtype=self.dtype)
        with context:
            output = self.encoder(raw)
        return output["patch_tokens"].float(), output["cls_token"].float()

    def __call__(self, noisy, velocity, clean, sigmas, sample_weights=None):
        if noisy.shape != clean.shape or velocity.shape != clean.shape or clean.ndim != 4 or clean.shape[1] != 32:
            raise ValueError("Latent DINO loss requires matching [B,32,H,W] RF tensors.")
        weights = sigma_weights(sigmas, self.args).to(velocity.device)
        if weights.numel() != clean.shape[0]:
            raise ValueError("Sigma batch size differs from latent batch size.")
        indices = torch.nonzero(weights > 0, as_tuple=False).flatten()
        zero = velocity.new_zeros((), dtype=torch.float32)
        if indices.numel() == 0:
            return zero, {"latent_dino/weighted": zero, "latent_dino/active_fraction": zero}
        if sample_weights is None:
            sample_weights = torch.ones_like(weights)
        else:
            sample_weights = sample_weights.detach().to(weights).reshape(-1)
        if sample_weights.shape != weights.shape or not torch.isfinite(sample_weights).all() or torch.any(sample_weights < 0):
            raise ValueError("Invalid latent DINO sample weights.")
        total, patch_sum, cls_sum = zero, zero, zero
        for ids in indices.split(self.args.latent_dino_batch_size):
            s = sigmas.detach().float().reshape(-1).to(velocity.device)[ids, None, None, None]
            # Model-space RF x0 = x_sigma - sigma*v. Undo MODEL normalization
            # before the encoder applies its own checkpoint normalization once.
            raw_prediction = (noisy[ids].detach().float() - s * velocity[ids].float()) / self.scale + self.shift
            raw_target = clean[ids].detach().float() / self.scale + self.shift
            with torch.no_grad():
                target_patch, target_cls = self.encode(raw_target)
            if self.args.latent_dino_checkpointing and raw_prediction.requires_grad:
                pred_patch, pred_cls = checkpoint(self.encode, raw_prediction, use_reentrant=False)
            else:
                pred_patch, pred_cls = self.encode(raw_prediction)
            patch = (1 - F.cosine_similarity(pred_patch, target_patch, dim=-1)).mean(dim=1)
            cls = 1 - F.cosine_similarity(pred_cls, target_cls, dim=-1)
            per_item = self.args.latent_dino_patch_weight * patch + self.args.latent_dino_cls_weight * cls
            total = total + (per_item * weights[ids] * sample_weights[ids]).sum()
            patch_sum, cls_sum = patch_sum + patch.detach().sum(), cls_sum + cls.detach().sum()
        # Full-batch denominator: do not amplify rare active low-sigma samples.
        loss = self.args.latent_dino_weight * total / clean.shape[0]
        return loss, {"latent_dino/weighted": loss.detach(),
                      "latent_dino/patch": patch_sum / indices.numel(), "latent_dino/cls": cls_sum / indices.numel(),
                      "latent_dino/active_fraction": weights.new_tensor(indices.numel() / clean.shape[0]),
                      "latent_dino/schedule_mean": weights.mean()}


def training_metadata(args):
    return {"ss_" + key: str(value) for key, value in vars(args).items() if key.startswith("latent_dino_")}
