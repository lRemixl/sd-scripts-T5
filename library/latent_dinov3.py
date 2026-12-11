"""Reusable clean FLUX.2 latent -> DINOv3 ViT feature predictor.

No Diffusers/Transformers dependencies at inference. Inputs are *raw*, unpacked
32-channel posterior latents, not FLUX.2's packed/BN-normalized 128 channels.
"""

from dataclasses import asdict, dataclass, replace
import json
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint
from safetensors import safe_open
from safetensors.torch import load_file, save_file


FORMAT = "flux2_latent_dinov3_v2"
FORMAT_V2 = FORMAT
V2_FIELDS = ("v2_context_grids", "v2_summary_tokens", "v2_readout_depth", "v2_mlp_ratio")


@dataclass(frozen=True)
class LatentDINOConfig:
    teacher_dim: int = 768
    width: int = 512
    heads: int = 8
    context_depth: int = 4
    readout_depth: int = 2
    context_grid: int = 16
    mlp_ratio: int = 4
    latent_channels: int = 32
    vae_stride: int = 8
    teacher_patch_size: int = 16
    latent_shift: float = 0.0760
    latent_scale: float = 0.6043
    encoder_version: str = "v2"
    v2_context_grids: tuple = (8, 16, 32)
    v2_summary_tokens: int = 64
    v2_readout_depth: int = 1
    v2_mlp_ratio: int = 2

    def __post_init__(self):
        if self.latent_channels != 32 or self.vae_stride != 8 or self.teacher_patch_size != 16:
            raise ValueError("V2 requires raw 32-channel /8 latents and a patch-16 DINOv3 ViT.")
        if min(self.teacher_dim, self.width, self.heads, self.context_depth,
               self.readout_depth, self.context_grid, self.mlp_ratio) <= 0:
            raise ValueError("Architecture dimensions must be positive.")
        if self.width < 16 or self.width % self.heads:
            raise ValueError("width must be >= 16 and divisible by heads.")
        if not math.isfinite(self.latent_shift) or not math.isfinite(self.latent_scale) or self.latent_scale <= 0:
            raise ValueError("Invalid scalar latent normalization.")
        if self.encoder_version != "v2":
            raise ValueError("Only the V2 latent DINO encoder is supported.")
        grids = tuple(self.v2_context_grids)
        if not grids or any(not isinstance(g, int) or isinstance(g, bool) or g <= 0 for g in grids) or tuple(sorted(set(grids))) != grids:
            raise ValueError("v2_context_grids must be strictly increasing positive integers.")
        object.__setattr__(self, "v2_context_grids", grids)
        if min(self.v2_summary_tokens, self.v2_readout_depth, self.v2_mlp_ratio) <= 0:
            raise ValueError("V2 token, depth, and MLP dimensions must be positive.")


class LocalBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(nn.GroupNorm(1, width), nn.Conv2d(width, width, 3, padding=1, groups=width),
                                 nn.Conv2d(width, width * 2, 1), nn.GELU(), nn.Conv2d(width * 2, width, 1))

    def forward(self, x):
        return x + self.net(x)


class ReadoutBlock(nn.Module):
    def __init__(self, config):
        super().__init__()
        w = config.width
        self.norm = nn.LayerNorm(w)
        self.context_norm = nn.LayerNorm(w)
        self.attn = nn.MultiheadAttention(w, config.heads, dropout=0.0, batch_first=True)
        self.mlp = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w * config.mlp_ratio),
                                 nn.GELU(), nn.Linear(w * config.mlp_ratio, w))

    def forward(self, x, context):
        context = self.context_norm(context)
        x = x + self.attn(self.norm(x), context, context, need_weights=False)[0]
        return x + self.mlp(x)


class LatentDINOEncoder(nn.Module):
    """Dense local features + bounded global context, with separate patch/CLS heads.

    Dense queries keep their /16 image grid; only the *context* is pooled. Global
    attention is bounded by context_grid**2 + 1, rather than quadratic in all
    image patches. Normalized coordinates allow different sizes/aspect ratios;
    they do not imply resolution-invariant predictions.
    """

    def __init__(self, config=LatentDINOConfig()):
        super().__init__()
        self.config = config
        self.gradient_checkpointing = False
        w = config.width
        self.stem = nn.Sequential(nn.Conv2d(32, w // 2, 3, padding=1), LocalBlock(w // 2),
                                  nn.Conv2d(w // 2, w, 2, stride=2), LocalBlock(w), LocalBlock(w))
        self.position = nn.Linear(8, w, bias=False)
        self.cls = nn.Parameter(torch.randn(1, 1, w) * 0.02)
        self.context_blocks = nn.ModuleList([
            nn.TransformerEncoderLayer(w, config.heads, w * config.mlp_ratio, dropout=0.0,
                                       activation="gelu", batch_first=True, norm_first=True)
            for _ in range(config.context_depth)
        ])
        self.readout_blocks = nn.ModuleList([ReadoutBlock(config) for _ in range(config.readout_depth)])
        self.patch_head = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, config.teacher_dim))
        self.cls_head = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, config.teacher_dim))
        branch = replace(config, mlp_ratio=config.v2_mlp_ratio)
        self.v2_scale_embeddings = nn.Parameter(torch.zeros(len(config.v2_context_grids), w))
        self.v2_queries = nn.Parameter(torch.randn(1, config.v2_summary_tokens, w) * 0.02)
        self.v2_pool = ReadoutBlock(branch)
        self.v2_readouts = nn.ModuleList([ReadoutBlock(branch) for _ in range(config.v2_readout_depth)])
        self.v2_detail_gates = nn.Parameter(torch.zeros(config.v2_readout_depth))
        self.v2_cls_readout = ReadoutBlock(branch)
        self.v2_cls_gate = nn.Parameter(torch.zeros(()))

    def _positions(self, h, w, device, dtype):
        y, x = torch.meshgrid((torch.arange(h, device=device).float() + 0.5) / h * 2 - 1,
                              (torch.arange(w, device=device).float() + 0.5) / w * 2 - 1, indexing="ij")
        coords = torch.stack((x, y, x.square(), y.square(),
                              (x * math.pi).sin(), (x * math.pi).cos(),
                              (y * math.pi).sin(), (y * math.pi).cos()), dim=-1)
        return self.position(coords.reshape(1, h * w, 8).to(dtype))

    def _run(self, block, *inputs):
        if self.gradient_checkpointing and self.training:
            return checkpoint(block, *inputs, use_reentrant=False)
        return block(*inputs)

    def _detail_memory(self, spatial, local_dense):
        """Multi-scale spatial banks plus learned summaries reading ALL patches.

        Scale banks are not jointly self-attended: memory remains linear in
        their token count. Duplicate effective grids on small images are omitted.
        """
        b, _, h, w = spatial.shape
        banks, seen = [], set()
        for index, grid in enumerate(self.config.v2_context_grids):
            ratio = min(1.0, grid / max(h, w))
            gh, gw = max(1, round(h * ratio)), max(1, round(w * ratio))
            if (gh, gw) in seen:
                continue
            seen.add((gh, gw))
            tokens = F.adaptive_avg_pool2d(spatial, (gh, gw)).flatten(2).transpose(1, 2)
            tokens = tokens + self._positions(gh, gw, spatial.device, spatial.dtype)
            banks.append(tokens + self.v2_scale_embeddings[index].to(tokens.dtype))
        queries = self.v2_queries.expand(b, -1, -1).to(local_dense.dtype)
        banks.append(self._run(self.v2_pool, queries, local_dense))
        return torch.cat(banks, dim=1)

    def forward(self, raw_latents):
        if raw_latents.ndim != 4 or raw_latents.shape[1] != 32:
            raise ValueError("Expected raw unpacked FLUX.2 latents [B,32,H/8,W/8].")
        if min(raw_latents.shape[-2:]) < 2 or any(s % 2 for s in raw_latents.shape[-2:]):
            raise ValueError("Latent dimensions must be positive multiples of two (image dimensions /16).")
        x = self.stem((raw_latents - self.config.latent_shift) * self.config.latent_scale)
        b, _, h, w = x.shape
        dense = x.flatten(2).transpose(1, 2) + self._positions(h, w, x.device, x.dtype)
        local_dense = dense
        ratio = min(1.0, self.config.context_grid / max(h, w))
        ch, cw = max(1, round(h * ratio)), max(1, round(w * ratio))
        context = F.adaptive_avg_pool2d(x, (ch, cw)).flatten(2).transpose(1, 2)
        context = context + self._positions(ch, cw, x.device, x.dtype)
        context = torch.cat((self.cls.expand(b, -1, -1), context), dim=1)
        for block in self.context_blocks:
            context = self._run(block, context)
        for block in self.readout_blocks:
            dense = self._run(block, dense, context)
        cls = context[:, 0]
        memory = self._detail_memory(x, local_dense)
        for gate, block in zip(self.v2_detail_gates, self.v2_readouts):
            dense = dense + gate.to(dense.dtype) * (self._run(block, dense, memory) - dense)
        refreshed = self._run(self.v2_cls_readout, cls[:, None], dense)[:, 0]
        cls = cls + self.v2_cls_gate.to(cls.dtype) * (refreshed - cls)
        return {"patch_tokens": self.patch_head(dense), "cls_token": self.cls_head(cls),
                "features": dense, "grid_size": (h, w)}

    def save_pretrained(self, path, metadata=None):
        save_file({k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}, str(path),
                  metadata={"format": FORMAT,
                            "config": json.dumps(asdict(self.config)),
                            "provenance": json.dumps(metadata or {})})

    @classmethod
    def from_pretrained(cls, path, device="cpu", encoder_version="v2", **v2_options):
        """Load a complete V2 checkpoint with its exact recorded architecture."""
        if encoder_version != "v2":
            raise ValueError("Only the V2 latent DINO encoder is supported.")
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            meta = handle.metadata() or {}
        if meta.get("format") != FORMAT:
            raise ValueError("Only V2 FLUX.2 latent DINOv3 checkpoints are supported; V1 migration is not included.")
        config = LatentDINOConfig(**json.loads(meta["config"]))
        if set(v2_options) - set(V2_FIELDS):
            raise ValueError(f"Unknown V2 architecture options: {sorted(set(v2_options) - set(V2_FIELDS))}")
        if replace(config, **v2_options) != config:
            raise ValueError("Checkpoint V2 architecture mismatch; resizing an existing V2 branch is not supported.")
        model = cls(config)
        model.load_state_dict(load_file(str(path)), strict=True)
        return model.to(device)


def distillation_loss(prediction, target, patch_weight=1.0, cls_weight=0.25,
                      magnitude_weight=0.1, relation_weight=0.1, relation_tokens=128):
    """All components in fp32; each sample has equal weight across resolutions.

    Cosine matches directions, scale-normalized regression preserves magnitudes,
    and a sampled spatial Gram matrix matches within-image patch relationships.
    This learns DINO features, not a character/style disentanglement objective.
    """
    weights = (patch_weight, cls_weight, magnitude_weight, relation_weight)
    if any(not math.isfinite(v) or v < 0 for v in weights) or not any(weights):
        raise ValueError("Loss weights must be finite, nonnegative, and not all zero.")
    p, t = prediction["patch_tokens"].float(), target["patch_tokens"].detach().float()
    pc, tc = prediction["cls_token"].float(), target["cls_token"].detach().float()
    if p.shape != t.shape or pc.shape != tc.shape:
        raise ValueError("Student/teacher grids or feature dimensions differ; do not interpolate targets.")
    pn, tn = F.normalize(p, dim=-1), F.normalize(t, dim=-1)
    patch = (1 - (pn * tn).sum(-1)).mean()
    cls = (1 - F.cosine_similarity(pc, tc, dim=-1)).mean()
    scale = t.square().mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-6)
    cls_scale = tc.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
    magnitude = 0.5 * (F.smooth_l1_loss(p / scale, t / scale) +
                       F.smooth_l1_loss(pc / cls_scale, tc / cls_scale))
    relation = p.new_zeros(())
    if relation_weight:
        if relation_tokens < 2:
            raise ValueError("relation_tokens must be >= 2.")
        n = p.shape[1]
        # Evenly spaced: deterministic validation and bounded O(K**2) memory.
        ids = torch.linspace(0, n - 1, min(n, relation_tokens), device=p.device).long()
        ps, ts = pn[:, ids], tn[:, ids]
        relation = F.mse_loss(ps @ ps.transpose(1, 2), ts @ ts.transpose(1, 2))
    total = patch_weight * patch + cls_weight * cls + magnitude_weight * magnitude + relation_weight * relation
    return total, {"patch_cosine_loss": patch.detach(), "cls_cosine_loss": cls.detach(),
                   "magnitude_loss": magnitude.detach(), "relation_loss": relation.detach()}


def extract_teacher_features(model, pixels, backend="hf"):
    """Remove CLS/register tokens explicitly; never infer a square patch grid."""
    h, w = pixels.shape[-2:]
    if h % 16 or w % 16:
        raise ValueError("DINO teacher inputs must be divisible by patch size 16.")
    if backend == "torch_hub":
        result = model.forward_features(pixels)
        patches, cls = result["x_norm_patchtokens"], result["x_norm_clstoken"]
    else:
        result = model(pixel_values=pixels)
        registers = model.config.num_register_tokens
        seq = result.last_hidden_state
        patches, cls = seq[:, 1 + registers:], seq[:, 0]
    if patches.ndim != 3 or patches.shape[1] != (h // 16) * (w // 16):
        raise ValueError("Teacher returned an unexpected patch grid (only DINOv3 ViT patch16 is supported).")
    if cls.shape != (patches.shape[0], patches.shape[2]):
        raise ValueError("Teacher CLS and patch feature dimensions differ.")
    return {"patch_tokens": patches, "cls_token": cls}


def canonical_encoder_inputs(pixels, mean, std, dtype):
    """Two affine normalizations of ONE already cropped RGB [0,1] tensor.

    No processor resize/crop, padding, flipping, or interpolation is allowed
    between these two branches. Pixel decoding/geometry happens upstream once.
    """
    if pixels.ndim != 4 or pixels.shape[1] != 3 or not pixels.is_floating_point():
        raise ValueError("Canonical pixels must be floating RGB [B,3,H,W] in [0,1].")
    if min(pixels.shape[-2:]) < 16 or any(s % 16 for s in pixels.shape[-2:]):
        raise ValueError("Canonical image dimensions must be multiples of 16; resize/crop pixels before either encoder.")
    return ((pixels - mean) / std).to(dtype), (pixels * 2 - 1).to(dtype)


def validate_encoding_geometry(pixels, latents, features):
    """Reject internal VAE padding/rounding, batch, and token-grid mismatches.

    Shape checks cannot prove semantic alignment of an imported latent cache.
    """
    b, _, h, w = pixels.shape
    expected = (32, h // 8, w // 8)
    if torch.is_tensor(latents):
        valid = tuple(latents.shape) == (b, *expected)
    else:
        valid = len(latents) == b and all(tuple(z.shape) == expected for z in latents)
    patches, cls = features["patch_tokens"], features["cls_token"]
    if not valid or patches.ndim != 3 or patches.shape[:2] != (b, h // 16 * (w // 16)) or cls.shape != (b, patches.shape[-1]):
        raise ValueError("Encoder outputs do not match the canonical RGB view: VAE must be raw 32ch /8 and DINO patch16; no padding/rounding is allowed.")
