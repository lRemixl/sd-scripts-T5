"""Frozen Jina CLIP v2 and trainable SDXL text adapters."""
import argparse
import fnmatch
import logging
import math

import torch
from torch import nn
from safetensors.torch import load_file, save_file

from llm_adapter_lib.jina.jina_to_sdxl_adapter_v2 import JinaToSDXLAdapterV2
from llm_adapter_lib.jina.jina_to_sdxl_adapter_v3 import (
    JinaToSDXLAdapterV3, filter_compatible_adapter_state_dict, missing_or_mismatched_v3_keys,
)

logger = logging.getLogger(__name__)


def add_arguments(parser, network=False):
    parser.add_argument("--adapter_jina", action="store_true", help="Use frozen Jina CLIP v2 and an SDXL text adapter")
    parser.add_argument("--use_llm_as_text_encoder", action="store_true", help="Compatibility flag; implied by adapter_jina")
    parser.add_argument("--llm_model_path", default="jinaai/jina-clip-v2")
    parser.add_argument("--llm_model_revision")
    parser.add_argument("--llm_code_revision")
    parser.add_argument("--llm_adapter_path")
    parser.add_argument("--jina_adapter_version", choices=("v2", "v3"), default="v3")
    parser.add_argument("--jina_max_length", type=int)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--adapter_not_mha", action="store_true", help="Convert legacy combined attention projections")
    group.add_argument("--adapter_already_mha", action="store_true", default=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--jina_adapter_cross_attn_mask", action="store_true", default=True)
    group.add_argument("--no_jina_adapter_cross_attn_mask", action="store_false", dest="jina_adapter_cross_attn_mask")
    parser.add_argument("--adapter_learning_rate", type=float, default=0.0)
    parser.add_argument("--jina_v3_inherited_learning_rate", type=float)
    parser.add_argument("--jina_v3_new_modules_learning_rate", type=float)
    parser.add_argument("--train_jina_v3_new_modules_only", action="store_true")
    parser.add_argument("--jina_adapter_fp32", action="store_true")
    parser.add_argument("--jina_adapter_lr_healing_scheduler", action="store_true")
    parser.add_argument("--lr_warmup_steps_jina", type=int, default=0)
    parser.add_argument("--torch_compile_jina_adapter", "--torch_compile_adapter", action="store_true")
    parser.add_argument("--pin_memory", action="store_true")
    parser.add_argument("--fp32_parameters_bf16_autocast", "--fp32_parameters_with_bf16_autocast", action="store_true")
    parser.add_argument("--artist_conditioning_library_path")
    parser.add_argument("--artist_conditioning_consolidate", action="store_true")
    parser.add_argument("--artist_conditioning_allow_missing", action="store_true")
    parser.add_argument("--keep_artist_tags", "--keep_artist_tag", action="store_true", help="Deprecated compatibility flag; artist dropout is always independent")
    parser.add_argument("--artist_conditioning_sdxl_model_path", help="SDXL checkpoint supplying CLIP-L/G for automatic dataset artist discovery")
    parser.add_argument("--artist_conditioning_clip_l_path", help="Separate CLIP-L directory or safetensors file (requires CLIP-G)")
    parser.add_argument("--artist_conditioning_clip_g_path", help="Separate CLIP-G directory or safetensors file (requires CLIP-L)")
    parser.add_argument("--artist_conditioning_library_output_path", help="New library snapshot; defaults to a unique file in output_dir")
    parser.add_argument("--artist_conditioning_prompt_format", help="CLIP prompt with {name}; defaults to existing library format or {name}")
    parser.add_argument("--artist_conditioning_batch_size", type=int, default=32)
    parser.add_argument("--artist_conditioning_device", default="auto")
    parser.add_argument("--enable_caption_length_bucketing", action="store_true")
    parser.add_argument("--caption_length_bucket_window_batches", type=int, default=8)
    parser.add_argument("--caption_length_scan_workers", type=int, default=0)
    parser.add_argument("--caption_length_scan_batch_size", type=int, default=512)
    parser.add_argument("--caption_length_cache_dir")
    parser.add_argument("--sample_flow_shift", type=float, default=1.0)
    if network:
        parser.add_argument("--network_train_adapter_only", action="store_true")
        parser.add_argument("--jina_adapter_lora_targets", nargs="+", default=["*"])
        parser.add_argument("--jina_adapter_lora_exclude", nargs="+", default=[])
    # Parse old configurations, but never silently enable tower training.
    parser.add_argument("--train_jina_clip_layers", action="store_true", help="Unsupported: Jina is always frozen")
    parser.add_argument("--should_train_llm_encode", action="store_true", help="Unsupported: Jina is always frozen")


def normalize_args(args):
    if not getattr(args, "adapter_jina", False):
        validate_jina_adapter_precision_args(args)
        validate_jina_adapter_compile_args(args)
        if getattr(args, "max_token_length", None) not in (None, 150, 225):
            raise ValueError("CLIP mode supports max_token_length 150 or 225; arbitrary lengths require --adapter_jina")
        return
    args.use_llm_as_text_encoder = True
    validate_jina_adapter_precision_args(args)
    validate_jina_adapter_compile_args(args)
    length = args.jina_max_length if args.jina_max_length is not None else args.max_token_length
    args.jina_max_length = 512 if length is None else length
    if not isinstance(args.jina_max_length, int) or not 1 <= args.jina_max_length <= 1024:
        raise ValueError("Jina context length must be an integer from 1 through 1024, before padding")
    if args.jina_adapter_version != "v3" and (args.train_jina_v3_new_modules_only or
            args.jina_v3_inherited_learning_rate is not None or args.jina_v3_new_modules_learning_rate is not None):
        raise ValueError("V3 component learning rates and new-module-only training require jina_adapter_version=v3")
    if args.train_jina_clip_layers or args.should_train_llm_encode or getattr(args, "train_text_encoder", False):
        raise ValueError("The Jina text tower is always frozen; select adapter training with adapter_learning_rate")
    if getattr(args, "cache_text_encoder_outputs", False) or getattr(args, "cache_text_encoder_outputs_to_disk", False):
        raise ValueError("Generic CLIP text-output caching is incompatible with Jina")
    if getattr(args, "network_train_adapter_only", False):
        args.network_train_text_encoder_only = True
    if getattr(args, "network_train_unet_only", False) and getattr(args, "network_train_text_encoder_only", False):
        raise ValueError("Choose either UNet-only or adapter-only network training")
    if args.torch_compile_jina_adapter and getattr(args, "torch_compile", False):
        raise ValueError("Choose adapter-only compilation or global compilation")


def convert_legacy_attention(state):
    converted = {}
    for name, value in state.items():
        # V2's native attention pooler intentionally retains combined weights.
        if ".in_proj_" in name and not name.startswith("attention_pooler."):
            prefix, kind = name.rsplit("in_proj_", 1)
            for target, chunk in zip(("q_proj", "k_proj", "v_proj"), value.chunk(3, dim=0)):
                converted[prefix + target + "." + kind] = chunk.contiguous()
        else:
            converted[name] = value
    return converted


def load_adapter(args, train_adapter=False):
    cls = JinaToSDXLAdapterV3 if args.jina_adapter_version == "v3" else JinaToSDXLAdapterV2
    adapter = cls(llm_dim=1024, sdxl_seq_dim=2048, sdxl_pooled_dim=1280,
                  n_attention_blocks=4, num_heads=16, dropout=0,
                  max_seq_len=math.ceil(args.jina_max_length / 77) * 77,
                  fp32_compute=args.jina_adapter_fp32)
    if args.llm_adapter_path:
        state = load_file(args.llm_adapter_path, device="cpu")
        if args.adapter_not_mha:
            state = convert_legacy_attention(state)
        if cls is JinaToSDXLAdapterV3:
            missing = missing_or_mismatched_v3_keys(adapter, state)
            if missing and not train_adapter:
                raise ValueError("A frozen/LoRA V3 base must be complete: " + ", ".join(missing[:8]))
            compatible, unexpected, mismatches = filter_compatible_adapter_state_dict(adapter, state)
            if missing:
                shared = [key for key in adapter.state_dict() if key.startswith(("seq_projection.", "attention_blocks."))]
                if any(key not in compatible for key in shared):
                    raise ValueError("V2-to-V3 warm start requires every compatible sequence tensor")
                logger.info("Warm starting V3: %d new tensors initialized", len(missing))
            adapter.load_state_dict(compatible, strict=not missing)
            if unexpected or mismatches:
                logger.info("Ignored legacy adapter tensors: %s; mismatches: %s", unexpected, mismatches)
        else:
            adapter.load_state_dict(state, strict=True)
    elif not train_adapter or cls is JinaToSDXLAdapterV2:
        raise ValueError("llm_adapter_path is required for V2 and frozen/LoRA adapter training")
    adapter.requires_grad_(train_adapter)
    if args.train_jina_v3_new_modules_only:
        if cls is not JinaToSDXLAdapterV3 or not args.llm_adapter_path or not train_adapter:
            raise ValueError("New-module-only training requires V3, a compatible base, and a positive adapter learning rate")
        adapter.seq_projection.requires_grad_(False)
        adapter.attention_blocks.requires_grad_(False)
    return adapter.float()


class JinaAndAdapter(nn.Module):
    def __init__(self, encoder, adapter):
        super().__init__()
        self.encoder = encoder
        self.llm_adapter = adapter
        self.tokenizer = encoder.tokenizer
        self.hidden_state_input_key = getattr(adapter, "hidden_state_input_key", "jina_hidden_states")
        self.encoder.model.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.encoder.model.eval()
        return self

    def forward(self, captions):
        with torch.no_grad():
            states = self.encoder(captions)
        key = self.hidden_state_input_key
        prompt, pooled = self.llm_adapter(
            states[key].float(),
            states["jina_mean_pooled_state"].float(),
            attention_mask=states["attention_mask"],
        )
        return {"prompt_embeds": prompt, "pooled_prompt_embeds": pooled,
                "attention_mask": states["attention_mask"]}


def load_conditioning(args, device, train_adapter=False):
    from llm_adapter_lib.jina.jina_clip_v2_states import JinaStates
    adapter = load_adapter(args, train_adapter).to(device)
    encoder = JinaStates(args.llm_model_path, device=str(device), dtype=torch.bfloat16,
                         max_length=args.jina_max_length, custom_train_jina=False,
                         hidden_state_layer_indices=getattr(adapter, "required_hidden_state_layers", None),
                         revision=args.llm_model_revision, code_revision=args.llm_code_revision)
    return JinaAndAdapter(encoder, adapter)


def adapter_optimizer_groups(adapter, args):
    groups = {}
    for name, parameter in adapter.named_parameters():
        if not parameter.requires_grad:
            continue
        inherited = name.startswith(("seq_projection.", "attention_blocks."))
        override = args.jina_v3_inherited_learning_rate if inherited else args.jina_v3_new_modules_learning_rate
        rate = args.adapter_learning_rate if override is None else override
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("Every trainable adapter group requires a positive finite learning rate")
        groups.setdefault(rate, []).append(parameter)
    return [{"params": params, "lr": rate} for rate, params in groups.items()]


def resolve_adapter_targets(adapter, include=("*",), exclude=()):
    fused = [name for name, module in adapter.named_modules() if isinstance(module, nn.MultiheadAttention)]
    names = [name for name, module in adapter.named_modules()
             if isinstance(module, nn.Linear) and not any(name.startswith(prefix + ".") for prefix in fused)
             and any(fnmatch.fnmatchcase(name, pattern) for pattern in include)
             and not any(fnmatch.fnmatchcase(name, pattern) for pattern in exclude)]
    if not names:
        raise ValueError("No eligible adapter LoRA modules match the requested targets")
    logger.info("Adapter LoRA targets (%d): %s", len(names), ", ".join(names))
    return names


def metadata(args):
    return {"ss_text_encoder": "jina-clip-v2", "ss_jina_model": str(args.llm_model_path),
            "ss_jina_model_revision": str(args.llm_model_revision or ""),
            "ss_jina_code_revision": str(args.llm_code_revision or ""),
            "ss_jina_adapter_version": args.jina_adapter_version,
            "ss_jina_adapter_path": str(args.llm_adapter_path or ""),
            "ss_jina_max_length": str(args.jina_max_length)}


def validate_jina_adapter_precision_args(args: argparse.Namespace):
    """Reject an adapter precision request that would otherwise be silently ignored."""
    if not getattr(args, 'jina_adapter_fp32', False):
        return
    if not (getattr(args, 'use_llm_as_text_encoder', False) and getattr(args, 'adapter_jina', False)):
        raise ValueError('--jina_adapter_fp32 requires --use_llm_as_text_encoder and --adapter_jina.')
    if getattr(args, 'torch_compile', False):
        raise ValueError("--jina_adapter_fp32 cannot be combined with global --torch_compile; use --torch_compile_jina_adapter so the compiled adapter's FP32 backward boundary is preserved.")

def validate_jina_adapter_compile_args(args: argparse.Namespace):
    """Validate the adapter-only torch.compile mode without affecting legacy compile behavior."""
    if not getattr(args, 'torch_compile_jina_adapter', False):
        return
    if getattr(args, 'torch_compile', False):
        raise ValueError('--torch_compile_jina_adapter cannot be combined with --torch_compile: the latter asks Accelerate to compile every prepared training model, so compilation would no longer be adapter-only.')
    if not (getattr(args, 'use_llm_as_text_encoder', False) and getattr(args, 'adapter_jina', False)):
        raise ValueError('--torch_compile_jina_adapter requires --use_llm_as_text_encoder and --adapter_jina.')
    if not hasattr(torch.nn.Module, 'compile'):
        raise RuntimeError('--torch_compile_jina_adapter requires a PyTorch release that provides nn.Module.compile().')

def compile_jina_adapter_if_requested(args: argparse.Namespace, adapter: torch.nn.Module, log_fn=None):
    """Compile only the Jina adapter while preserving its module and checkpoint namespace.

    ``nn.Module.compile`` installs a compiled call implementation in place.  In
    contrast, replacing the module with ``torch.compile(module)`` creates an
    OptimizedModule whose state dict is rooted at ``_orig_mod``.  Keeping the
    original module object is important for existing V2/V3 checkpoints,
    optimizer parameter groups, EMA, and Accelerate wrapping.
    """
    if not getattr(args, 'torch_compile_jina_adapter', False):
        return adapter
    validate_jina_adapter_compile_args(args)
    if not isinstance(adapter, torch.nn.Module):
        raise TypeError('The Jina adapter selected for torch.compile must be a torch.nn.Module.')
    if getattr(adapter, '_compiled_call_impl', None) is not None:
        if log_fn is not None:
            log_fn('Jina adapter is already compiled; reusing the existing compiled call implementation.')
        return adapter
    backend = getattr(args, 'dynamo_backend', 'inductor')
    adapter.compile(backend=backend, dynamic=True, fullgraph=False)
    if getattr(adapter, 'fp32_compute', False):
        compiled_call = adapter._compiled_call_impl

        def fp32_compiled_call(*inputs, **kwargs):
            with torch.autocast(device_type=next(adapter.parameters()).device.type, enabled=False):
                return compiled_call(*inputs, **kwargs)
        adapter._compiled_call_impl = fp32_compiled_call
    if log_fn is not None:
        log_fn(f'Compiled only the Jina-to-SDXL adapter with torch.compile (backend={backend}, dynamic_shapes=True).')
    return adapter
