#!/usr/bin/env python3
"""Export content-only SDXL CLIP-L + CLIP-G conditioning for artist names."""

import argparse
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# This standalone exporter is PyTorch-only. Prevent Transformers from eagerly
# importing unrelated TensorFlow/Flax stacks in environments that have them.
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import torch
from accelerate import init_empty_weights
from accelerate.utils.modeling import set_module_tensor_to_device
from safetensors import safe_open
from tqdm import tqdm
from transformers import CLIPTextConfig, CLIPTextModelWithProjection, CLIPTokenizer

from library.transformers_compat import CLIPTextModel
from llm_adapter_lib.jina.artist_conditioning import (
    build_manifest,
    content_position_count,
    format_artist_prompts,
    load_artist_conditioning_library,
    manifest_path_for_library,
    normalize_artist_name,
    read_artist_names,
    save_artist_conditioning_library,
)


CLIP_L_PREFIX = "conditioner.embedders.0.transformer."
CLIP_G_PREFIX = "conditioner.embedders.1.model."
CLIP_L_TOKENIZER = "openai/clip-vit-large-patch14"
CLIP_G_TOKENIZER = "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k"


def convert_sdxl_clip_g_checkpoint(checkpoint: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    def convert_key(key):
        converted = key.replace(CLIP_G_PREFIX + "transformer.", "text_model.encoder.")
        converted = converted.replace(CLIP_G_PREFIX, "text_model.")
        if "resblocks" in converted:
            converted = converted.replace(".resblocks.", ".layers.")
            if ".ln_" in converted:
                converted = converted.replace(".ln_", ".layer_norm")
            elif ".mlp." in converted:
                converted = converted.replace(".c_fc.", ".fc1.").replace(".c_proj.", ".fc2.")
            elif ".attn.out_proj" in converted:
                converted = converted.replace(".attn.out_proj.", ".self_attn.out_proj.")
            elif ".attn.in_proj" in converted:
                return None
            else:
                raise ValueError(f"Unexpected CLIP-G OpenCLIP tensor key: {key}")
        elif ".positional_embedding" in converted:
            converted = converted.replace(".positional_embedding", ".embeddings.position_embedding.weight")
        elif ".text_projection" in converted:
            converted = converted.replace("text_model.text_projection", "text_projection.weight")
        elif ".logit_scale" in converted:
            return None
        elif ".token_embedding" in converted:
            converted = converted.replace(".token_embedding.weight", ".embeddings.token_embedding.weight")
        elif ".ln_final" in converted:
            converted = converted.replace(".ln_final", ".final_layer_norm")
        elif ".embeddings.position_ids" in converted:
            return None
        return converted

    converted_state = {}
    for key, value in checkpoint.items():
        converted_key = convert_key(key)
        if converted_key is not None:
            converted_state[converted_key] = value
    for key, value in checkpoint.items():
        if ".resblocks" not in key or ".attn.in_proj_" not in key:
            continue
        q_value, k_value, v_value = torch.chunk(value, 3)
        suffix = ".weight" if "weight" in key else ".bias"
        prefix = key.replace(CLIP_G_PREFIX + "transformer.resblocks.", "text_model.encoder.layers.")
        prefix = prefix.replace("_weight", "").replace("_bias", "")
        prefix = prefix.replace(".attn.in_proj", ".self_attn.")
        converted_state[prefix + "q_proj" + suffix] = q_value
        converted_state[prefix + "k_proj" + suffix] = k_value
        converted_state[prefix + "v_proj" + suffix] = v_value
    if "text_projection.weight.weight" in converted_state:
        converted_state["text_projection.weight"] = converted_state.pop("text_projection.weight.weight")
    return converted_state


def load_state_dict_on_device(model, state_dict: Dict[str, torch.Tensor], device: torch.device, dtype: torch.dtype) -> None:
    expected = set(model.state_dict().keys())
    supplied = set(state_dict.keys())
    missing = sorted(expected - supplied)
    unexpected = sorted(supplied - expected)
    if missing or unexpected:
        details = []
        if missing:
            details.append(f"missing keys: {missing[:10]}")
        if unexpected:
            details.append(f"unexpected keys: {unexpected[:10]}")
        raise RuntimeError(f"Could not load {model.__class__.__name__}: " + "; ".join(details))
    for key, value in state_dict.items():
        target_dtype = dtype if value.dtype.is_floating_point else None
        set_module_tensor_to_device(model, key, device, value=value, dtype=target_dtype)


def resolve_device(selection: str) -> torch.device:
    if selection == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device = torch.device(selection)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError(f"CUDA device requested but CUDA is unavailable: {selection}")
    return device


def resolve_compute_dtype(selection: str, device: torch.device) -> torch.dtype:
    if selection == "auto":
        if device.type != "cuda":
            return torch.float32
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    dtype = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[selection]
    if device.type == "cpu" and dtype == torch.float16:
        raise ValueError("FP16 CLIP execution on CPU is unsupported; use --compute_dtype fp32 or auto.")
    return dtype


def resolve_output_dtype(selection: str) -> torch.dtype:
    return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[selection]


def load_sdxl_tokenizers(tokenizer_cache_dir: str | None):
    tokenizers = []
    for model_id in (CLIP_L_TOKENIZER, CLIP_G_TOKENIZER):
        cached_path = None
        if tokenizer_cache_dir:
            cached_path = Path(tokenizer_cache_dir) / model_id.replace("/", "_")
        if cached_path is not None and cached_path.is_dir():
            tokenizer = CLIPTokenizer.from_pretrained(str(cached_path))
        else:
            tokenizer = CLIPTokenizer.from_pretrained(model_id)
            if cached_path is not None:
                cached_path.parent.mkdir(parents=True, exist_ok=True)
                tokenizer.save_pretrained(str(cached_path))
        tokenizers.append(tokenizer)
    tokenizers[1].pad_token_id = 0
    return tokenizers


def extract_sdxl_clip_state_dicts(path: str) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
    checkpoint_path = Path(path)
    if checkpoint_path.suffix.lower() != ".safetensors":
        raise ValueError("--sdxl_model_path must be a single .safetensors checkpoint.")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"SDXL checkpoint not found: {checkpoint_path}")

    clip_l: Dict[str, torch.Tensor] = {}
    clip_g: Dict[str, torch.Tensor] = {}
    with safe_open(str(checkpoint_path), framework="pt", device="cpu") as checkpoint:
        for key in checkpoint.keys():
            if key.startswith(CLIP_L_PREFIX):
                clip_l[key[len(CLIP_L_PREFIX) :]] = checkpoint.get_tensor(key)
            elif key.startswith(CLIP_G_PREFIX):
                # The existing OpenCLIP-to-Transformers converter expects this prefix.
                clip_g[key] = checkpoint.get_tensor(key)
    if not clip_l:
        raise ValueError(f"No CLIP-L tensors with prefix {CLIP_L_PREFIX!r} were found in {path}.")
    if not clip_g:
        raise ValueError(f"No CLIP-G tensors with prefix {CLIP_G_PREFIX!r} were found in {path}.")
    return clip_l, clip_g


def _clip_l_config() -> CLIPTextConfig:
    return CLIPTextConfig(
        vocab_size=49408,
        hidden_size=768,
        intermediate_size=3072,
        num_hidden_layers=12,
        num_attention_heads=12,
        max_position_embeddings=77,
        hidden_act="quick_gelu",
        layer_norm_eps=1e-5,
        dropout=0.0,
        attention_dropout=0.0,
        initializer_range=0.02,
        initializer_factor=1.0,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        model_type="clip_text_model",
        projection_dim=768,
    )


def _clip_g_config() -> CLIPTextConfig:
    return CLIPTextConfig(
        vocab_size=49408,
        hidden_size=1280,
        intermediate_size=5120,
        num_hidden_layers=32,
        num_attention_heads=20,
        max_position_embeddings=77,
        hidden_act="gelu",
        layer_norm_eps=1e-5,
        dropout=0.0,
        attention_dropout=0.0,
        initializer_range=0.02,
        initializer_factor=1.0,
        pad_token_id=1,
        bos_token_id=0,
        eos_token_id=2,
        model_type="clip_text_model",
        projection_dim=1280,
    )


def _prepare_position_ids(model, state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    expected = set(model.state_dict().keys())
    key = "text_model.embeddings.position_ids"
    if key in expected and key not in state_dict:
        state_dict[key] = torch.arange(77, dtype=torch.int64).unsqueeze(0)
    elif key not in expected:
        state_dict.pop(key, None)
    return {name: tensor for name, tensor in state_dict.items() if name in expected}


def finalize_text_encoder(model, device: torch.device, dtype: torch.dtype):
    """Move parameters and non-persistent buffers, then freeze for export."""
    model.to(device=device, dtype=dtype)
    model.eval().requires_grad_(False)
    return model


def build_sdxl_clip_text_encoders(
    sdxl_model_path: str,
    device: torch.device,
    dtype: torch.dtype,
):
    clip_l_state, clip_g_openclip_state = extract_sdxl_clip_state_dicts(sdxl_model_path)
    with init_empty_weights():
        clip_l = CLIPTextModel._from_config(_clip_l_config())
        clip_g = CLIPTextModelWithProjection(_clip_g_config())

    clip_l_state = _prepare_position_ids(clip_l, clip_l_state)
    clip_g_state = convert_sdxl_clip_g_checkpoint(clip_g_openclip_state)
    clip_g_state = _prepare_position_ids(clip_g, clip_g_state)
    load_state_dict_on_device(clip_l, clip_l_state, device, dtype)
    load_state_dict_on_device(clip_g, clip_g_state, device, dtype)
    # Transformers keeps CLIP's position_ids as a non-persistent buffer in
    # current releases. It is absent from state_dict(), so direct parameter
    # loading above does not move it off CPU. Move the completed modules once
    # to place those buffers beside the CUDA embedding weights as well.
    finalize_text_encoder(clip_l, device, dtype)
    finalize_text_encoder(clip_g, device, dtype)
    return clip_l, clip_g


def tower_provenance(path):
    resolved = Path(path).resolve()
    files = sorted(resolved.glob('*.safetensors')) if resolved.is_dir() else [resolved]
    return {"path": str(resolved), "files": [{"filename": file.name, "size_bytes": file.stat().st_size} for file in files]}


def build_separate_clip_text_encoders(clip_l_path, clip_g_path, device, dtype):
    """Load Hugging Face directories or original/HF-format single tower files."""
    encoders = []
    for path, is_g in ((clip_l_path, False), (clip_g_path, True)):
        model_class = CLIPTextModelWithProjection if is_g else CLIPTextModel
        if Path(path).is_dir():
            model = model_class.from_pretrained(path, torch_dtype=dtype, local_files_only=True)
        else:
            if Path(path).suffix.lower() != '.safetensors':
                raise ValueError('Separate CLIP towers must be local Hugging Face directories or .safetensors files')
            with safe_open(str(path), framework='pt', device='cpu') as handle:
                state = {key: handle.get_tensor(key) for key in handle.keys()}
            prefix = CLIP_G_PREFIX if is_g else CLIP_L_PREFIX
            if any(key.startswith(prefix) for key in state):
                state = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
            if is_g and 'token_embedding.weight' in state:
                state = convert_sdxl_clip_g_checkpoint({CLIP_G_PREFIX + key: value for key, value in state.items()})
            # Some Comfy tower exports wrap the HF keys once more.
            if any(key.startswith('transformer.text_model.') for key in state):
                state = {key.removeprefix('transformer.'): value for key, value in state.items()}
            with init_empty_weights():
                model = model_class._from_config(_clip_g_config() if is_g else _clip_l_config())
            state.pop('logit_scale', None)
            state = _prepare_position_ids(model, state)
            load_state_dict_on_device(model, state, device, dtype)
        encoders.append(finalize_text_encoder(model, device, dtype))
    return tuple(encoders)


def clip_source(args):
    checkpoint = getattr(args, 'sdxl_model_path', None)
    clip_l = getattr(args, 'clip_l_path', None)
    clip_g = getattr(args, 'clip_g_path', None)
    if bool(checkpoint) == bool(clip_l or clip_g) or bool(clip_l) != bool(clip_g):
        raise ValueError('Supply either --sdxl_model_path or both --clip_l_path and --clip_g_path')
    if checkpoint:
        return checkpoint_provenance(checkpoint)
    return {"clip_l": tower_provenance(clip_l), "clip_g": tower_provenance(clip_g)}


def tokenize_artist_batch(tokenizer, prompts: Sequence[str], tower_name: str) -> Tuple[torch.Tensor, List[int]]:
    content_lengths = []
    for prompt in prompts:
        token_ids = tokenizer(prompt, add_special_tokens=False, truncation=False).input_ids
        length = len(token_ids)
        if length > 75:
            raise ValueError(
                f"{tower_name} tokenized artist prompt {prompt!r} to {length} content tokens; "
                "one SDXL CLIP chunk supports at most 75."
            )
        content_lengths.append(length)
    encoded = tokenizer(
        list(prompts),
        add_special_tokens=True,
        padding="max_length",
        truncation=False,
        max_length=77,
        return_tensors="pt",
    ).input_ids
    if encoded.ndim != 2 or encoded.shape != (len(prompts), 77):
        raise ValueError(f"{tower_name} returned unexpected token shape {tuple(encoded.shape)}; expected {(len(prompts), 77)}.")
    return encoded, content_lengths


@torch.no_grad()
def encode_artist_batch(
    prompts: Sequence[str],
    tokenizer1,
    tokenizer2,
    text_encoder1,
    text_encoder2,
    device: torch.device,
    output_dtype: torch.dtype,
) -> Tuple[List[torch.Tensor], List[int], List[int]]:
    ids1, clip_l_lengths = tokenize_artist_batch(tokenizer1, prompts, "CLIP-L")
    ids2, clip_g_lengths = tokenize_artist_batch(tokenizer2, prompts, "CLIP-G")
    ids1 = ids1.to(device)
    ids2 = ids2.to(device)

    output1 = text_encoder1(ids1, output_hidden_states=True, return_dict=True)
    output2 = text_encoder2(ids2, output_hidden_states=True, return_dict=True)
    # This matches train_util.get_hidden_states_sdxl: CLIP-L hidden_states[11]
    # and CLIP-G's penultimate hidden state.
    hidden1 = output1.hidden_states[11]
    hidden2 = output2.hidden_states[-2]
    combined = torch.cat([hidden1, hidden2], dim=-1)
    if combined.shape != (len(prompts), 77, 2048):
        raise ValueError(f"Unexpected combined SDXL conditioning shape: {tuple(combined.shape)}.")

    sequences = []
    for row, (length_l, length_g) in enumerate(zip(clip_l_lengths, clip_g_lengths)):
        retained = content_position_count(length_l, length_g)
        # Position zero is the shared BOS. Positions 1..retained preserve every
        # slot containing content from either tokenizer, without altering either
        # tower's channel half. EOS and padding after the longer tokenization go.
        sequence = combined[row, 1 : 1 + retained]
        if not bool(torch.isfinite(sequence).all()):
            raise ValueError(f"Non-finite CLIP conditioning was produced for prompt {prompts[row]!r}.")
        sequences.append(sequence.to(device="cpu", dtype=output_dtype).contiguous())
    return sequences, clip_l_lengths, clip_g_lengths


def checkpoint_provenance(path: str) -> Dict:
    resolved = Path(path).resolve()
    stat = resolved.stat()
    return {
        "filename": resolved.name,
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "clip_l_prefix": CLIP_L_PREFIX,
        "clip_g_prefix": CLIP_G_PREFIX,
    }


def filter_names_missing_from_library(names: Sequence[str], manifest: Dict) -> Tuple[List[str], List[str]]:
    """Split requested names into additions and normalized matches already stored."""

    existing = {entry["normalized_name"] for entry in manifest["artists"]}
    additions = []
    already_present = []
    for name in names:
        if normalize_artist_name(name) in existing:
            already_present.append(name)
        else:
            additions.append(name)
    return additions, already_present


def validate_extension_compatibility(
    tensors: Dict[str, torch.Tensor],
    manifest: Dict,
    *,
    artist_format: str,
    output_dtype: torch.dtype,
    source: Dict,
) -> None:
    """Reject extensions that would mix incompatible conditioning rows."""

    existing_format = manifest.get("artist_format")
    if existing_format != artist_format:
        raise ValueError(
            "The existing library uses artist_format "
            f"{existing_format!r}, but this export requested {artist_format!r}."
        )
    existing_dtype = tensors["embeddings"].dtype
    if existing_dtype != output_dtype:
        raise ValueError(
            f"The existing library uses {existing_dtype}, but --output_dtype requests {output_dtype}. "
            "Use the existing library's output dtype when extending it."
        )

    existing_source = manifest.get("source") or {}
    for tower in ('clip_l', 'clip_g'):
        if tower in existing_source and tower in source and existing_source[tower].get('files') != source[tower].get('files'):
            raise ValueError(f'The existing library was exported from a different {tower} source')
    # Paths and mtimes can change when a checkpoint is copied to another
    # machine. File size plus the tensor-prefix contract are stable enough to
    # catch an accidental attempt to combine rows from different SDXL models.
    for key in ("size_bytes", "clip_l_prefix", "clip_g_prefix"):
        old_value = existing_source.get(key)
        new_value = source.get(key)
        if old_value is not None and new_value is not None and old_value != new_value:
            raise ValueError(
                "The existing library was exported from a different or incompatible SDXL checkpoint: "
                f"source field {key!r} is {old_value!r}, current checkpoint is {new_value!r}."
            )


def merge_artist_conditioning_library(
    existing_tensors: Dict[str, torch.Tensor],
    existing_manifest: Dict,
    new_names: Sequence[str],
    new_prompts: Sequence[str],
    new_sequences: Sequence[torch.Tensor],
    new_clip_l_lengths: Sequence[int],
    new_clip_g_lengths: Sequence[int],
    *,
    output_dtype: torch.dtype,
    source: Dict,
    artist_format: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict]:
    """Append newly encoded artists while preserving all existing rows and order."""

    if not (
        len(new_names)
        == len(new_prompts)
        == len(new_sequences)
        == len(new_clip_l_lengths)
        == len(new_clip_g_lengths)
    ):
        raise ValueError("New artist names, prompts, sequences, and token lengths must have equal counts.")

    embeddings = existing_tensors["embeddings"].to(dtype=output_dtype)
    offsets = existing_tensors["offsets"].to(dtype=torch.int64)
    clip_l_lengths = existing_tensors["clip_l_lengths"].to(dtype=torch.int32)
    clip_g_lengths = existing_tensors["clip_g_lengths"].to(dtype=torch.int32)

    if new_sequences:
        new_embeddings = torch.cat(list(new_sequences), dim=0).to(dtype=output_dtype)
        embeddings = torch.cat([embeddings, new_embeddings], dim=0)
        retained_lengths = torch.tensor([sequence.shape[0] for sequence in new_sequences], dtype=torch.int64)
        appended_offsets = offsets[-1] + retained_lengths.cumsum(0)
        offsets = torch.cat([offsets, appended_offsets], dim=0)
        clip_l_lengths = torch.cat(
            [clip_l_lengths, torch.tensor(new_clip_l_lengths, dtype=torch.int32)], dim=0
        )
        clip_g_lengths = torch.cat(
            [clip_g_lengths, torch.tensor(new_clip_g_lengths, dtype=torch.int32)], dim=0
        )

    existing_names = [entry["name"] for entry in existing_manifest["artists"]]
    existing_prompts = [entry["prompt"] for entry in existing_manifest["artists"]]
    manifest = build_manifest(
        existing_names + list(new_names),
        existing_prompts + list(new_prompts),
        offsets,
        clip_l_lengths,
        clip_g_lengths,
        output_dtype,
        source,
        artist_format,
    )
    from copy import deepcopy
    additional = {key: deepcopy(value) for key, value in existing_manifest.items() if key not in manifest}
    # Sidecar entries require consolidation before extending to keep offsets valid.
    additional.pop('comfyui_additions', None)
    manifest.update(additional)
    if existing_manifest.get('source') != source:
        manifest['source'] = deepcopy(existing_manifest.get('source', {}))
        manifest['extension_sources'] = list(existing_manifest.get('extension_sources', [])) + [source]
    import uuid
    manifest['conditioning_revision'] = uuid.uuid4().hex
    return embeddings, offsets, clip_l_lengths, clip_g_lengths, manifest


def export_artist_conditioning(args) -> Tuple[Path, Path]:
    output_path = Path(args.output_path)
    if output_path.suffix.lower() != ".safetensors":
        raise ValueError("--output_path must end with .safetensors.")
    if int(args.batch_size) < 1:
        raise ValueError("--batch_size must be at least 1.")
    manifest_path = manifest_path_for_library(output_path)
    if not args.overwrite and (output_path.exists() or manifest_path.exists()):
        raise FileExistsError(
            f"Output already exists ({output_path} or {manifest_path}); pass --overwrite to replace it."
        )

    requested_names = getattr(args, 'artist_names', None)
    if requested_names is None:
        requested_names = read_artist_names(args.artist_list)
    requested_names = list({normalize_artist_name(name): name for name in requested_names}.values())
    if not requested_names and not args.existing_library_path:
        raise ValueError('No artist tags were found in the enabled dataset subsets')
    existing_tensors = None
    existing_manifest = None
    skipped_existing: List[str] = []
    if args.existing_library_path:
        existing_tensors, existing_manifest = load_artist_conditioning_library(args.existing_library_path)
        names, skipped_existing = filter_names_missing_from_library(requested_names, existing_manifest)
        print(f"Existing library artists: {len(existing_manifest['artists'])}")
        print(f"New artists to encode: {len(names)}")
        if skipped_existing:
            print(f"Already present and skipped: {len(skipped_existing)}")
    else:
        names = requested_names
    prompts = format_artist_prompts(names, args.artist_format)
    device = resolve_device(args.device)
    compute_dtype = resolve_compute_dtype(args.compute_dtype, device)
    output_dtype = resolve_output_dtype(args.output_dtype)
    source = clip_source(args)
    if existing_tensors is not None:
        validate_extension_compatibility(
            existing_tensors,
            existing_manifest,
            artist_format=args.artist_format,
            output_dtype=output_dtype,
            source=source,
        )
    else:
        print(f"Artists: {len(names)}")

    all_sequences: List[torch.Tensor] = []
    all_l_lengths: List[int] = []
    all_g_lengths: List[int] = []
    if prompts:
        print(f"Loading SDXL CLIP-L + CLIP-G on {device} as {compute_dtype}...")
        tokenizer1, tokenizer2 = load_sdxl_tokenizers(args.tokenizer_cache_dir)
        if getattr(args, 'sdxl_model_path', None):
            text_encoder1, text_encoder2 = build_sdxl_clip_text_encoders(args.sdxl_model_path, device, compute_dtype)
        else:
            text_encoder1, text_encoder2 = build_separate_clip_text_encoders(args.clip_l_path, args.clip_g_path, device, compute_dtype)
        progress = tqdm(range(0, len(prompts), args.batch_size), desc="Encoding artists")
        for start in progress:
            batch_prompts = prompts[start : start + args.batch_size]
            sequences, lengths_l, lengths_g = encode_artist_batch(
                batch_prompts,
                tokenizer1,
                tokenizer2,
                text_encoder1,
                text_encoder2,
                device,
                output_dtype,
            )
            all_sequences.extend(sequences)
            all_l_lengths.extend(lengths_l)
            all_g_lengths.extend(lengths_g)

    if existing_tensors is not None:
        embeddings, offsets, clip_l_lengths, clip_g_lengths, manifest = merge_artist_conditioning_library(
            existing_tensors,
            existing_manifest,
            names,
            prompts,
            all_sequences,
            all_l_lengths,
            all_g_lengths,
            output_dtype=output_dtype,
            source=source,
            artist_format=args.artist_format,
        )
    else:
        embeddings = torch.cat(all_sequences, dim=0)
        retained_lengths = [sequence.shape[0] for sequence in all_sequences]
        offsets = torch.tensor(
            [0] + list(torch.tensor(retained_lengths, dtype=torch.int64).cumsum(0).tolist()),
            dtype=torch.int64,
        )
        clip_l_lengths = torch.tensor(all_l_lengths, dtype=torch.int32)
        clip_g_lengths = torch.tensor(all_g_lengths, dtype=torch.int32)
        manifest = build_manifest(
            names,
            prompts,
            offsets,
            clip_l_lengths,
            clip_g_lengths,
            output_dtype,
            source,
            args.artist_format,
        )
    paths = save_artist_conditioning_library(
        str(output_path),
        embeddings,
        offsets,
        clip_l_lengths,
        clip_g_lengths,
        manifest,
        overwrite=args.overwrite,
        extra_tensors={key: value for key, value in (existing_tensors or {}).items()
                       if key not in ('embeddings', 'offsets', 'clip_l_lengths', 'clip_g_lengths')},
    )
    size_mib = embeddings.numel() * embeddings.element_size() / (1024**2)
    print(
        f"Saved {len(manifest['artists'])} artists / {embeddings.shape[0]} content positions "
        f"({size_mib:.2f} MiB tensor data; {len(names)} newly encoded)."
    )
    print(f"Tensor file: {paths[0]}")
    print(f"Manifest: {paths[1]}")
    return paths


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export content-only SDXL CLIP artist conditioning.")
    parser.add_argument("--sdxl_model_path", help="Custom SDXL .safetensors checkpoint containing CLIP-L and CLIP-G.")
    parser.add_argument("--clip_l_path", help="CLIP-L Hugging Face directory or safetensors file")
    parser.add_argument("--clip_g_path", help="CLIP-G Hugging Face directory or safetensors file")
    parser.add_argument("--artist_list", required=True, help="UTF-8 text file with one artist string per line.")
    parser.add_argument("--output_path", required=True, help="Destination .safetensors file; a same-stem JSON manifest is also written.")
    parser.add_argument(
        "--existing_library_path",
        default=None,
        help=(
            "Optional existing artist-conditioning .safetensors library to extend. Names already present are "
            "skipped and only new names from --artist_list are encoded. Use --overwrite when updating the same path."
        ),
    )
    parser.add_argument("--artist_format", default="{name}", help="Prompt template containing exactly one {name} placeholder.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, etc.")
    parser.add_argument("--compute_dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--output_dtype", choices=["fp32", "fp16", "bf16"], default="fp16")
    parser.add_argument("--tokenizer_cache_dir", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch_size must be at least 1.")
    try:
        export_artist_conditioning(args)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
