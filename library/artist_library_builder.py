"""Discover dataset artists and prepare a training-local CLIP library snapshot."""

import gc
import json
import logging
from pathlib import Path
from types import SimpleNamespace
import uuid

from library.caption_processing import (
    extract_artist_conditioning_from_rendered_text,
    is_merged_caption_text,
    parse_merged_caption_sections,
)
from llm_adapter_lib.jina.artist_conditioning import normalize_artist_name

logger = logging.getLogger(__name__)


def collect_dataset_artist_names(dataset_group):
    """Scan raw image/NPZ/tar metadata captions, including every merged section.

    Dataset loading has already resolved captions and metadata.jsonl entries.
    Discovery does not render captions, consume RNG, or apply training dropout.
    """
    names = {}
    for child in dataset_group.datasets:
        for key, info in child.image_data.items():
            subset = child.image_to_subset[key]
            if not getattr(subset, 'enable_artist_conditioning_library', False):
                continue
            caption = str(info.caption or '')
            texts = list(parse_merged_caption_sections(caption).values()) if is_merged_caption_text(caption) else [caption]
            texts.extend([getattr(subset, 'caption_prefix', None), getattr(subset, 'caption_suffix', None)])
            for text in filter(None, texts):
                separator = getattr(subset, 'caption_separator', ',')
                if separator and separator != ',':
                    text = text.replace(separator, ',')
                _, found = extract_artist_conditioning_from_rendered_text(
                    text, getattr(subset, 'artist_tag_format', '@ {artist}')
                )
                for name in found:
                    names.setdefault(normalize_artist_name(name), name)
    return list(names.values())


def _prepare(args, dataset_group):
    from llm_adapter_lib.jina.export_sdxl_artist_conditioning import export_artist_conditioning

    names = collect_dataset_artist_names(dataset_group)
    if not names:
        raise ValueError('No artist tags were found in subsets with enable_artist_conditioning_library=true; check artist_tag_format')
    existing = getattr(args, 'artist_conditioning_library_path', None)
    manifest = {}
    if existing:
        if getattr(args, 'artist_conditioning_consolidate', False):
            from llm_adapter_lib.jina.consolidate_artist_conditioning import consolidate_artist_conditioning_library
            existing = str(consolidate_artist_conditioning_library(existing))
        manifest = json.loads(Path(existing).with_suffix('.json').read_text(encoding='utf-8'))
        if manifest.get('comfyui_additions'):
            raise ValueError('Consolidate ComfyUI sidecar additions with --artist_conditioning_consolidate before extending a library')
        known = {entry['normalized_name'] for entry in manifest['artists']}
        if all(normalize_artist_name(name) in known for name in names):
            logger.info('All %d dataset artists already exist; CLIP towers will not be loaded.', len(names))
            return existing
    output = getattr(args, 'artist_conditioning_library_output_path', None)
    if output is None:
        output = Path(args.output_dir or '.') / f'artist-conditioning-{uuid.uuid4().hex}.safetensors'
    if existing and Path(output).resolve() == Path(existing).resolve():
        raise ValueError('The generated artist library must use a different output path from the supplied library')
    output_dtype = manifest.get('dtype', 'float16')
    output_dtype = {'float16': 'fp16', 'float32': 'fp32', 'bfloat16': 'bf16'}[output_dtype]
    export_args = SimpleNamespace(
        artist_names=names, artist_list=None, output_path=str(output), existing_library_path=existing,
        sdxl_model_path=getattr(args, 'artist_conditioning_sdxl_model_path', None),
        clip_l_path=getattr(args, 'artist_conditioning_clip_l_path', None),
        clip_g_path=getattr(args, 'artist_conditioning_clip_g_path', None),
        artist_format=getattr(args, 'artist_conditioning_prompt_format', None) or manifest.get('artist_format', '{name}'),
        batch_size=args.artist_conditioning_batch_size,
        device=args.artist_conditioning_device, compute_dtype='auto', output_dtype=output_dtype,
        tokenizer_cache_dir=getattr(args, 'tokenizer_cache_dir', None), overwrite=False,
    )
    path, _ = export_artist_conditioning(export_args)
    return str(path)


def prepare_artist_conditioning_library(args, dataset_group, accelerator):
    """Build once on rank zero, then share the path or failure with every rank."""
    checkpoint = getattr(args, 'artist_conditioning_sdxl_model_path', None)
    clip_l = getattr(args, 'artist_conditioning_clip_l_path', None)
    clip_g = getattr(args, 'artist_conditioning_clip_g_path', None)
    if not (checkpoint or clip_l or clip_g):
        return
    if bool(checkpoint) == bool(clip_l or clip_g) or bool(clip_l) != bool(clip_g):
        raise ValueError('Supply --artist_conditioning_sdxl_model_path or both --artist_conditioning_clip_l_path and --artist_conditioning_clip_g_path')
    if not getattr(args, 'adapter_jina', False):
        raise ValueError('Automatic artist libraries require --adapter_jina')
    result = [None, None]
    if accelerator.is_main_process:
        try:
            result[0] = _prepare(args, dataset_group)
        except Exception as error:
            result[1] = f'{type(error).__name__}: {error}'
        finally:
            # Release the temporary CLIP towers before loading Jina and the UNet.
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    if accelerator.num_processes > 1:
        from accelerate.utils import broadcast_object_list
        broadcast_object_list(result)
    if result[1]:
        raise RuntimeError(f'Artist library preparation failed: {result[1]}')
    args.artist_conditioning_library_path = result[0]
    # A generated/consolidated snapshot is already self-contained.
    args.artist_conditioning_consolidate = False
