"""Export seeded examples of the captions produced by a dataset TOML config.

Run from any directory; no models, image decoding, or CUDA imports are needed.
Python 3.10 uses the repository's existing `toml` dependency; 3.11+ uses tomllib.
"""
from __future__ import annotations

import argparse
import ast
import copy
import json
import logging
import math
import os
import random
import re
import shutil
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".avif", ".jxl"}


def load_caption_runtime(extra_names=()):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from library import caption_processing
    return SimpleNamespace(**vars(caption_processing))


def subset_defaults(runtime):
    """Read training's dataset defaults without importing its ML dependencies."""
    path = ROOT / "library/config_util.py"
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    defaults = {}
    for class_name in ("BaseSubsetParams", "DreamBoothSubsetParams"):
        node = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
        for field in node.body:
            if isinstance(field, ast.AnnAssign) and isinstance(field.target, ast.Name) and field.value is not None:
                defaults[field.target.id] = eval(
                    compile(ast.Expression(body=field.value), str(path), "eval"), {"train_util": runtime},
                )
    # Dataset dataclasses contain historical tuple defaults here; the normal
    # training argument parser supplies their scalar values.
    defaults["caption_separator"] = ","
    defaults["keep_tokens_separator"] = ""
    return defaults


def read_config(path):
    text = path.read_text(encoding="utf-8-sig")
    try:
        import tomllib
    except ImportError:
        import toml as tomllib
    return tomllib.loads(text)


def resolve_path(value, base):
    if "://" in str(value):
        raise ValueError(f"Preview requires local data; download this source first: {value}")
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def configured_subsets(config, defaults, honor_artist_library=False):
    if not config.get("datasets"):
        raise ValueError("The config must contain at least one [[datasets]] with [[datasets.subsets]].")
    for dataset_index, dataset in enumerate(config["datasets"], 1):
        for subset_index, subset in enumerate(dataset.get("subsets", []), 1):
            settings = copy.deepcopy(defaults)
            for scope in (config.get("general", {}), dataset, subset):
                settings.update({key: value for key, value in scope.items() if value is not None and key != "subsets"})
            # Match training's caption_prefix/add_prefix fallback rule.
            scopes = (subset, dataset, config.get("general", {}))
            settings["caption_prefix"] = next(
                (scope["caption_prefix"] for scope in scopes if scope.get("caption_prefix") is not None),
                next((scope["add_prefix"] for scope in scopes if scope.get("add_prefix") is not None), None),
            )
            if not honor_artist_library:
                settings["enable_artist_conditioning_library"] = False
            for key in ("merged_caption_suffix", "merged_caption_mode_weights", "merged_caption_section_dropout"):
                settings[key] = settings.get(key) or defaults[key]
            repeats = settings["num_repeats"]
            if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 0:
                raise ValueError(f"dataset {dataset_index}, subset {subset_index}: num_repeats must be a non-negative integer")
            yield dataset_index, subset_index, SimpleNamespace(**settings)


@dataclass
class CaptionSource:
    source: str
    caption: str | None = None
    caption_source: str | None = None


def metadata_sources(path, tar_path=None, image_dir=None, caption_separator=',', enable_wildcard=False):
    from library.dataset_metadata import load_dataset_metadata, caption_from_metadata
    for filename, record in load_dataset_metadata(path, image_dir, resolve_filenames=tar_path is None).items():
        source = f"{tar_path}::{filename}" if tar_path else str(filename)
        caption = caption_from_metadata(record, caption_separator, enable_wildcard)
        yield CaptionSource(source, caption, str(path))


def source_candidates(subset, base, recursive=False, exclude_dir=None):
    if getattr(subset, "metadata_file", None):
        path = resolve_path(subset.metadata_file, base)
        yield from metadata_sources(path, image_dir=resolve_path(subset.image_dir, base) if subset.image_dir else None, caption_separator=subset.caption_separator, enable_wildcard=subset.enable_wildcard)
        return
    if not subset.image_dir:
        raise ValueError("Each preview subset needs image_dir or a metadata_file JSONL.")
    path = resolve_path(subset.image_dir, base)
    if not path.exists():
        raise FileNotFoundError(f"Dataset source not found: {path}")
    if path.suffix.lower() == ".tar" and path.is_file():
        metadata = path.with_name(path.stem + "_metadata.jsonl")
        yield from metadata_sources(metadata, path)
        return
    if not path.is_dir():
        raise ValueError(f"Expected an image directory or latent .tar file: {path}")
    if getattr(subset, "downloaded_huggingface_tar", False):
        tars = sorted(item for item in path.iterdir() if item.is_file() and item.suffix.lower() == ".tar")
        if not tars:
            raise ValueError(f"No downloaded latent .tar files in {path}")
        for tar in tars:
            yield from metadata_sources(tar.with_name(tar.stem + "_metadata.jsonl"), tar)
        return
    info_cache = path / 'metadata_cache.json'
    if getattr(subset, 'cache_info', False) and info_cache.is_file():
        yield from metadata_sources(info_cache)
        return
    paths = path.rglob("*") if recursive else path.iterdir()
    images, latents = [], []
    for item in paths:
        if exclude_dir is not None and item.is_relative_to(exclude_dir):
            continue
        suffix = item.suffix.lower()
        # Large merged datasets have hundreds of thousands of caption files;
        # don't retain them or stat every sidecar just to preview a few images.
        if suffix not in IMAGE_EXTENSIONS and suffix != ".npz":
            continue
        if item.is_file():
            (latents if suffix == ".npz" else images).append(item)
    image_stems = {item.with_suffix("") for item in images}
    # Also permit inspection after images were deleted following latent caching.
    images.extend(item for item in latents if item.with_suffix("") not in image_stems)
    for image in sorted(images):
        yield CaptionSource(str(image))


class SourceImageResolver:
    """Find original pixels for local images or latent records; index roots once."""

    def __init__(self, base, output, image_root=None):
        self.base = base
        self.output = output
        self.image_root = image_root
        self.indexes = {}

    @staticmethod
    def key(value):
        value = str(value).replace("\\", "/")
        return value.casefold() if os.name == "nt" else value

    def indexed_image(self, root, name):
        if root not in self.indexes:
            if not root.is_dir():
                raise ValueError(f"Original image directory not found: {root}")
            relative, basenames = {}, {}
            for path in root.rglob("*"):
                if path.is_relative_to(self.output) or path.suffix.lower() not in IMAGE_EXTENSIONS or not path.is_file():
                    continue
                relative.setdefault(self.key(path.relative_to(root).with_suffix("")), []).append(path)
                basenames.setdefault(self.key(path.stem), []).append(path)
            self.indexes[root] = relative, basenames
        relative, basenames = self.indexes[root]
        stem = Path(name.replace("\\", "/")).with_suffix("")
        matches = relative.get(self.key(stem)) or basenames.get(self.key(stem.name), [])
        return self.unique_image(matches, name)

    @staticmethod
    def unique_image(matches, source):
        if len(matches) > 1:
            raise ValueError(f"Ambiguous original image for {source}: " + ", ".join(str(path) for path in matches))
        return matches[0] if matches else None

    def resolve(self, source, subset):
        is_member = "::" in source.source
        name = source.source.split("::", 1)[-1]
        path = Path(name.replace("\\", "/"))
        if not is_member:
            path = resolve_path(path, self.base)
            if path.suffix.lower() in IMAGE_EXTENSIONS and path.is_file():
                return path
        root = self.image_root or getattr(subset, "ip_adapter_image_dir", None)
        if root:
            image = self.indexed_image(resolve_path(root, self.base), name)
        elif not is_member:
            # A loose NPZ can still have its original image beside it.
            image = self.unique_image([
                item for item in path.parent.iterdir()
                if item.stem == path.stem and item.suffix.lower() in IMAGE_EXTENSIONS and item.is_file()
            ], source.source)
        else:
            image = None
        if image is None:
            raise ValueError(
                f"No original image available for {source.source}. --copy-images cannot reconstruct pixels from latents; "
                "supply --image-root (or subset ip_adapter_image_dir) containing matching original images."
            )
        return image


def copy_image(source, destination):
    # Exclusive creation retains the exporter's no-overwrite behavior. Copy
    # bytes without decoding/re-encoding, preserving the source image format.
    with source.open("rb") as reader, destination.open("xb") as writer:
        shutil.copyfileobj(reader, writer)


def select_sources(candidates, limit, rng):
    """Uniformly sample at most limit sources without retaining a whole JSONL."""
    selected = []
    seen = 0
    for seen, source in enumerate(candidates, 1):
        if not limit or len(selected) < limit:
            selected.append(source)
        else:
            index = rng.randrange(seen)
            if index < limit:
                selected[index] = source
    return sorted(selected, key=lambda source: source.source), seen


def read_source_caption(source, subset, runtime):
    if source.caption is not None:
        return source.caption, source.caption_source
    base_name = os.path.splitext(source.source)[0]
    tokens = base_name.split("_")
    face_base = "_".join(tokens[:-4]) if len(tokens) >= 5 else base_name
    candidates = []
    if subset.use_merged_captions:
        candidates.extend([base_name + subset.merged_caption_suffix, face_base + subset.merged_caption_suffix])
    candidates.extend([base_name + subset.caption_extension, face_base + subset.caption_extension])
    for candidate in dict.fromkeys(candidates):
        path = Path(candidate)
        if path.is_file():
            lines = path.read_text(encoding="utf-8-sig").splitlines(keepends=True)
            if not lines:
                raise ValueError(f"Caption file is empty: {path}")
            caption = "".join(lines).strip() if getattr(subset, "caption_format", "auto") == "nlp" else runtime.select_caption_text(lines, source.source, subset.enable_wildcard)
            return caption, str(path)
    return subset.class_tokens or "", None


def export_previews(args):
    config_path = args.dataset_config.resolve()
    output = args.output_dir.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Output must be a new or empty directory: {output}")
    if args.samples_per_image < 1 or args.limit_per_subset < 0 or args.epoch < 1 or args.step < 0 or args.max_train_steps < 1:
        raise ValueError("samples-per-image, epoch and max-train-steps must be positive; limit and step must be non-negative")
    runtime = load_caption_runtime()
    config = read_config(config_path)
    defaults = subset_defaults(runtime)
    subsets = list(configured_subsets(config, defaults, args.honor_artist_library))
    analyze = getattr(args, "analyze", False)
    tokenizer_path = getattr(args, "tokenizer_path", None)
    if tokenizer_path and not analyze:
        raise ValueError("--tokenizer-path requires --analyze")
    tokenizer = None
    if tokenizer_path:
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        tokenizer.no_padding()
        tokenizer.no_truncation()
    if analyze:
        from tools.caption_preview_analysis import CaptionAnalysis
    if not subsets:
        raise ValueError("No [[datasets.subsets]] entries were found.")
    base = args.data_root.resolve() if args.data_root else config_path.parent
    image_resolver = SourceImageResolver(base, output, args.image_root) if args.copy_images else None
    state = SimpleNamespace(
        current_epoch=args.epoch, current_step=args.step, max_train_steps=args.max_train_steps,
        log_caption_dropout=False, log_caption_tag_dropout=False, replacements={},
    )
    summary = {
        "dataset_config": str(config_path), "data_root": str(base), "seed": args.seed,
        "epoch": args.epoch, "step": args.step, "samples_per_image": args.samples_per_image,
        "limit_per_subset": args.limit_per_subset, "respect_repeats": args.respect_repeats,
        "copy_images": args.copy_images, "image_root": str(args.image_root) if args.image_root else None,
        "artist_library": "text extraction only; no library loaded" if args.honor_artist_library else "ignored; triggers kept in text",
        "subsets": [], "total_captions": 0, "total_images_copied": 0,
    }
    production_globals = runtime.process_caption.__globals__
    choose_modes = production_globals["choose_merged_caption_modes"]
    selected_modes = []

    def observe_modes(sections, weights, options=None):
        modes = choose_modes(sections, weights) if options is None else choose_modes(sections, weights, options)
        selected_modes[:] = modes
        return modes

    output.mkdir(parents=True, exist_ok=True)
    random_state = random.getstate()
    random.seed(args.seed)
    selection_rng = random.Random(args.seed)
    production_globals["choose_merged_caption_modes"] = observe_modes
    try:
        with (output / "manifest.jsonl").open("x", encoding="utf-8") as manifest:
            for dataset_index, subset_index, subset in subsets:
                analysis = CaptionAnalysis(tokenizer) if analyze else None
                label = f"dataset_{dataset_index:03d}/subset_{subset_index:03d}"
                settings = {key: value for key, value in vars(subset).items() if key in defaults}
                stats = {
                    "dataset": dataset_index, "subset": subset_index, "settings": settings,
                    "sources_available": 0, "sources_previewed": 0, "captions_written": 0,
                    "empty_captions": 0, "missing_sidecars": 0, "selected_modes": Counter(),
                    "images_copied": 0,
                }
                if subset.num_repeats == 0:
                    stats["skipped"] = "num_repeats=0"
                    summary["subsets"].append(stats)
                    continue
                subset._merged_caption_options = runtime.get_merged_caption_options(subset)
                sources, seen = select_sources(
                    source_candidates(subset, base, args.recursive, exclude_dir=output),
                    args.limit_per_subset, selection_rng,
                )
                if not sources:
                    raise ValueError(f"{label}: no images, cached NPZ samples or latent metadata records found")
                stats["sources_available"] = seen
                stats["sources_previewed"] = len(sources)
                print(f"{label}: previewing {len(sources)} of {seen} sources", flush=True)
                subset_output = output / label
                subset_output.mkdir(parents=True, exist_ok=True)
                repetitions = subset.num_repeats if args.respect_repeats else 1
                for source_index, source in enumerate(sources, 1):
                    image_source = image_resolver.resolve(source, subset) if image_resolver else None
                    caption, caption_source = read_source_caption(source, subset, runtime)
                    if analysis:
                        analysis.source(caption, subset, runtime)
                    stats["missing_sidecars"] += caption_source is None
                    stem = Path(source.source.replace("\\", "/").split("::")[-1]).stem
                    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", stem)[:100].rstrip(". ") or "sample"
                    for draw in range(1, args.samples_per_image * repetitions + 1):
                        selected_modes.clear()
                        if analysis:
                            state._caption_diagnostics = {"merged_input": runtime.is_merged_caption_text(caption)}
                        text, artists = runtime.process_caption(
                            state, subset, caption, source.source, return_artist_conditioning=True,
                        )
                        relative_output = Path(label) / f"{source_index:06d}_{stem}.draw_{draw:03d}.txt"
                        image_output = relative_output.with_suffix(image_source.suffix) if image_source else None
                        if image_output:
                            copy_image(image_source, output / image_output)
                            stats["images_copied"] += 1
                        with (output / relative_output).open("x", encoding="utf-8", newline="\n") as handle:
                            handle.write(text)
                        record = {
                            "dataset": dataset_index, "subset": subset_index, "source": source.source,
                            "caption_source": caption_source, "draw": draw,
                            "output": relative_output.as_posix(), "selected_modes": list(selected_modes),
                            "image_source": str(image_source) if image_source else None,
                            "image_output": image_output.as_posix() if image_output else None,
                            "artist_conditioning_names": artists, "empty": not bool(text.strip()),
                            "caption": text,
                        }
                        if analysis:
                            record["diagnostics"] = state._caption_diagnostics
                            analysis.observe(text, state._caption_diagnostics, caption_source)
                        manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
                        stats["captions_written"] += 1
                        stats["empty_captions"] += record["empty"]
                        if selected_modes:
                            stats["selected_modes"]["+".join(selected_modes)] += 1
                if analysis:
                    stats["analysis"] = analysis.report()
                summary["subsets"].append(stats)
                summary["total_captions"] += stats["captions_written"]
                summary["total_images_copied"] += stats["images_copied"]
        with (output / "summary.json").open("x", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
    finally:
        random.setstate(random_state)
        production_globals["choose_merged_caption_modes"] = choose_modes
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-config", "--dataset_config", type=Path, required=True)
    parser.add_argument("--output-dir", "--output_dir", "--output", type=Path, required=True, help="New or empty output folder; source data is never modified")
    parser.add_argument("--samples-per-image", type=int, default=3, help="Independent caption draws per selected source (default: 3)")
    parser.add_argument("--limit-per-subset", type=int, default=100, help="Uniformly sample up to this many sources per subset; 0 means all (default: 100)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-root", type=Path, help="Resolve relative dataset paths here; default: beside the dataset TOML")
    parser.add_argument("--recursive", action="store_true", help="Include images in subdirectories; normal training scans only the subset directory")
    parser.add_argument("--copy-images", action="store_true", help="Copy a matching image beside each sampled .txt file; multiple caption draws create multiple image/caption pairs")
    parser.add_argument("--image-root", type=Path, help="Original image directory for latent/metadata sources in --copy-images mode; searched recursively by relative stem, then basename")
    parser.add_argument("--respect-repeats", action="store_true", help="Multiply draws per image by num_repeats (otherwise recorded but not multiplied)")
    parser.add_argument("--honor-artist-library", action="store_true", help="Honor subset library flags: remove artist fields from text and record lookup names, without loading the library")
    parser.add_argument("--analyze", action="store_true", help="Include caption distributions, selection diagnostics and field cleanup counts in summary.json")
    parser.add_argument("--tokenizer-path", type=Path, help="Local tokenizer.json for optional token-length analysis; requires --analyze")
    parser.add_argument("--epoch", type=int, default=1, help="Epoch for caption_dropout_every_n_epochs (default: 1)")
    parser.add_argument("--step", type=int, default=0, help="Training step for token warmup (default: 0)")
    parser.add_argument("--max-train-steps", type=int, default=1000, help="Scale fractional token warmup against this step count")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        summary = export_previews(args)
    except (OSError, ValueError, TypeError, ImportError) as error:
        print(f"Caption preview failed: {error}", file=sys.stderr)
        return 1
    print(f"Wrote {summary['total_captions']} captions to {args.output_dir.resolve()}")
    if args.copy_images:
        print(f"Copied {summary['total_images_copied']} matching images.")
    print("See manifest.jsonl for sources and selected modes, and summary.json for effective settings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
