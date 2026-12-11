#!/usr/bin/env python3
"""Extract unique @ artist names from ordinary and merged .txt captions.

Uses the production merged-caption parser without importing torch or models.
Merged NLP bodies are not searched: only trigger and tags sections contribute.
"""
import argparse
import os
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def caption_files(directory, recursive=False):
    def on_error(error):
        raise error
    for folder, subdirs, filenames in os.walk(directory, followlinks=False, onerror=on_error):
        subdirs.sort()
        for name in sorted(filenames):
            if Path(name).suffix.lower() == ".txt":
                yield Path(folder) / name
        if not recursive:
            break


def artists_from_caption(text, runtime, artist_tag_format="@ {artist}"):
    if runtime.is_merged_caption_text(text):
        sections = runtime.parse_merged_caption_sections(text)
        # Explicit artist fields only. This avoids pulling handles or prose
        # out of descriptions, transcribed text, and other NLP sections.
        text = "\n".join(sections.get(section, "") for section in ("trigger", "tags"))
    _, names = runtime.extract_artist_conditioning_from_rendered_text(text, artist_tag_format)
    return names


def extract_directory(input_path, output_path, recursive=False, artist_tag_format="@ {artist}"):
    from tools.preview_dataset_captions import load_caption_runtime
    source = Path(input_path).expanduser().resolve()
    destination = Path(output_path).expanduser().resolve()
    if not source.is_dir():
        raise ValueError(f"Input directory does not exist: {source}")
    # Avoid turning an actual paired caption into the artist-list output.
    stem = destination.stem
    if stem.lower().endswith("_merged_captions"):
        raise ValueError("Output must not be a merged caption sidecar")
    extensions = (".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif", ".avif", ".jxl", ".npz")
    if any(destination.with_suffix(ext).is_file() for ext in extensions):
        raise ValueError("Output must not overwrite an image/latent caption sidecar")
    runtime = load_caption_runtime()
    runtime.artist_tag_regex(artist_tag_format)
    seen, names, scanned = set(), [], 0
    for file in caption_files(source, recursive):
        if file.resolve() == destination:
            continue
        try:
            extracted = artists_from_caption(file.read_text(encoding="utf-8-sig"), runtime, artist_tag_format)
        except (OSError, ValueError, UnicodeError) as error:
            raise ValueError(f"Could not read caption {file}: {error}") from error
        scanned += 1
        for name in extracted:
            # Same lower-case/whitespace normalization as library lookup.
            name = re.sub(r"\s+", " ", name.strip())
            key = name.casefold()
            if key not in seen:
                seen.add(key)
                names.append(name)
        if scanned % 10000 == 0:
            print(f"Scanned {scanned} captions; {len(names)} unique artists", flush=True)
    if not scanned:
        raise ValueError(f"No .txt captions found in {source}; use --recursive to include subdirectories")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n", dir=destination.parent,
                                         prefix=".artists-", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            for name in names:
                handle.write(name + "\n")
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return scanned, len(names)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_path", "--input-path", required=True, type=Path, help="Directory of .txt captions (images need not be present)")
    parser.add_argument("--output_path", "--output-path", required=True, type=Path, help="Output artist list, one name per line")
    parser.add_argument("--artist_tag_format", "--artist-tag-format", default="@ {artist}", help="Same {artist} template as dataset artist_tag_format")
    parser.add_argument("--recursive", action="store_true", help="Include subdirectories")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        scanned, count = extract_directory(args.input_path, args.output_path, args.recursive, args.artist_tag_format)
    except (OSError, ValueError) as error:
        print(f"Artist extraction failed: {error}", file=sys.stderr)
        return 1
    print(f"Scanned {scanned} captions; wrote {count} unique artists to {args.output_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
