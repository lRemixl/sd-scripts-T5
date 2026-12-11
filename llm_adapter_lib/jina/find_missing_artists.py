#!/usr/bin/env python3
r"""Compare caption artist tags with an artist-conditioning JSON manifest.

Example:
    python llm_adapter_lib/jina/find_missing_artists.py \
        --existing_library_path artists.json --input_path /path/to/captions \
        --artist_format "@ {artist}" --recursive --output_path missing_artists.txt

Only the Python standard library is required; model weights are never loaded.
"""

import argparse
import json
import re
from pathlib import Path
from typing import List, Pattern, Sequence, Set, Tuple


def normalize_artist_name(name: str) -> str:
    """Use the same case/whitespace normalization as artist-library lookup."""
    return re.sub(r"\s+", " ", name.strip()).lower()


def load_library_names(path: Path) -> Set[str]:
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(manifest, dict) or not isinstance(manifest.get("artists"), list):
        raise ValueError("Library JSON must contain an 'artists' list of artist entries.")
    names = set()
    for index, entry in enumerate(manifest["artists"]):
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str) or not entry["name"].strip():
            raise ValueError(f"Library artist entry {index} must contain a non-empty 'name' string.")
        names.add(normalize_artist_name(entry["name"]))
    return names


def compile_artist_pattern(artist_format: str) -> Pattern[str]:
    if artist_format.count("{artist}") != 1:
        raise ValueError("--artist_format must contain exactly one {artist} placeholder.")
    prefix, suffix = artist_format.split("{artist}")
    if any(brace in prefix + suffix for brace in "{}"):
        raise ValueError("--artist_format must contain no other placeholders or braces.")

    def literal_pattern(text: str) -> str:
        # Treat template text literally, while allowing varying amounts of
        # whitespace between words in a tag (as in the training parser).
        return "".join(r"\s+" if part.isspace() else re.escape(part) for part in re.split(r"(\s+)", text))

    return re.compile(literal_pattern(prefix) + r"(?P<artist>.+?)" + literal_pattern(suffix), re.IGNORECASE)


def extract_caption_artists(text: str, pattern: Pattern[str], caption_separator: str = ",") -> List[str]:
    """Match whole caption fields, preserving name punctuation and spelling."""
    names = []
    for line in text.splitlines():
        for field in line.split(caption_separator):
            match = pattern.fullmatch(field.strip())
            if match is not None:
                name = re.sub(r"\s+", " ", match.group("artist")).strip()
                if name:
                    names.append(name)
    return names


def write_missing_artists(
    existing_library_path: str,
    input_path: str,
    output_path: str,
    artist_format: str = "@ {artist}",
    recursive: bool = False,
    caption_separator: str = ",",
) -> Tuple[int, int]:
    """Write unique missing names; return (caption file count, missing count)."""
    if not caption_separator:
        raise ValueError("--caption_separator must not be empty.")
    pattern = compile_artist_pattern(artist_format)
    library = Path(existing_library_path).resolve()
    source = Path(input_path).resolve()
    destination = Path(output_path).resolve()
    if destination == library:
        raise ValueError("Output path must not overwrite the existing library JSON.")
    known_names = load_library_names(library)

    if source.is_dir():
        candidates = source.rglob("*") if recursive else source.iterdir()
        captions = sorted(
            (path for path in candidates if path.is_file() and path.suffix.lower() == ".txt"),
            key=lambda path: path.as_posix(),
        )
        # A previous report inside the dataset must not become a caption.
        captions = [path for path in captions if path.resolve() != destination]
    elif source.is_file() and source.suffix.lower() == ".txt":
        if source == destination:
            raise ValueError("Output path must not overwrite the input caption file.")
        captions = [source]
    else:
        raise ValueError(f"Input must be a directory or a .txt caption file: {source}")
    if not captions:
        raise ValueError(f"No .txt caption files found in {source}; use --recursive to include subdirectories.")

    missing = []
    seen = set(known_names)
    for caption in captions:
        text = caption.read_text(encoding="utf-8-sig")
        for name in extract_caption_artists(text, pattern, caption_separator):
            normalized = normalize_artist_name(name)
            if normalized not in seen:
                seen.add(normalized)
                missing.append(name)

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("".join(f"{name}\n" for name in missing), encoding="utf-8")
    return len(captions), len(missing)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--existing_library_path", "--existing_library", required=True,
        help="Existing artist-conditioning .json manifest (no .safetensors file needed).",
    )
    parser.add_argument("--input_path", required=True, help="Caption directory, image-caption directory, or single .txt file.")
    parser.add_argument("--output_path", default="missing_artists.txt", help="Output list (default: missing_artists.txt). Replaced on each run.")
    parser.add_argument("--artist_format", default="@ {artist}", help='Caption tag template, e.g. "@ {artist}" or "by {artist}".')
    parser.add_argument("--recursive", action="store_true", help="Include .txt files in subdirectories.")
    parser.add_argument("--caption_separator", default=",", help="Separator between tags within each line (default: comma).")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        file_count, artist_count = write_missing_artists(
            args.existing_library_path, args.input_path, args.output_path,
            args.artist_format, args.recursive, args.caption_separator,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Scanned {file_count} caption files and wrote {artist_count} unique missing artists to {args.output_path}")


if __name__ == "__main__":
    main()
