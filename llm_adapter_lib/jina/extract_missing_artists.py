#!/usr/bin/env python3
"""Extract unique missing artist names from artist-conditioning warning logs."""

import argparse
import ast
import re
from pathlib import Path
from typing import List, Sequence, Tuple


WARNING_PREFIX = "Skipping artist-conditioning entries missing from "
WARNING_SUFFIX = (
    ". Their @/by caption fields were removed from the Jina prompt and no auxiliary CLIP rows "
    "will be used for them."
)
WARNING_SUFFIXES = (WARNING_SUFFIX, WARNING_SUFFIX.replace("@/by", "@"))


def normalize_artist_name(name: str) -> str:
    """Match the case/whitespace normalization used by library lookup."""

    return re.sub(r"\s+", " ", name.strip()).lower()


def _parse_warning_body(body: str) -> List[str]:
    """Find and decode the repr-formatted name list after the library path."""

    # Work backwards because a Windows library path may itself contain a
    # colon. The first suffix that parses as a Python list is the names field.
    separators = [match.start() for match in re.finditer(r":\s", body)]
    for separator in reversed(separators):
        names_text = body[separator + 2 :].strip()
        try:
            names = ast.literal_eval(f"[{names_text}]")
        except (SyntaxError, ValueError):
            continue
        if isinstance(names, list) and names and all(isinstance(name, str) for name in names):
            return names
    raise ValueError(f"Could not parse missing artist names from warning body: {body!r}")


def extract_missing_artists(text: str) -> Tuple[List[str], int]:
    """Return unique missing artists in first-seen order and warning count."""

    names: List[str] = []
    seen = set()
    warning_count = 0
    cursor = 0

    while True:
        start = text.find(WARNING_PREFIX, cursor)
        if start < 0:
            break
        body_start = start + len(WARNING_PREFIX)
        endings = [(text.find(suffix, body_start), suffix) for suffix in WARNING_SUFFIXES]
        endings = [(offset, suffix) for offset, suffix in endings if offset >= 0]
        end, matched_suffix = min(endings, default=(-1, ""))
        next_warning = text.find(WARNING_PREFIX, body_start)
        if end < 0 or (next_warning >= 0 and next_warning < end):
            raise ValueError(
                "Found an artist-conditioning warning without its expected ending near "
                f"character {start}. The input log may be truncated."
            )
        warning_count += 1
        for name in _parse_warning_body(text[body_start:end]):
            normalized = normalize_artist_name(name)
            if normalized in seen:
                continue
            seen.add(normalized)
            names.append(name)
        cursor = end + len(matched_suffix)

    return names, warning_count


def write_artist_list(input_path: str, output_path: str) -> Tuple[int, int]:
    source = Path(input_path)
    destination = Path(output_path)
    if not source.is_file():
        raise FileNotFoundError(f"Input log file not found: {source}")

    text = source.read_text(encoding="utf-8-sig")
    names, warning_count = extract_missing_artists(text)
    if warning_count == 0:
        raise ValueError(f"No artist-conditioning missing-entry warnings were found in {source}.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("".join(f"{name}\n" for name in names), encoding="utf-8")
    return warning_count, len(names)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract a unique artist list from artist-conditioning missing-entry warnings."
    )
    parser.add_argument("--input_path", required=True, help="UTF-8 text file containing copied training warnings.")
    parser.add_argument("--output_path", required=True, help="Destination text file with one unique artist per line.")
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        warning_count, artist_count = write_artist_list(args.input_path, args.output_path)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    print(f"Read {warning_count} warnings and wrote {artist_count} unique artists to {args.output_path}")


if __name__ == "__main__":
    main()
