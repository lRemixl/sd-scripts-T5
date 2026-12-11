from pathlib import Path
import subprocess
import sys

import pytest

from llm_adapter_lib.jina.extract_caption_artists import extract_directory
from tests.test_merged_nlp_captions import nlp_caption
from tests.test_merged_caption_v2 import _v2


def test_plain_and_merged_captions_are_deduplicated_without_prose(tmp_path):
    (tmp_path / "1.txt").write_text("\ufeffsolo, @ Artist   One, by matching the silhouettes, @ d.y.x.", encoding="utf-8")
    (tmp_path / "2_merged_captions.txt").write_text(nlp_caption(
        ("trigger", "@ ARTIST ONE\n@ O'Brien\n@ #b7282e"),
        ("tags", "solo, @ Artist Two"),
        ("short", "@ Not A Trigger\nBy contrast, a person stands.")), encoding="utf-8")
    (tmp_path / "3.TXT").write_text(_v2(("trigger", "@ Artist Two"), ("tags", "solo, @ Third Artist")), encoding="utf-8")
    output = tmp_path / "artists.txt"
    assert extract_directory(tmp_path, output) == (3, 6)
    assert output.read_text(encoding="utf-8").splitlines() == ["Artist One", "d.y.x.", "O'Brien", "#b7282e", "Artist Two", "Third Artist"]
    assert extract_directory(tmp_path, output) == (3, 6)


def test_recursive_is_opt_in_and_no_artists_is_valid(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    (tmp_path / "plain.txt").write_text("By a lake, a tree stands.")
    (nested / "caption.txt").write_text("@ Hidden Artist")
    output = tmp_path / "artists.txt"
    assert extract_directory(tmp_path, output) == (1, 0)
    assert output.read_text() == ""
    assert extract_directory(tmp_path, output, recursive=True) == (2, 1)
    assert output.read_text() == "Hidden Artist\n"


def test_bad_merged_caption_preserves_previous_output(tmp_path):
    (tmp_path / "1.txt").write_text("<<<ANIME_MULTI_CAPTIONS_V5>>>\nunfinished")
    output = tmp_path / "artists.txt"
    output.write_text("Previous list\n")
    with pytest.raises(ValueError, match="1.txt"):
        extract_directory(tmp_path, output)
    assert output.read_text() == "Previous list\n"


def test_cannot_overwrite_paired_caption(tmp_path):
    caption = tmp_path / "1.txt"
    caption.write_text("@ Artist")
    (tmp_path / "1.webp").write_bytes(b"not decoded")
    with pytest.raises(ValueError, match="sidecar"):
        extract_directory(tmp_path, caption)
    assert caption.read_text() == "@ Artist"


def test_cli_works_from_another_directory_without_models(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "caption.txt").write_text("@ Artist One")
    script = Path(__file__).resolve().parents[1] / "llm_adapter_lib/jina/extract_caption_artists.py"
    output = tmp_path / "artists.txt"
    result = subprocess.run([sys.executable, str(script), "--input_path", str(data), "--output_path", str(output), "--recursive"],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert output.read_text() == "Artist One\n"
