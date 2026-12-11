"""Local, uncompressed NPZ tar archives with matching JSONL metadata."""
import io
import json
import os
import tarfile
from functools import lru_cache
from pathlib import Path

import numpy as np


def is_member(path):
    return "::" in os.fspath(path) and os.fspath(path).split("::", 1)[0].lower().endswith(".tar")


def archive_paths(path):
    path = Path(path)
    return [path] if path.is_file() and path.suffix.lower() == ".tar" else sorted(path.glob("*.tar")) if path.is_dir() else []


def index(path):
    archive = Path(path).resolve()
    metadata = archive.with_name(archive.stem + "_metadata.jsonl")
    a, m = archive.stat(), metadata.stat()
    return _index(str(archive), a.st_size, a.st_mtime_ns, m.st_size, m.st_mtime_ns)


@lru_cache(maxsize=32)
def _index(archive, archive_size, archive_time, metadata_size, metadata_time):
    records = {}
    metadata = Path(archive).with_name(Path(archive).stem + "_metadata.jsonl")
    for number, line in enumerate(metadata.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        name = record.get("filename")
        if not isinstance(name, str) or name in records or not name.lower().endswith(".npz"):
            raise ValueError(f"Invalid or duplicate NPZ filename at {metadata}:{number}")
        if not isinstance(record.get("caption", ""), str):
            raise ValueError(f"Caption must be a string at {metadata}:{number}")
        records[name] = record
    with tarfile.open(archive, "r:") as handle:
        seen = set()
        for member in handle:
            if not member.isfile() or not member.name.lower().endswith(".npz"):
                continue
            if member.name in seen:
                raise ValueError(f"Duplicate tar member {member.name}")
            seen.add(member.name)
            if member.name not in records:
                raise ValueError(f"Missing metadata for {archive}::{member.name}")
            record = records[member.name]
            for key, actual in (("offset_data", member.offset_data), ("size", member.size)):
                if key in record and int(record[key]) != actual:
                    raise ValueError(f"Stale {key} metadata for {archive}::{member.name}")
                record[key] = actual
            if member.offset_data + member.size > archive_size:
                raise ValueError(f"Truncated tar member {member.name}")
        if seen != set(records):
            raise ValueError(f"Metadata references absent members in {archive}")
    return records


def load_npz(path):
    archive, name = os.fspath(path).split("::", 1)
    record = index(archive)[name]
    with open(archive, "rb") as handle:
        handle.seek(record["offset_data"])
        payload = handle.read(record["size"])
    if len(payload) != record["size"]:
        raise ValueError(f"Incomplete NPZ payload: {path}")
    with np.load(io.BytesIO(payload), allow_pickle=False) as data:
        result = {key: data[key] for key in data.files}
    for key in ("original_size", "crop_ltrb", "latents_dtype"):
        if record.get(key) is not None:
            result[key] = np.asarray(record[key])
    return result


def dataset_entries(path):
    entries = []
    for archive in archive_paths(path):
        for name, record in index(archive).items():
            member = str(archive.resolve()) + "::" + name
            shape = record.get("latent_shape")
            if shape is None:
                shape = load_npz(member)["latents"].shape
            if len(shape) != 3 or min(shape) <= 0:
                raise ValueError(f"Expected unbatched CHW latents: {member}")
            resolution = (int(shape[2]) * 8, int(shape[1]) * 8)
            if record.get("bucket_reso") is not None and tuple(record["bucket_reso"]) != resolution:
                raise ValueError(f"Latent shape disagrees with bucket resolution: {member}")
            entries.append((member, record.get("caption", ""), resolution))
    return entries


def package_latents(source, output, caption_suffix="_merged_captions.txt"):
    source, output = Path(source).resolve(), Path(output).resolve()
    metadata = output.with_name(output.stem + "_metadata.jsonl")
    if output.exists() or metadata.exists():
        raise FileExistsError("Package output must not already exist")
    files = sorted(source.rglob("*.npz"))
    if not files:
        raise ValueError("No NPZ files to package")
    records = []
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with tarfile.open(output, "w:") as archive:
            for path in files:
                name = path.relative_to(source).as_posix()
                caption_path = path.with_name(path.stem + caption_suffix)
                if not caption_path.exists():
                    caption_path = path.with_suffix(".txt")
                caption = caption_path.read_text(encoding="utf-8").strip() if caption_path.exists() else ""
                with np.load(path, allow_pickle=False) as data:
                    shape = data["latents"].shape
                    if len(shape) != 3:
                        raise ValueError(f"Expected CHW latents: {path}")
                    record = {"filename": name, "caption": caption, "latent_shape": list(shape),
                              "bucket_reso": [shape[2] * 8, shape[1] * 8]}
                    for key in ("original_size", "crop_ltrb", "latents_dtype"):
                        if key in data:
                            record[key] = data[key].tolist()
                archive.add(path, arcname=name, recursive=False)
                records.append(record)
        with tarfile.open(output, "r:") as archive:
            members = {member.name: member for member in archive}
        for record in records:
            member = members[record["filename"]]
            record.update(offset_data=member.offset_data, size=member.size)
        metadata.write_text("".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records), encoding="utf-8")
        dataset_entries(output)
    except BaseException:
        output.unlink(missing_ok=True)
        metadata.unlink(missing_ok=True)
        raise
    return output, metadata
