"""Create a bounded-memory training snapshot of a base library and sidecars."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import struct
import time
import uuid

import torch
from safetensors import safe_open


@contextmanager
def _source_lock(manifest):
    # Same OS lock/file as the ComfyUI writer; also serializes training ranks.
    with Path(str(manifest) + ".lock").open("a+b") as handle:
        handle.seek(0, 2)
        if not handle.tell():
            handle.write(b"\0")
            handle.flush()
        deadline = time.monotonic() + 600
        while True:
            try:
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Timed out consolidating {manifest}")
                time.sleep(.05)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _inspect(path, entries):
    from .artist_conditioning import FORMAT_NAME, FORMAT_VERSION, normalize_artist_name
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if metadata.get("format") != FORMAT_NAME or metadata.get("version") != str(FORMAT_VERSION):
            raise ValueError(f"Invalid artist tensor format: {path}")
        rows = handle.get_slice("embeddings")
        shape = rows.get_shape()
        dtype = rows[0:0].dtype
        offsets = handle.get_tensor("offsets").to(torch.int64).clone()
        lengths_l = handle.get_tensor("clip_l_lengths").to(torch.int32).clone()
        lengths_g = handle.get_tensor("clip_g_lengths").to(torch.int32).clone()
        if len(shape) != 2 or shape[1] != 2048 or not dtype.is_floating_point:
            raise ValueError(f"Invalid embeddings shape/dtype: {path}")
        if offsets.shape != (len(entries)+1,) or lengths_l.shape != (len(entries),) or lengths_g.shape != (len(entries),):
            raise ValueError(f"Artist counts disagree with tensors: {path}")
        if (not len(entries) or offsets[0] != 0 or offsets[-1] != shape[0]
                or bool((offsets[1:] <= offsets[:-1]).any())
                or bool(((lengths_l < 0) | (lengths_l > 75) | (lengths_g < 0) | (lengths_g > 75)).any())
                or not torch.equal(offsets[1:]-offsets[:-1], torch.maximum(lengths_l, lengths_g).to(torch.int64))):
            raise ValueError(f"Invalid artist ranges: {path}")
        for i, entry in enumerate(entries):
            if (entry.get("id") != i or not entry.get("normalized_name")
                    or normalize_artist_name(entry.get("name", "")) != entry["normalized_name"]
                    or entry.get("offset_start") != offsets[i].item() or entry.get("offset_end") != offsets[i+1].item()
                    or entry.get("clip_l_content_tokens") != lengths_l[i].item()
                    or entry.get("clip_g_content_tokens") != lengths_g[i].item()):
                raise ValueError(f"Invalid artist index entry {i}: {path}")
        # Validate without loading the complete embedding tensor into RAM.
        for start in range(0, shape[0], 4096):
            if not bool(torch.isfinite(rows[start:start+4096]).all()):
                raise ValueError(f"Non-finite artist rows: {path}")
    with path.open("rb") as source:
        header_size = struct.unpack("<Q", source.read(8))[0]
        header = json.loads(source.read(header_size))
    return dict(path=path, header=header, data_start=8+header_size,
                offsets=offsets, l=lengths_l, g=lengths_g, dtype=dtype, entries=entries)


def consolidate_artist_conditioning_library(path):
    """Return an immutable base+sidecar snapshot path; preserve all input files.

    An unchanged snapshot is reused across ranks/runs. The manifest is published
    last under a shared source lock. Partial snapshots are safely rebuilt.
    """
    from .artist_conditioning import FORMAT_NAME, FORMAT_VERSION, manifest_path_for_library, public_provenance
    path = Path(path).resolve()
    manifest_path = manifest_path_for_library(path)
    with _source_lock(manifest_path):
        if Path(str(manifest_path) + ".merge-journal.json").exists():
            raise RuntimeError("Artist library has an interrupted ComfyUI main-file update; recover it using the ComfyUI library loader before consolidating")
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        if (manifest.get("format") != FORMAT_NAME or manifest.get("version") != FORMAT_VERSION
                or manifest.get("embedding_dim") != 2048):
            raise ValueError("Unsupported artist manifest format/version")
        additions = manifest.get("comfyui_additions", [])
        if not additions:
            return str(path)
        if not isinstance(additions, list) or manifest.get("comfyui_additions_version") != 1:
            raise ValueError("Unsupported artist sidecar index")
        sources = [(path, manifest.get("artists", []))]
        for shard in additions:
            relative = shard.get("file")
            if not isinstance(relative, str) or Path(relative).is_absolute():
                raise ValueError("Sidecar path must be relative")
            resolved = (path.parent / relative).resolve()
            if not resolved.is_relative_to(path.parent) or resolved == path:
                raise ValueError("Sidecar path must stay within the library directory")
            sources.append((resolved, shard.get("artists", [])))
        if any(not isinstance(entries, list) or not entries for _, entries in sources):
            raise ValueError("Each artist tensor source must have a non-empty artist index")
        signatures = [(str(source), source.stat().st_size, source.stat().st_mtime_ns, source.stat().st_ino)
                      for source, _ in sources]
        fingerprint = hashlib.sha256(manifest_bytes + json.dumps(signatures).encode()).hexdigest()
        output = path.with_name(path.stem + ".consolidated-" + fingerprint[:24] + ".safetensors")
        if output.suffix.lower() != ".safetensors" or output in [source for source, _ in sources]:
            raise ValueError("Consolidation output must be a separate .safetensors file")
        output_manifest = manifest_path_for_library(output)
        if output.exists() and output_manifest.exists():
            previous = json.loads(output_manifest.read_bytes())
            if previous.get("consolidated_from", {}).get("fingerprint") == fingerprint:
                with safe_open(str(output), framework="pt", device="cpu") as handle:
                    if (handle.metadata() or {}).get("consolidation_fingerprint") == fingerprint:
                        return str(output)
            # Never replace a completed snapshot that another process could map.
            raise FileExistsError(f"Consolidation output already exists for different inputs: {output}")
        parts = [_inspect(source, entries) for source, entries in sources]
        if any(part["dtype"] != parts[0]["dtype"] for part in parts):
            raise ValueError("Artist sidecar dtype differs from base library")
        entries, offsets, seen = [], [0], set()
        for part in parts:
            for entry in part["entries"]:
                name = entry["normalized_name"]
                if name in seen:
                    raise ValueError(f"Duplicate artist in sidecars: {name}")
                seen.add(name)
                count = entry["offset_end"]-entry["offset_start"]
                entries.append(dict(entry, id=len(entries), offset_start=offsets[-1], offset_end=offsets[-1]+count))
                offsets.append(offsets[-1]+count)
        arrays = {
            "offsets": torch.tensor(offsets, dtype=torch.int64),
            "clip_l_lengths": torch.cat([part["l"] for part in parts]),
            "clip_g_lengths": torch.cat([part["g"] for part in parts]),
        }
        payloads = {}
        base_header = parts[0]["header"]
        for key, description in base_header.items():
            if key == "__metadata__" or key in arrays:
                continue
            ranges = []
            for part in parts if key == "embeddings" else parts[:1]:
                start, end = part["header"][key]["data_offsets"]
                ranges.append((part["path"], part["data_start"]+start, end-start))
            shape = [offsets[-1], 2048] if key == "embeddings" else description["shape"]
            payloads[key] = (description["dtype"], shape, ranges)
        for key, tensor in arrays.items():
            payloads[key] = ("I64" if key == "offsets" else "I32", list(tensor.shape), tensor.numpy().tobytes())
        header = {"__metadata__": dict(base_header.get("__metadata__", {}), artist_count=str(len(entries)),
                                      consolidation_fingerprint=fingerprint)}
        position = 0
        for key, (dtype, shape, data) in payloads.items():
            size = len(data) if isinstance(data, bytes) else sum(count for _, _, count in data)
            header[key] = dict(dtype=dtype, shape=shape, data_offsets=[position, position+size])
            position += size
        encoded = json.dumps(header, separators=(",", ":")).encode()
        encoded += b" "*((-len(encoded)) % 8)
        merged = dict(manifest, artists=entries, conditioning_revision=fingerprint,
                      consolidated_from=dict(fingerprint=fingerprint))
        for key in ("source", "extension_sources"):
            if key in merged:
                merged[key] = public_provenance(merged[key])
        merged.pop("comfyui_additions", None)
        merged.pop("comfyui_additions_version", None)
        output.parent.mkdir(parents=True, exist_ok=True)
        nonce = uuid.uuid4().hex
        tensor_temp = output.with_name("."+output.name+"."+nonce+".tmp")
        json_temp = output_manifest.with_name("."+output_manifest.name+"."+nonce+".tmp")
        try:
            with tensor_temp.open("wb") as dest:
                dest.write(struct.pack("<Q", len(encoded)))
                dest.write(encoded)
                for _, _, data in payloads.values():
                    if isinstance(data, bytes):
                        dest.write(data)
                    else:
                        for source, offset, count in data:
                            with source.open("rb") as src:
                                src.seek(offset)
                                while count:
                                    chunk = src.read(min(count, 8*1024*1024))
                                    if not chunk:
                                        raise ValueError(f"Truncated artist tensor file: {source}")
                                    dest.write(chunk)
                                    count -= len(chunk)
                dest.flush()
                os.fsync(dest.fileno())
            with json_temp.open("w", encoding="utf-8") as dest:
                json.dump(merged, dest, ensure_ascii=False, indent=2)
                dest.flush()
                os.fsync(dest.fileno())
            # Detect unsupported external edits even while ComfyUI writers are locked.
            current = [(str(source), source.stat().st_size, source.stat().st_mtime_ns, source.stat().st_ino) for source, _ in sources]
            if current != signatures or manifest_path.read_bytes() != manifest_bytes:
                raise RuntimeError("Artist library changed while consolidating; retry")
            os.replace(tensor_temp, output)
            os.replace(json_temp, output_manifest)
        finally:
            tensor_temp.unlink(missing_ok=True)
            json_temp.unlink(missing_ok=True)
        return str(output)
