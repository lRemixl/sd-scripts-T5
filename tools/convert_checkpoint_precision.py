"""Convert a single safetensors checkpoint without loading all its weights into RAM.

Examples:
    python tools/convert_checkpoint_precision.py model.safetensors --dtype fp16
    python tools/convert_checkpoint_precision.py model.safetensors --dtype bf16 --output model_bf16.safetensors
"""

import argparse
import json
import math
import os
from pathlib import Path
import struct
import tempfile

import torch
from safetensors import safe_open


FLOAT_DTYPES = {"F64", "F32", "F16", "BF16"}
DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "U16": 2, "I16": 2, "U32": 4, "I32": 4,
               "U64": 8, "I64": 8, "F64": 8, "F32": 4, "F16": 2, "BF16": 2,
               "F8_E4M3": 1, "F8_E5M2": 1, "F8_E4M3FN": 1, "F8_E8M0": 1}


def convert_checkpoint(source, output=None, dtype="fp16"):
    source = Path(source).resolve()
    if source.suffix.lower() != ".safetensors" or not source.is_file():
        raise ValueError("Input must be an existing single .safetensors checkpoint.")
    if dtype not in {"fp16", "bf16"}:
        raise ValueError("dtype must be fp16 or bf16.")
    output = Path(output).resolve() if output else source.with_name(source.stem + "_" + dtype + ".safetensors")
    if output == source or output.exists():
        raise FileExistsError(f"Refusing to overwrite input or existing output: {output}")
    if output.suffix.lower() != ".safetensors":
        raise ValueError("Output must end in .safetensors.")
    target_dtype = torch.float16 if dtype == "fp16" else torch.bfloat16
    target_code = "F16" if dtype == "fp16" else "BF16"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    converted = 0
    try:
        with safe_open(str(source), framework="pt", device="cpu") as checkpoint:
            header = {}
            if checkpoint.metadata() is not None:
                header["__metadata__"] = checkpoint.metadata()
            offset = 0
            keys = list(checkpoint.keys())
            for key in keys:
                view = checkpoint.get_slice(key)
                original_code, shape = view.get_dtype(), view.get_shape()
                code = target_code if original_code in FLOAT_DTYPES else original_code
                if code not in DTYPE_BYTES:
                    raise ValueError(f"Unsupported safetensors dtype {code!r} for {key!r}; no output written.")
                size = math.prod(shape) * DTYPE_BYTES[code]
                header[key] = {"dtype": code, "shape": shape, "data_offsets": [offset, offset + size]}
                offset += size
            encoded = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            encoded += b" " * ((-len(encoded)) % 8)
            with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".precision-", suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(struct.pack("<Q", len(encoded)))
                handle.write(encoded)
                for index, key in enumerate(keys, 1):
                    tensor = checkpoint.get_tensor(key)
                    if checkpoint.get_slice(key).get_dtype() in FLOAT_DTYPES:
                        tensor = tensor.to(target_dtype)
                        if not bool(torch.isfinite(tensor).all()):
                            raise ValueError(
                                f"Non-finite values after converting {key!r}. FP16 may overflow; try BF16. "
                                "The source may also already contain NaN/Inf. No output published."
                            )
                        converted += 1
                    raw = tensor.contiguous().reshape(-1).view(torch.uint8).numpy()
                    handle.write(memoryview(raw))
                    del raw, tensor
                    if index == 1 or index % 100 == 0 or index == len(keys):
                        print(f"Writing {index}/{len(keys)} tensors", flush=True)
                handle.flush()
                os.fsync(handle.fileno())
        # Validate header/index coverage before publishing. Tensor bytes were
        # written directly from the checked, cast tensors, one at a time.
        with safe_open(str(temporary), framework="pt", device="cpu") as check:
            if list(check.keys()) != keys:
                raise RuntimeError("Output tensor index validation failed.")
        # Atomic, no-overwrite publication, including protection against a file
        # appearing after the initial existence check. Temp is on the same disk.
        os.link(temporary, output)
        print(f"Saved: {output}\nConverted floating tensors: {converted}; total tensors: {len(keys)}\n"
              f"Size: {source.stat().st_size / 1024**3:.3f} -> {output.stat().st_size / 1024**3:.3f} GiB", flush=True)
        return output
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", help="Single input .safetensors checkpoint (never modified).")
    parser.add_argument("--dtype", choices=["fp16", "bf16"], required=True)
    parser.add_argument("--output", help="Defaults to <input stem>_<dtype>.safetensors; never overwrites.")
    args = parser.parse_args()
    try:
        convert_checkpoint(args.input, args.output, args.dtype)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
