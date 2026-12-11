import importlib.util
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file, load_file


spec = importlib.util.spec_from_file_location("precision_converter", Path(__file__).parents[1] / "tools/convert_checkpoint_precision.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize("dtype,target", [("fp16", torch.float16), ("bf16", torch.bfloat16)])
def test_conversion_preserves_metadata_keys_integers_and_source(tmp_path, dtype, target):
    source = tmp_path / "model.safetensors"
    tensors = {"weight": torch.randn(3, 4), "scalar": torch.tensor(1.25, dtype=torch.float64),
               "empty": torch.empty(0, 2), "index": torch.tensor([1, 2]), "mask": torch.tensor([True, False])}
    save_file(tensors, str(source), metadata={"format": "pt", "description": "unchanged"})
    original = source.read_bytes()
    output = module.convert_checkpoint(source, dtype=dtype)
    loaded = load_file(str(output))
    for key, value in tensors.items():
        expected = value.to(target) if value.is_floating_point() else value
        assert loaded[key].dtype == expected.dtype
        torch.testing.assert_close(loaded[key], expected, rtol=0, atol=0)
    with safe_open(str(output), framework="pt") as check:
        assert check.metadata() == {"format": "pt", "description": "unchanged"}
    assert source.read_bytes() == original
    with pytest.raises(FileExistsError):
        module.convert_checkpoint(source, dtype=dtype)


def test_overflow_leaves_no_output_and_bf16_succeeds(tmp_path):
    source = tmp_path / "model.safetensors"
    save_file({"weight": torch.tensor([1e10])}, str(source))
    with pytest.raises(ValueError, match="Non-finite"):
        module.convert_checkpoint(source, dtype="fp16")
    assert not (tmp_path / "model_fp16.safetensors").exists()
    assert not list(tmp_path.glob(".precision-*"))
    assert load_file(str(module.convert_checkpoint(source, dtype="bf16")))["weight"].isfinite().all()


def test_never_overwrites_input(tmp_path):
    source = tmp_path / "model.safetensors"
    save_file({"weight": torch.ones(2)}, str(source))
    with pytest.raises(FileExistsError):
        module.convert_checkpoint(source, source)
