from pathlib import Path
from types import SimpleNamespace

import pytest

from library.checkpoint_retention import prune_epoch_checkpoints, validate_epoch_retention


def weights(output, name, epochs):
    for epoch in epochs:
        (output / f"{name}-epoch-{epoch:06d}.safetensors").write_bytes(b"checkpoint")


def states(output, name, epochs):
    for epoch in epochs:
        path = output / f"{name}-epoch-{epoch:06d}-state"
        path.mkdir()
        (path / "optimizer.bin").write_bytes(b"state")


def test_keep_saved_epoch_count_and_preserve_other_files(tmp_path):
    name = "model[1]"
    weights(tmp_path, name, [2, 4, 6, 8, 10])
    weights(tmp_path, "another-run", [2, 4])
    untouched = ["model[1]-final.safetensors", "model[1]-step-0000001.safetensors",
                 "model1-epoch-000002.safetensors", "model[1]-epoch-2.safetensors"]
    for filename in untouched:
        (tmp_path / filename).write_bytes(b"untouched")
    prune_epoch_checkpoints(tmp_path, [name], 8, 2)
    assert [epoch for epoch in (2, 4, 6, 8, 10)
            if (tmp_path / f"{name}-epoch-{epoch:06d}.safetensors").exists()] == [6, 8, 10]
    assert all((tmp_path / filename).read_bytes() == b"untouched" for filename in untouched)
    assert (tmp_path / "another-run-epoch-000002.safetensors").exists()


def test_full_training_components_and_separate_state_limit(tmp_path):
    weights(tmp_path, "model", [1, 2, 3, 4])
    weights(tmp_path, "llm_adapter", [1, 2, 3, 4])
    states(tmp_path, "model", [1, 2, 3, 4])
    for name in ("model-final-state", "model-step-0000001-state"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "state.bin").write_bytes(b"preserve")
    prune_epoch_checkpoints(tmp_path, ["model", "llm_adapter"], 4, 2,
                            state_prefix="model", keep_states=1)
    for prefix in ("model", "llm_adapter"):
        assert sorted(path.name for path in tmp_path.glob(f"{prefix}-epoch-*.safetensors")) == [
            f"{prefix}-epoch-000003.safetensors", f"{prefix}-epoch-000004.safetensors"]
    assert [path.name for path in tmp_path.glob("model-epoch-*-state")] == ["model-epoch-000004-state"]
    assert (tmp_path / "model-final-state/state.bin").read_bytes() == b"preserve"
    assert (tmp_path / "model-step-0000001-state/state.bin").read_bytes() == b"preserve"


def test_unset_model_limit_and_explicit_state_limit(tmp_path):
    weights(tmp_path, "model", [1, 2, 3])
    states(tmp_path, "model", [1, 2, 3])
    prune_epoch_checkpoints(tmp_path, ["model"], 3, None, state_prefix="model", keep_states=1)
    assert len(list(tmp_path.glob("*.safetensors"))) == 3
    assert len(list(tmp_path.glob("*-state"))) == 1


def test_missing_new_save_does_not_prune_existing_files(tmp_path):
    weights(tmp_path, "model", [1, 2])
    prune_epoch_checkpoints(tmp_path, ["model"], 3, 1)
    assert len(list(tmp_path.glob("*.safetensors"))) == 2


def test_unset_retention_keeps_everything(tmp_path):
    weights(tmp_path, "model", [1, 2, 3])
    states(tmp_path, "model", [1, 2, 3])
    assert prune_epoch_checkpoints(tmp_path, ["model"], 3, None,
                                   state_prefix="model", keep_states=None) == []
    assert len(list(tmp_path.iterdir())) == 6


@pytest.mark.parametrize("name", ["save_last_n_epochs", "save_last_n_epochs_state"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_invalid_retention_is_rejected(name, value):
    with pytest.raises(ValueError, match=name):
        validate_epoch_retention(SimpleNamespace(**{name: value}))


def test_redirected_state_directory_is_not_followed(tmp_path, monkeypatch):
    output = tmp_path / "output"
    output.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    protected = outside / "keep.txt"
    protected.write_text("preserve", encoding="utf-8")
    states(output, "model", [1, 2])
    old = output / "model-epoch-000001-state"
    resolve = Path.resolve

    # Simulate resolution through a Windows junction without requiring permission
    # to create one on every CI machine. No recursive deletion may use this path.
    def redirected(path, *args, **kwargs):
        return outside if path == old else resolve(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", redirected)
    prune_epoch_checkpoints(output, [], 2, None, state_prefix="model", keep_states=1)
    assert old.is_dir() and protected.read_text(encoding="utf-8") == "preserve"


def test_locked_old_checkpoint_does_not_interrupt_training(tmp_path, monkeypatch, caplog):
    weights(tmp_path, "model", [1, 2])
    old = tmp_path / "model-epoch-000001.safetensors"
    unlink = Path.unlink

    def locked(path, *args, **kwargs):
        if path == old:
            raise PermissionError("file in use")
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", locked)
    prune_epoch_checkpoints(tmp_path, ["model"], 2, 1)
    assert old.exists() and (tmp_path / "model-epoch-000002.safetensors").exists()
    assert "Could not remove" in caplog.text


@pytest.mark.parametrize("backend,selection", [("full", "unet"), ("full", "adapter"),
                                              ("lora", "unet"), ("lycoris", "unet")])
def test_epoch_retention_in_training_and_resume(tmp_path, monkeypatch, backend, selection):
    from tests import test_release_integration as release
    from library import jina_training
    if backend == "lycoris":
        pytest.importorskip("lycoris.kohya")
    original = release.args
    configurations = []

    def configure(network=False, extra=()):
        config = original(network, extra)
        config.max_train_epochs = 5
        config.save_every_n_epochs = 1
        config.save_last_n_epochs = 2
        config.save_state = True
        config.save_last_n_epochs_state = 1 if backend == "lycoris" else None
        if backend == "lycoris":
            config.network_module = "lycoris.kohya"
            config.network_args = ["preset=full-no-shared-timestep", "algo=locon", "conv_dim=2", "conv_alpha=2"]
        configurations.append(config)
        return config

    monkeypatch.setattr(release, "args", configure)
    release.test_two_step_training_matrix(tmp_path, monkeypatch, backend != "full", selection)
    output = tmp_path / "output"
    prefix = "llm_adapter" if backend == "full" and selection == "adapter" else "model"
    assert sorted(path.name for path in output.glob(f"{prefix}-epoch-*.safetensors")) == [
        f"{prefix}-epoch-000004.safetensors", f"{prefix}-epoch-000005.safetensors"]
    state_epochs = sorted(path.name for path in output.glob("model-epoch-*-state"))
    assert state_epochs == (["model-epoch-000005-state"] if backend == "lycoris" else [
        "model-epoch-000004-state", "model-epoch-000005-state"])
    assert (output / f"{prefix}-final.safetensors").exists()
    assert (output / f"{prefix}-step-0000001.safetensors").exists()
    assert (output / "model-final-state").is_dir()
    assert (output / "model-step-0000001-state").is_dir()

    if backend == "lora":
        config = configurations[0]
        config.resume = str(output / "model-epoch-000004-state")
        config.max_train_epochs = 6
        jina_training.train(config, network=True)
        assert sorted(path.name for path in output.glob("model-epoch-*.safetensors")) == [
            "model-epoch-000005.safetensors", "model-epoch-000006.safetensors"]
        assert (output / "model-epoch-000006-state").is_dir()


def test_failed_epoch_save_does_not_prune_previous_checkpoint(tmp_path, monkeypatch):
    from tests import test_release_integration as release
    from library import jina_training
    original_args = release.args
    original_save = jina_training.safetensors_metadata.save_weights_with_metadata_fallback

    def configure(network=False, extra=()):
        config = original_args(network, extra)
        config.max_train_epochs = 4
        config.save_every_n_epochs = 1
        config.save_last_n_epochs = 2
        return config

    def fail_epoch_three(save, file, *args, **kwargs):
        if str(file).endswith("epoch-000003.safetensors"):
            raise OSError("simulated save failure")
        return original_save(save, file, *args, **kwargs)

    monkeypatch.setattr(release, "args", configure)
    monkeypatch.setattr(jina_training.safetensors_metadata, "save_weights_with_metadata_fallback", fail_epoch_three)
    with pytest.raises(OSError, match="simulated save failure"):
        release.test_two_step_training_matrix(tmp_path, monkeypatch, True, "unet")
    assert sorted(path.name for path in (tmp_path / "output").glob("model-epoch-*.safetensors")) == [
        "model-epoch-000001.safetensors", "model-epoch-000002.safetensors"]
