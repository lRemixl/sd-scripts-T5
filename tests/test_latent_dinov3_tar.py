import io
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn
from torch.nn import functional as F
import toml
from safetensors import SafetensorError

from library.latent_dinov3_data import CachedDINODataset, build_image_plan, crop_pixels
from library.latent_dinov3_tar import load_cached_latent
import train_latent_dinov3 as trainer


class Teacher(nn.Module):
    config = SimpleNamespace(num_register_tokens=0)

    def __init__(self):
        super().__init__()
        self.batches = []

    def forward(self, pixel_values):
        self.batches.append(tuple(pixel_values.shape))
        patches = F.avg_pool2d(pixel_values, 16).flatten(2).transpose(1, 2)
        return SimpleNamespace(last_hidden_state=torch.cat((patches.mean(1, keepdim=True), patches), dim=1))


class VAE:
    config = SimpleNamespace(_commit_hash="fake")

    def __init__(self):
        self.batches = []

    def encode(self, pixels):
        self.batches.append(tuple(pixels.shape))
        mean = F.avg_pool2d(pixels, 8).repeat(1, 11, 1, 1)[:, :32]
        return SimpleNamespace(latent_dist=SimpleNamespace(mean=mean, std=torch.full_like(mean, 0.1), mode=lambda: mean))


@pytest.fixture(autouse=True)
def small_cpu_thread_pool():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def write_archive(root, count=3, bf16=False, flipped=True, name="part"):
    images = root / "images"
    images.mkdir(exist_ok=True)
    archive_path = root / f"{name}.tar"
    rows = []
    with tarfile.open(archive_path, "w") as archive:
        for i in range(count):
            pixels = np.arange(64 * 80 * 3, dtype=np.uint8).reshape(64, 80, 3)
            Image.fromarray(pixels).save(images / f"{name}-{i}.png")
            latent = torch.full((32, 6, 8), 0.125 + i / 8)
            arrays = {"latents": latent.to(torch.bfloat16).view(torch.uint16).numpy() if bf16 else latent.numpy(),
                      "original_size": [80, 64], "crop_ltrb": [5, 5, 59, 43]}
            if bf16:
                arrays["latents_dtype"] = np.array("bfloat16")
            if flipped:
                flip = latent + 0.5
                arrays["latents_flipped"] = flip.to(torch.bfloat16).view(torch.uint16).numpy() if bf16 else flip.numpy()
            stream = io.BytesIO()
            np.savez(stream, **arrays)
            payload = stream.getvalue()
            member = tarfile.TarInfo(f"{name}-{i}.npz")
            member.size = len(payload)
            archive.addfile(member, io.BytesIO(payload))
            rows.append({"filename": member.name, "original_size": [80, 64], "bucket_reso": [64, 48],
                         "latent_shape": [32, 6, 8], "crop_ltrb": arrays["crop_ltrb"]})
    with tarfile.open(archive_path) as archive:
        for row in rows:
            member = archive.getmember(row["filename"])
            row.update(offset_data=member.offset_data, size=member.size)
    write_rows(archive_path, rows)
    return archive_path, rows


def write_rows(path, rows):
    path.with_name(path.stem + "_metadata.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def write_config(root, subsets, **settings):
    path = root / "dataset.toml"
    path.write_text(toml.dumps({"datasets": [{"resolution": 704, "batch_size": 2, **settings, "subsets": subsets}]}), encoding="utf-8")
    return path


def prepare(root, config, batch_size=2, vae=None, **extra):
    argv = ["prepare", "--dataset_config", str(config), "--teacher_model", "fake", "--cache_dir", str(root),
            "--device", "cpu", "--mixed_precision", "no", "--cache_batch_size", str(batch_size)]
    if vae is not None:
        argv.extend(["--vae", "fake"])
    args = trainer.build_parser().parse_args(argv)
    for key, value in extra.items():
        setattr(args, key, value)
    teacher = Teacher()
    with mock.patch.object(trainer, "load_teacher", return_value=(teacher, 3, [0, 0, 0], [1, 1, 1], {"fake": True})), \
            mock.patch.object(trainer, "load_vae", return_value=vae) as loader:
        trainer.prepare(args)
        assert loader.call_count == (1 if vae is not None else 0)
    return CachedDINODataset(root / "manifest.json", "all"), teacher


def test_local_latent_tar_and_images_bf16_flips_and_teacher_batching(tmp_path):
    archive, _ = write_archive(tmp_path, bf16=True)
    config = write_config(tmp_path, [{"latent_tar": archive.name, "image_dir": "images", "flip_aug": True}])
    dataset, teacher = prepare(tmp_path / "cache", config, batch_size=4)
    assert [s[0] for s in teacher.batches] == [4, 2]
    assert len(dataset) == 6
    assert {(r["width"], r["height"]) for r in dataset.records} == {(64, 48)}
    for i, record in enumerate(dataset.records):
        sample = dataset[i]
        value = 0.125 + (i // 2) / 8 + (0.5 if record["flip"] else 0)
        torch.testing.assert_close(sample["latents"].float(), torch.full((32, 6, 8), value))
        del sample


def test_legacy_downloaded_tar_directory_and_source_directory(tmp_path):
    write_archive(tmp_path, name="a", count=1)
    write_archive(tmp_path, name="b", count=1)
    config = write_config(tmp_path, [{"image_dir": ".", "downloaded_huggingface_tar": True, "source_image_dir": "images"}])
    plan = build_image_plan(config)
    assert len(plan) == 2
    assert {Path(r["latent_source"]["path"]).name for r in plan} == {"a.tar", "b.tar"}


def test_legacy_metadata_without_shapes_or_offsets_uses_npz(tmp_path):
    archive, rows = write_archive(tmp_path, count=1)
    write_rows(archive, [{"filename": rows[0]["filename"]}])
    config = write_config(tmp_path, [{"latent_tar": archive.name, "image_dir": "images"}])
    plan = build_image_plan(config)
    assert (plan[0]["width"], plan[0]["height"]) == (64, 48)
    assert plan[0]["cached_geometry"]["original_size"] == [80, 64]


def test_ambiguous_and_missing_image_matches_fail(tmp_path):
    archive, rows = write_archive(tmp_path, count=1)
    image = tmp_path / "images" / "part-0.png"
    nested = image.parent / "nested"
    nested.mkdir()
    image.rename(nested / image.name)
    other = image.parent / "other"
    other.mkdir()
    Image.new("RGB", (80, 64)).save(other / image.with_suffix(".jpg").name)
    config = write_config(tmp_path, [{"latent_tar": archive.name, "image_dir": "images"}])
    with pytest.raises(ValueError, match="Ambiguous"):
        build_image_plan(config)
    rows[0]["image_filename"] = "nested/part-0.png"
    write_rows(archive, rows)
    assert build_image_plan(config)[0]["source"]["path"].endswith("part-0.png")
    rows[0]["image_filename"] = "does-not-exist.png"
    write_rows(archive, rows)
    with pytest.raises(ValueError, match="No source image"):
        build_image_plan(config)
    rows[0].update(filename="missing.npz", image_filename="not-found.png")
    write_rows(archive, rows)
    with pytest.raises(ValueError, match="metadata/member mismatch"):
        build_image_plan(config)


def test_metadata_offsets_are_checked_against_local_member_identity(tmp_path):
    archive, rows = write_archive(tmp_path, count=2)
    rows[0]["offset_data"] = rows[1]["offset_data"]
    rows[0]["size"] = rows[1]["size"]
    write_rows(archive, rows)
    config = write_config(tmp_path, [{"latent_tar": archive.name, "image_dir": "images"}])
    with pytest.raises(ValueError, match="metadata/member mismatch"):
        build_image_plan(config)


def test_center_crop_uses_cover_resize_not_conditioning_crop_ltrb(tmp_path):
    archive, _ = write_archive(tmp_path, count=1)
    config = write_config(tmp_path, [{"latent_tar": archive.name, "image_dir": "images"}])
    record = build_image_plan(config)[0]
    actual = crop_pixels(record)
    with Image.open(tmp_path / "images" / "part-0.png") as image:
        expected = cv2.resize(np.array(image), (64, 51), interpolation=cv2.INTER_AREA)[1:49]
    torch.testing.assert_close(actual, torch.from_numpy(expected).permute(2, 0, 1).float() / 255)


def test_explicit_crop_metadata_and_preprocessed_views(tmp_path):
    archive, rows = write_archive(tmp_path, count=1)
    rows[0].update(resized_size=[96, 64], crop_box=[16, 8, 80, 56], random_crop=True)
    write_rows(archive, rows)
    subset = {"latent_tar": archive.name, "image_dir": "images", "latent_crop_mode": "metadata"}
    record = build_image_plan(write_config(tmp_path, [subset]))[0]
    with Image.open(tmp_path / "images" / "part-0.png") as image:
        expected = cv2.resize(np.array(image), (96, 64), interpolation=cv2.INTER_AREA)[8:56, 16:80]
    torch.testing.assert_close(crop_pixels(record), torch.from_numpy(expected).permute(2, 0, 1).float() / 255)
    subset["latent_crop_mode"] = "preprocessed"
    record = build_image_plan(write_config(tmp_path, [subset]))[0]
    with pytest.raises(ValueError, match="already have cached bucket size"):
        crop_pixels(record)
    Image.fromarray(expected).save(tmp_path / "images" / "part-0.png")
    torch.testing.assert_close(crop_pixels(record), torch.from_numpy(expected).permute(2, 0, 1).float() / 255)


def test_missing_flipped_latents_and_wrong_dimensions_are_rejected(tmp_path):
    archive, rows = write_archive(tmp_path, count=1, flipped=False)
    config = write_config(tmp_path, [{"latent_tar": archive.name, "image_dir": "images", "flip_aug": True}])
    record = build_image_plan(config)[1]
    with pytest.raises(ValueError, match="latents_flipped"):
        load_cached_latent(record)
    record["flip"] = False
    record["width"] = 80
    with pytest.raises(ValueError, match="never resized"):
        load_cached_latent(record)
    rows[0]["original_size"] = [100, 100]
    write_rows(archive, rows)
    with pytest.raises(ValueError, match="original_size"):
        crop_pixels(build_image_plan(config)[0])


def test_remote_hf_paths_require_downloaded_local_archives(tmp_path):
    config = write_config(tmp_path, [{"latent_tar": "hf://datasets/owner/data@revision/part.tar", "image_dir": "images"}])
    with pytest.raises(ValueError, match="local archives"):
        build_image_plan(config, 1)


def test_image_only_cache_batches_vae_and_sampling_is_batch_size_independent(tmp_path):
    write_archive(tmp_path, count=3)
    config = write_config(tmp_path, [{"image_dir": "images", "flip_aug": True}], resolution=[64, 48])
    first_vae, second_vae = VAE(), VAE()
    first, teacher = prepare(tmp_path / "one", config, batch_size=1, vae=first_vae, posterior="sample")
    second, _ = prepare(tmp_path / "many", config, batch_size=4, vae=second_vae, posterior="sample")
    assert [s[0] for s in second_vae.batches] == [4, 2]
    assert [s[0] for s in teacher.batches] == [1] * 6
    for i in range(len(first)):
        a, b = first[i], second[i]
        for key in a:
            torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
        del a, b


def test_partial_skip_existing_does_not_recompute_existing_views(tmp_path):
    archive, _ = write_archive(tmp_path, count=3)
    config = write_config(tmp_path, [{"latent_tar": archive.name, "image_dir": "images"}])
    root = tmp_path / "cache"
    dataset, _ = prepare(root, config)
    (root / dataset.records[1]["cache_file"]).unlink()
    _, teacher = prepare(root, config, skip_existing=True, batch_size=4)
    assert [s[0] for s in teacher.batches] == [1]


def test_fast_skip_only_checks_presence_and_updates_training_settings(tmp_path):
    archive, _ = write_archive(tmp_path, count=2)
    subset = {"latent_tar": archive.name, "image_dir": "images"}
    config = write_config(tmp_path, [subset])
    root = tmp_path / "cache"
    dataset, _ = prepare(root, config)
    # Deliberately unreadable data proves fast reuse doesn't inspect any pair.
    corrupt = root / dataset.records[0]["cache_file"]
    corrupt.write_bytes(b"incomplete")
    write_config(tmp_path, [{**subset, "num_repeats": 3}], batch_size=7)
    with mock.patch.object(trainer, "safe_open", side_effect=AssertionError("opened an existing header")), \
            mock.patch.object(trainer, "validate_pair", side_effect=AssertionError("validated an existing pair")), \
            mock.patch("safetensors.torch.load_file", side_effect=AssertionError("loaded existing tensors")), \
            mock.patch.object(trainer, "extract_teacher_features", side_effect=AssertionError("recomputed an existing view")):
        reused, teacher = prepare(root, config, skip_existing_fast=True)
    assert not teacher.batches
    assert all(r["batch_size"] == 7 and r["repeats"] == 3 for r in reused.records)
    assert corrupt.read_bytes() == b"incomplete"
    # Full checks remain the default with ordinary --skip_existing.
    with pytest.raises(SafetensorError, match="header|Header"):
        prepare(root, config, skip_existing=True)


def test_fast_skip_still_generates_only_missing_pair_files(tmp_path):
    archive, _ = write_archive(tmp_path, count=3)
    config = write_config(tmp_path, [{"latent_tar": archive.name, "image_dir": "images"}])
    root = tmp_path / "cache"
    dataset, _ = prepare(root, config)
    missing = root / dataset.records[1]["cache_file"]
    missing.unlink()
    with mock.patch.object(trainer, "safe_open", side_effect=AssertionError("opened existing header")), \
            mock.patch.object(trainer, "validate_pair", side_effect=AssertionError("validated existing pair")), \
            mock.patch("safetensors.torch.load_file", side_effect=AssertionError("loaded existing tensors")):
        reused, teacher = prepare(root, config, skip_existing_fast=True)
    assert missing.is_file()
    assert [s[0] for s in teacher.batches] == [1]
    sample = reused[1]
    torch.testing.assert_close(sample["latents"].float(), torch.full((32, 6, 8), 0.25))
    del sample


def test_mixed_cached_and_image_subsets_only_encode_uncached_latents(tmp_path):
    archive, _ = write_archive(tmp_path, count=2)
    config = write_config(tmp_path, [{"latent_tar": archive.name, "image_dir": "images"}, {"image_dir": "images"}], resolution=[64, 48])
    vae = VAE()
    dataset, teacher = prepare(tmp_path / "cache", config, batch_size=4, vae=vae)
    assert len(dataset) == 4
    assert [s[0] for s in vae.batches] == [2]
    assert [s[0] for s in teacher.batches] == [2, 2]


def test_cache_preparation_with_worker_process(tmp_path):
    archive, _ = write_archive(tmp_path, count=2)
    config = write_config(tmp_path, [{"latent_tar": archive.name, "image_dir": "images"}])
    dataset, teacher = prepare(tmp_path / "cache", config, batch_size=2, cache_num_workers=1)
    assert len(dataset) == 2
    assert [s[0] for s in teacher.batches] == [2]
