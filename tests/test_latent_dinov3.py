import json
from pathlib import Path
import tarfile
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file
import toml

from library.latent_dinov3 import (
    LatentDINOConfig, LatentDINOEncoder, distillation_loss, extract_teacher_features,
)
from library.latent_dinov3_data import (
    CachedDINODataset, ImageSource, OnlineDINODataset, ResolutionBatchSampler, build_image_plan, crop_pixels,
    digest, image_sources, select_resolution,
)
import train_latent_dinov3 as trainer


class FakeTeacher(nn.Module):
    config = SimpleNamespace(num_register_tokens=2, model_type="dinov3_vit", patch_size=16, hidden_size=8)

    def forward(self, pixel_values):
        p = F.avg_pool2d(pixel_values, 16).flatten(2).transpose(1, 2)
        p = torch.cat((p, p, p[..., :2]), dim=-1)
        cls = p.mean(1)
        seq = torch.cat((cls[:, None], torch.zeros(p.shape[0], 2, 8, device=p.device), p), dim=1)
        return SimpleNamespace(last_hidden_state=seq)

    def forward_features(self, pixels):
        seq = self(pixels).last_hidden_state
        return {"x_norm_patchtokens": seq[:, 3:], "x_norm_clstoken": seq[:, 0]}


class FakeVAE:
    config = SimpleNamespace(_commit_hash="fake")

    def encode(self, pixels):
        latent = F.avg_pool2d(pixels, 8).repeat(1, 11, 1, 1)[:, :32]
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent))


class OnlineTeacher(FakeTeacher):
    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(()))
        self.batches = []

    def forward(self, pixel_values):
        self.batches.append(pixel_values.shape[0])
        return SimpleNamespace(last_hidden_state=super().forward(pixel_values).last_hidden_state * self.gain)


class OnlineVAE(nn.Module):
    config = SimpleNamespace(_commit_hash="fake")

    def __init__(self):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(()))
        self.batches = []

    def encode(self, pixels):
        self.batches.append(pixels.shape[0])
        mean = F.avg_pool2d(pixels, 8).repeat(1, 11, 1, 1)[:, :32] * self.gain
        return SimpleNamespace(latent_dist=SimpleNamespace(mean=mean, std=torch.full_like(mean, 0.1), mode=lambda: mean))


class LatentDINOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def config(self, **kwargs):
        return LatentDINOConfig(**{"teacher_dim": 8, "width": 16, "heads": 2,
                                   "context_depth": 1, "readout_depth": 1, "context_grid": 2, **kwargs})

    def online_args(self, extra=None):
        return trainer.build_parser().parse_args([
            "train", "--online_encoding", "--dataset_config", "unused", "--teacher_model", "fake", "--vae", "fake",
            "--output_dir", "unused", "--device", "cpu", "--mixed_precision", "no",
        ] + (extra or []))

    def test_init_provenance_reports_fields_and_override_cannot_weaken_resume(self):
        prior = {"cache_provenance_id": "old", "cache_provenance": {
            "teacher": {"model": {"path": "/old/dino", "files": [["model.safetensors", 100, 1]]}}, "seed": 42}}
        manifest = {"provenance_id": "new", "provenance": {
            "teacher": {"model": {"path": "/new/dino", "files": [["model.safetensors", 100, 2]]}}, "seed": 43}}
        with self.assertRaisesRegex(ValueError, "teacher.model.path"):
            trainer.check_init_provenance(prior, manifest)
        with mock.patch("builtins.print") as log:
            trainer.check_init_provenance(prior, manifest, allow_mismatch=True)
        self.assertIn("teacher.model.files", log.call_args.args[0])
        with self.assertRaisesRegex(ValueError, "Exact resume"):
            trainer.check_init_provenance(prior, manifest, allow_mismatch=True, resume=True)
        args = self.online_args(["--allow_init_provenance_mismatch"])
        with self.assertRaisesRegex(ValueError, "requires --init_from"):
            trainer.train(args)

    def test_online_encoding_chunking_frozen_models_and_validation_noise(self):
        args = self.online_args(["--encoding_batch_size", "2", "--posterior", "sample"])
        teacher, vae = OnlineTeacher(), OnlineVAE()
        with mock.patch.object(trainer, "load_teacher", return_value=(teacher, 8, [0, 0, 0], [1, 1, 1], {"fake": True})), \
                mock.patch.object(trainer, "load_vae", return_value=vae):
            online = trainer.OnlineEncoding(args, torch.device("cpu"), torch.float32)
        batch = {"pixels": torch.rand(5, 3, 48, 64), "view_seed": torch.arange(5)}
        result = online(batch, training=False)
        self.assertEqual(teacher.batches, [2, 2, 1])
        self.assertEqual(vae.batches, [2, 2, 1])
        args.encoding_batch_size = 3
        again = online(batch, training=False)
        for key in result:
            torch.testing.assert_close(result[key], again[key])
            self.assertFalse(result[key].requires_grad)
        self.assertFalse(torch.equal(online(batch)["latents"], online(batch)["latents"]))
        student = LatentDINOEncoder(self.config())
        loss, _ = distillation_loss(student(result["latents"]), result)
        loss.backward()
        self.assertIsNone(teacher.gain.grad)
        self.assertIsNone(vae.gain.grad)
        self.assertFalse(teacher.gain.requires_grad)
        self.assertFalse(vae.gain.requires_grad)
        self.assertGreater(float(student.stem[0].weight.grad.abs().sum()), 0)

    def test_online_training_validation_and_exact_sampled_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.make_images(root)
            values = sorted({int(digest([r["source_id"], 42])[:16], 16) / 2**64 for r in build_image_plan(config)})
            fraction = (values[0] + values[-1]) / 2  # guarantee nonempty splits for arbitrary temporary paths
            common = ["--dataset_config", str(config), "--width", "16", "--heads", "2", "--context_depth", "1",
                      "--readout_depth", "1", "--context_grid", "2", "--max_train_steps", "4", "--save_every", "2",
                      "--gradient_accumulation_steps", "5", "--warmup_steps", "0", "--validation_fraction", str(fraction),
                      "--validate_every", "2", "--posterior", "sample", "--encoding_batch_size", "1"]
            teacher, vae = OnlineTeacher(), OnlineVAE()
            with mock.patch.object(trainer, "load_teacher", return_value=(teacher, 8, [0, 0, 0], [1, 1, 1], {"fake": True})), \
                    mock.patch.object(trainer, "load_vae", return_value=vae):
                trainer.train(self.online_args(common + ["--output_dir", str(root / "full")]))
                trainer.train(self.online_args(common + ["--output_dir", str(root / "resume"), "--resume",
                              str(root / "full" / "latent_dinov3-0000002.state.pt")]))
            a = load_file(str(root / "full" / "latent_dinov3-0000004.safetensors"))
            b = load_file(str(root / "resume" / "latent_dinov3-0000004.safetensors"))
            for key in a:
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            del a, b
            self.assertIsNone(teacher.gain.grad)
            self.assertIsNone(vae.gain.grad)
            manifest = json.loads((root / "full" / "online_dataset_manifest.json").read_text())
            from library.latent_dinov3_data import OnlineDINODataset
            train = OnlineDINODataset(manifest["records"], manifest, "train", fraction)
            val = OnlineDINODataset(manifest["records"], manifest, "validation", fraction)
            self.assertFalse({r["source_id"] for r in train.records} & {r["source_id"] for r in val.records})

    def test_online_requires_explicit_inputs(self):
        args = self.online_args()
        args.vae = None
        with self.assertRaisesRegex(ValueError, "requires"):
            trainer.train(args)

    def random_crop_plan(self, root, color_aug=False):
        config = self.make_images(root)
        data = toml.load(config)
        data["general"]["random_crop"] = True
        data["general"]["color_aug"] = color_aug
        config.write_text(toml.dumps(data), encoding="utf-8")
        plan = build_image_plan(config, online_encoding=True)
        return config, plan

    def test_random_crop_allowed_online_but_rejected_for_offline_and_cached_views(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, plan = self.random_crop_plan(Path(tmp))
            self.assertTrue(all(r["random_crop"] for r in plan))
            with self.assertRaisesRegex(ValueError, "offline distillation"):
                build_image_plan(config)
            data = toml.load(config)
            data["datasets"][0]["subsets"][0]["latent_tar"] = "unused.tar"
            config.write_text(toml.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "cached latent views"):
                build_image_plan(config, online_encoding=True)

    def test_online_crop_draws_change_but_replay_and_validation_are_stable(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, plan = self.random_crop_plan(Path(tmp))
            manifest = {"records": plan}
            dataset = OnlineDINODataset(plan, manifest, "train", 0)
            a, b = dataset[(0, 0, 0)], dataset[(0, 0, 1)]
            self.assertFalse(torch.equal(a["pixels"], b["pixels"]))
            again = dataset[(0, 0, 0)]
            torch.testing.assert_close(a["pixels"], again["pixels"], rtol=0, atol=0)
            self.assertEqual(a["view_seed"], again["view_seed"])
            self.assertNotEqual(a["view_seed"], b["view_seed"])
            # Select one image into a validation split deterministically.
            values = [int(digest([r["source_id"], 42])[:16], 16) / 2**64 for r in plan]
            fraction = (max(values) + 1) / 2
            validation = OnlineDINODataset(plan, manifest, "validation", fraction)
            self.assertFalse(validation.training_random_crops)
            first, second = validation[0], validation[0]
            torch.testing.assert_close(first["pixels"], second["pixels"], rtol=0, atol=0)
            torch.testing.assert_close(first["pixels"], crop_pixels(validation.records[0]), rtol=0, atol=0)
            sampler = ResolutionBatchSampler(dataset)
            for index in sampler.batches()[0]:
                self.assertIsInstance(index, tuple)
            before = sampler.batches()
            sampler.epoch += 1
            self.assertNotEqual(before, sampler.batches())

    def test_online_crop_is_shared_by_teacher_and_vae(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, plan = self.random_crop_plan(Path(tmp), color_aug=True)
            dataset = OnlineDINODataset(plan, {"records": plan}, "train", 0)
            sample = dataset[(0, 0, 0)]
            args = self.online_args()
            teacher, vae = OnlineTeacher(), OnlineVAE()
            with mock.patch.object(trainer, "load_teacher", return_value=(teacher, 8, [0, 0, 0], [1, 1, 1], {"fake": True})), \
                    mock.patch.object(trainer, "load_vae", return_value=vae):
                online = trainer.OnlineEncoding(args, torch.device("cpu"), torch.float32)
            captured = []
            handle = teacher.register_forward_pre_hook(
                lambda _, values, kwargs: captured.append(kwargs["pixel_values"].clone()), with_kwargs=True)
            original_encode = vae.encode

            def encode(pixels):
                captured.append((pixels.clone() + 1) / 2)
                return original_encode(pixels)

            with mock.patch.object(vae, "encode", side_effect=encode):
                online({"pixels": sample["pixels"][None], "view_seed": torch.tensor([sample["view_seed"]])})
            handle.remove()
            torch.testing.assert_close(captured[0], sample["pixels"][None])
            torch.testing.assert_close(captured[1], captured[0])

    def test_online_random_augmentations_training_resumes_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config, plan = self.random_crop_plan(root, color_aug=True)
            values = sorted({int(digest([r["source_id"], 42])[:16], 16) / 2**64 for r in plan})
            fraction = (values[0] + values[-1]) / 2
            common = ["--dataset_config", str(config), "--width", "16", "--heads", "2", "--context_depth", "1",
                      "--readout_depth", "1", "--context_grid", "2", "--max_train_steps", "4", "--save_every", "2",
                      "--gradient_accumulation_steps", "5", "--warmup_steps", "0", "--validation_fraction", str(fraction),
                      "--validate_every", "2", "--posterior", "sample", "--encoding_batch_size", "1"]
            with mock.patch.object(trainer, "load_teacher", return_value=(OnlineTeacher(), 8, [0, 0, 0], [1, 1, 1], {"fake": True})), \
                    mock.patch.object(trainer, "load_vae", return_value=OnlineVAE()):
                trainer.train(self.online_args(common + ["--output_dir", str(root / "full")]))
                trainer.train(self.online_args(common + ["--output_dir", str(root / "resume"), "--resume",
                              str(root / "full" / "latent_dinov3-0000002.state.pt")]))
            a = load_file(str(root / "full" / "latent_dinov3-0000004.safetensors"))
            b = load_file(str(root / "resume" / "latent_dinov3-0000004.safetensors"))
            for key in a:
                torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
            del a, b

    def test_online_color_only_and_flip_views(self):
        with tempfile.TemporaryDirectory() as tmp:
            config, _ = self.random_crop_plan(Path(tmp), color_aug=True)
            data = toml.load(config)
            data["general"]["random_crop"] = False
            config.write_text(toml.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "color_aug is unsupported"):
                build_image_plan(config)
            plan = build_image_plan(config, online_encoding=True)
            dataset = OnlineDINODataset(plan, {"records": plan}, "train", 0)
            a, b = dataset[(0, 0, 0)], dataset[(0, 0, 1)]
            self.assertFalse(torch.equal(a["pixels"], b["pixels"]))
            self.assertTrue(torch.isfinite(a["pixels"]).all())
            self.assertGreaterEqual(float(a["pixels"].min()), 0)
            self.assertLessEqual(float(a["pixels"].max()), 1)
            self.assertIsInstance(ResolutionBatchSampler(dataset).batches()[0][0], tuple)
            # Held-out/all views have no color jitter. Existing flip_aug still
            # yields an original and an exactly mirrored view of every source.
            validation = OnlineDINODataset(plan, {"records": plan}, "all", 0)
            torch.testing.assert_close(validation[0]["pixels"].flip(-1), validation[1]["pixels"], rtol=0, atol=0)
            torch.testing.assert_close(validation[0]["pixels"], crop_pixels(plan[0]), rtol=0, atol=0)
            data["general"]["color_aug_hue"] = 0.6
            config.write_text(toml.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hue"):
                build_image_plan(config, online_encoding=True)

    def test_online_random_augmentations_independent_of_worker_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, plan = self.random_crop_plan(Path(tmp), color_aug=True)
            dataset = OnlineDINODataset(plan, {"records": plan}, "train", 0)
            args = self.online_args()
            outputs = []
            for workers in (0, 1):
                args.num_workers = workers
                sampler = ResolutionBatchSampler(dataset)
                sampler.epoch = 3
                loader = trainer.make_loader(dataset, sampler, args)
                outputs.append(list(loader))
                del loader
            self.assertEqual(len(outputs[0]), len(outputs[1]))
            for a, b in zip(*outputs):
                torch.testing.assert_close(a["pixels"], b["pixels"], rtol=0, atol=0)
                torch.testing.assert_close(a["view_seed"], b["view_seed"], rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA bf16 required")
    def test_online_cuda_bf16_student_update(self):
        args = self.online_args(["--device", "cuda", "--mixed_precision", "bf16", "--encoding_batch_size", "1"])
        teacher, vae = OnlineTeacher().cuda(), OnlineVAE().cuda()
        with mock.patch.object(trainer, "load_teacher", return_value=(teacher, 8, [0, 0, 0], [1, 1, 1], {"fake": True})), \
                mock.patch.object(trainer, "load_vae", return_value=vae):
            online = trainer.OnlineEncoding(args, torch.device("cuda"), torch.bfloat16)
        batch = online({"pixels": torch.rand(2, 3, 48, 64), "view_seed": torch.arange(2)})
        student = LatentDINOEncoder(self.config()).cuda()
        optimizer = torch.optim.AdamW(student.parameters(), lr=1e-3)
        before = student.stem[0].weight.detach().clone()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = distillation_loss(student(batch["latents"]), batch)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in student.parameters() if p.grad is not None))
        optimizer.step()
        self.assertFalse(torch.equal(before, student.stem[0].weight))
        self.assertIsNone(teacher.gain.grad)
        self.assertIsNone(vae.gain.grad)

    def test_lr_schedulers_with_and_without_warmup(self):
        for name in ("cosine", "linear", "constant"):
            args = trainer.build_parser().parse_args([
                "train", "--cache_manifest", "unused", "--output_dir", "unused",
                "--lr_scheduler", name, "--learning_rate", "1", "--warmup_steps", "2",
                "--max_train_steps", "10", "--min_lr_ratio", "0.2",
            ])
            self.assertAlmostEqual(trainer.learning_rate(0, args), 0.5)
            self.assertAlmostEqual(trainer.learning_rate(1, args), 1.0)
            self.assertAlmostEqual(trainer.learning_rate(2, args), 1.0)
            self.assertAlmostEqual(trainer.learning_rate(6, args), 1.0 if name == "constant" else 0.6)
            self.assertAlmostEqual(trainer.learning_rate(10, args), 1.0 if name == "constant" else 0.2)
            self.assertAlmostEqual(trainer.learning_rate(20, args), 1.0 if name == "constant" else 0.2)
            if name == "linear":
                self.assertAlmostEqual(trainer.learning_rate(4, args), 0.8)
            elif name == "cosine":
                self.assertAlmostEqual(trainer.learning_rate(4, args), 0.2 + 0.8 * (1 + 2**-0.5) / 2)
            args.warmup_steps = 0
            self.assertAlmostEqual(trainer.learning_rate(0, args), 1.0)
            self.assertAlmostEqual(trainer.learning_rate(5, args), 1.0 if name == "constant" else 0.6)

    def make_images(self, root):
        images = root / "images"
        images.mkdir()
        rng = np.random.default_rng(7)
        for i in range(3):
            Image.fromarray(rng.integers(0, 256, (64, 80, 3), dtype=np.uint8)).save(images / f"{i}.png")
        config = root / "dataset.toml"
        config.write_text(toml.dumps({"general": {"flip_aug": True}, "datasets": [
            {"resolution": [64, 48], "batch_size": 2, "subsets": [{"image_dir": "images", "num_repeats": 2}]},
            {"resolution": [48, 64], "batch_size": 1, "subsets": [{"image_dir": "images"}]},
        ]}), encoding="utf-8")
        return config

    def prepare_cache(self, root):
        config = self.make_images(root)
        args = trainer.build_parser().parse_args([
            "prepare", "--dataset_config", str(config), "--cache_dir", str(root / "cache"),
            "--teacher_model", "fake", "--vae", "fake", "--device", "cpu", "--mixed_precision", "no",
        ])
        spec = {"dim": 8, "fake": True}
        with mock.patch.object(trainer, "load_teacher", return_value=(FakeTeacher(), 8, [0, 0, 0], [1, 1, 1], spec)), \
                mock.patch.object(trainer, "load_vae", return_value=FakeVAE()):
            trainer.prepare(args)
            args.skip_existing = True
            with mock.patch("library.latent_dinov3_data.crop_pixels", side_effect=AssertionError("cache should be reused")):
                trainer.prepare(args)
        return root / "cache" / "manifest.json"

    def test_rectangular_dense_grid_and_input_gradient(self):
        model = LatentDINOEncoder(self.config())
        z = torch.randn(2, 32, 6, 10, requires_grad=True)
        result = model(z)
        self.assertEqual(result["grid_size"], (3, 5))
        self.assertEqual(result["patch_tokens"].shape, (2, 15, 8))
        self.assertEqual(result["cls_token"].shape, (2, 8))
        self.assertEqual(result["features"].shape, (2, 15, 16))
        result["patch_tokens"].square().mean().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(float(z.grad.abs().sum()), 0)

    def test_checkpointing_has_matching_gradients(self):
        torch.manual_seed(7)
        model = LatentDINOEncoder(self.config())
        z = torch.randn(1, 32, 6, 8)
        model(z)["patch_tokens"].square().mean().backward()
        expected = {n: p.grad.clone() if p.grad is not None else None for n, p in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        model.gradient_checkpointing = True
        model(z)["patch_tokens"].square().mean().backward()
        for n, p in model.named_parameters():
            if expected[n] is not None:
                torch.testing.assert_close(p.grad, expected[n])

    def test_teacher_backends_remove_registers_and_preserve_grid(self):
        pixels = torch.randn(2, 3, 48, 80)
        hf = extract_teacher_features(FakeTeacher(), pixels)
        hub = extract_teacher_features(FakeTeacher(), pixels, "torch_hub")
        self.assertEqual(hf["patch_tokens"].shape, (2, 15, 8))
        for key in hf:
            torch.testing.assert_close(hf[key], hub[key])
        with self.assertRaisesRegex(ValueError, "divisible"):
            extract_teacher_features(FakeTeacher(), pixels[..., :-1])

    def test_validation_reports_each_resolution(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = self.prepare_cache(Path(tmp))
            dataset = CachedDINODataset(manifest, "all")
            args = trainer.build_parser().parse_args([
                "train", "--cache_manifest", str(manifest), "--output_dir", "unused",
                "--device", "cpu", "--mixed_precision", "no",
            ])
            loader = trainer.make_loader(dataset, ResolutionBatchSampler(dataset, shuffle=False, repeats=False), args)
            model = LatentDINOEncoder(self.config())
            report = trainer.evaluate(model, loader, torch.device("cpu"), torch.float32, args)
            self.assertEqual(set(report["by_resolution"]), {"64x48", "48x64"})
            self.assertEqual(sum(v["samples"] for v in report["by_resolution"].values()), 12)
            self.assertTrue(model.training)
            self.assertTrue(np.isfinite(report["loss"]))

    def test_local_hf_teacher_loading_without_downloads(self):
        import gc
        try:
            from transformers import DINOv3ViTConfig, DINOv3ViTModel, DINOv3ViTImageProcessorFast
        except ImportError:
            self.skipTest("Transformers with DINOv3 is optional for cached training")
        with tempfile.TemporaryDirectory() as tmp:
            model = DINOv3ViTModel(DINOv3ViTConfig(
                hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                num_attention_heads=2, num_register_tokens=2, patch_size=16))
            model.save_pretrained(tmp)
            DINOv3ViTImageProcessorFast().save_pretrained(tmp)
            args = trainer.build_parser().parse_args([
                "prepare", "--dataset_config", "unused", "--cache_dir", "unused", "--vae", "unused",
                "--teacher_model", tmp, "--device", "cpu", "--mixed_precision", "no", "--local_files_only",
            ])
            teacher, dim, mean, std, spec = trainer.load_teacher(args, torch.device("cpu"), torch.float32)
            with torch.no_grad():
                result = extract_teacher_features(teacher, torch.randn(1, 3, 48, 80))
            self.assertEqual(dim, 32)
            self.assertEqual(result["patch_tokens"].shape, (1, 15, 32))
            self.assertEqual(len(mean), 3)
            self.assertEqual(spec["dim"], 32)
            self.assertFalse(any(p.requires_grad for p in teacher.parameters()))
            # The user's Colab file path should resolve to the same local HF
            # directory and provenance, not be treated as a remote model ID.
            args.teacher_model = str(Path(tmp) / "model.safetensors")
            from_file, file_dim, _, _, file_spec = trainer.load_teacher(args, torch.device("cpu"), torch.float32)
            self.assertEqual(file_dim, dim)
            self.assertEqual(file_spec, spec)
            del from_file
            del teacher, model, result
            gc.collect()  # Release HF's mmap-backed tensors before Windows temp cleanup.

    def test_losses_reject_grid_mismatch_and_match_identical_features(self):
        target = {"patch_tokens": torch.randn(2, 15, 8), "cls_token": torch.randn(2, 8)}
        total, _ = distillation_loss(target, target)
        self.assertLess(abs(float(total)), 1e-6)
        with self.assertRaisesRegex(ValueError, "grids"):
            distillation_loss({**target, "patch_tokens": target["patch_tokens"][:, :-1]}, target)
        prediction = {k: torch.randn_like(v, requires_grad=True) for k, v in target.items()}
        total, _ = distillation_loss(prediction, target)
        total.backward()
        self.assertTrue(all(torch.isfinite(v.grad).all() for v in prediction.values()))

    def test_save_load_and_normalization_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = LatentDINOEncoder(self.config(latent_scale=0.8)).eval()
            z = torch.randn(1, 32, 6, 8)
            path = Path(tmp) / "model.safetensors"
            model.save_pretrained(path, {"teacher": "test"})
            restored = LatentDINOEncoder.from_pretrained(path).eval()
            self.assertEqual(model.config, restored.config)
            torch.testing.assert_close(model(z)["patch_tokens"], restored(z)["patch_tokens"])
        with self.assertRaises(ValueError):
            LatentDINOConfig(latent_scale=float("nan"))
        with self.assertRaises(ValueError):
            LatentDINOEncoder(self.config())(torch.randn(1, 128, 4, 4))

    def test_multires_subsets_flips_and_relative_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.make_images(root)
            plan = build_image_plan(config)
            self.assertEqual(len(plan), 12)
            self.assertEqual({(r["width"], r["height"]) for r in plan}, {(64, 48), (48, 64)})
            a, b = plan[:2]
            torch.testing.assert_close(crop_pixels(a).flip(-1), crop_pixels(b))
            self.assertEqual(a["source_id"], b["source_id"])
            self.assertNotEqual(digest(a), digest(b))
            config.write_text(toml.dumps({"general": {"random_crop": True}, "datasets": [
                {"subsets": [{"image_dir": "images"}]}]}))
            with self.assertRaisesRegex(ValueError, "random_crop"):
                build_image_plan(config)

    def test_planning_fixed_resolution_does_not_open_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = self.make_images(Path(tmp))
            messages = []
            with mock.patch.object(ImageSource, "open", side_effect=AssertionError("planning decoded pixels")), \
                    mock.patch.object(ImageSource, "size", side_effect=AssertionError("fixed size needs no header")):
                plan = build_image_plan(config, progress=messages.append)
            self.assertEqual(len(plan), 12)
            self.assertTrue(any("Scanning image filenames" in m for m in messages))
            self.assertTrue(any("no image reads" in m for m in messages))
            self.assertTrue(any("Image plan ready" in m for m in messages))

    def test_oriented_header_size_never_decodes_jpeg_png_webp(self):
        import zlib
        from PIL import PngImagePlugin, WebPImagePlugin
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exif = Image.Exif()
            exif[274] = 6  # displayed width/height swap
            for suffix in ("jpg", "png", "webp"):
                Image.new("RGB", (80, 64)).save(root / f"rotated.{suffix}", exif=exif)
            Image.new("RGB", (80, 64)).save(root / "plain.png")
            # EXIF can legally occur after IDAT; find it without decoding IDAT.
            payload = (root / "plain.png").read_bytes()
            chunk = b"eXIf" + exif.tobytes()[6:]
            chunk = (len(chunk) - 4).to_bytes(4, "big") + chunk + (zlib.crc32(chunk) & 0xFFFFFFFF).to_bytes(4, "big")
            end = payload.rfind(b"\x00\x00\x00\x00IEND")
            (root / "late-exif.png").write_bytes(payload[:end] + chunk + payload[end:])
            with mock.patch.object(Image.Image, "load", side_effect=AssertionError("pixel decoding during planning")), \
                    mock.patch.object(PngImagePlugin.PngImageFile, "load", side_effect=AssertionError("PNG decoding")), \
                    mock.patch.object(WebPImagePlugin.WebPImageFile, "load", side_effect=AssertionError("WebP decoding")):
                for suffix in ("jpg", "png", "webp"):
                    self.assertEqual(ImageSource(str(root / f"rotated.{suffix}")).size(), (64, 80))
                self.assertEqual(ImageSource(str(root / "plain.png")).size(), (80, 64))
                self.assertEqual(ImageSource(str(root / "late-exif.png")).size(), (64, 80))

    def test_bucket_planning_reuses_headers_across_resolution_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = self.make_images(root)
            data = toml.load(config)
            for dataset in data["datasets"]:
                dataset.update(enable_bucket=True, min_bucket_reso=16, max_bucket_reso=96, bucket_reso_steps=16)
            config.write_text(toml.dumps(data), encoding="utf-8")
            with mock.patch.object(ImageSource, "open", side_effect=AssertionError("planning decoded pixels")), \
                    mock.patch.object(ImageSource, "size", autospec=True, return_value=(80, 64)) as header:
                plan = build_image_plan(config)
            self.assertEqual(len(plan), 12)
            self.assertEqual(header.call_count, 3)  # not six: same sources at two resolutions

    def test_teacher_file_without_config_fails_before_dataset_scan(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "model.safetensors"
            weights.write_bytes(b"not loaded")
            args = trainer.build_parser().parse_args([
                "prepare", "--dataset_config", "unused", "--teacher_model", str(weights),
                "--cache_dir", str(Path(tmp) / "cache"), "--device", "cpu", "--mixed_precision", "no",
            ])
            with mock.patch.object(trainer, "build_image_plan", side_effect=AssertionError("must fail before scanning")):
                with self.assertRaisesRegex(ValueError, "matching config.json"):
                    trainer.prepare(args)

    def test_tar_reads_pixels_without_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.make_images(root)
            path = root / "images.tar"
            with tarfile.open(path, "w") as archive:
                archive.add(root / "images" / "0.png", arcname="../not-extracted.png")
            sources = image_sources(path)
            self.assertEqual(len(sources), 1)
            with sources[0].open() as image:
                self.assertEqual(image.size, (80, 64))
            self.assertFalse((root.parent / "not-extracted.png").exists())

    def test_buckets_respect_budget_and_no_upscale(self):
        settings = {"resolution": 704, "enable_bucket": True}
        w, h = select_resolution((1200, 800), settings)
        self.assertEqual(w % 64, 0)
        self.assertLessEqual(w * h, 704**2)
        w, h = select_resolution((299, 173), {**settings, "bucket_no_upscale": True})
        self.assertLessEqual(w, 299)
        self.assertLessEqual(h, 173)
        self.assertEqual(w % 16, 0)

    def test_prepare_cache_and_disjoint_source_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = self.prepare_cache(Path(tmp))
            train = CachedDINODataset(manifest, "train", 0.5)
            val = CachedDINODataset(manifest, "validation", 0.5)
            self.assertFalse({r["source_id"] for r in train.records} & {r["source_id"] for r in val.records})
            all_data = CachedDINODataset(manifest, "all")
            for batch in ResolutionBatchSampler(all_data).batches():
                self.assertEqual(len({(all_data.records[i]["width"], all_data.records[i]["height"]) for i in batch}), 1)
            sample = all_data[0]
            self.assertEqual(sample["latents"].shape, (32, 6, 8))
            self.assertEqual(sample["patch_tokens"].shape, (12, 8))
            del sample  # safetensors maps storage; release before Windows temp cleanup.
            broken = json.loads(manifest.read_text())
            broken["records"][0]["view_id"] = "wrong"
            manifest.write_text(json.dumps(broken))
            with self.assertRaisesRegex(ValueError, "mismatched"):
                CachedDINODataset(manifest, "all")[0]

    def test_training_and_exact_resume_across_epoch_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = self.prepare_cache(root)
            common = ["train", "--cache_manifest", str(manifest), "--device", "cpu", "--mixed_precision", "no",
                      "--width", "16", "--heads", "2", "--context_depth", "1", "--readout_depth", "1",
                      "--context_grid", "2", "--max_train_steps", "4", "--save_every", "2",
                      "--gradient_accumulation_steps", "5", "--validation_fraction", "0", "--warmup_steps", "0"]
            trainer.train(trainer.build_parser().parse_args(common + ["--output_dir", str(root / "full")]))
            checkpoint_path = root / "full" / "latent_dinov3-0000002.state.pt"
            state = torch.load(checkpoint_path, weights_only=True)
            self.assertEqual(state["schedule"].pop("lr_scheduler"), "cosine")
            torch.save(state, checkpoint_path)  # legacy checkpoints have no scheduler selector
            trainer.train(trainer.build_parser().parse_args(common + ["--output_dir", str(root / "resumed"),
                          "--resume", str(root / "full" / "latent_dinov3-0000002.state.pt")]))
            full = load_file(str(root / "full" / "latent_dinov3-0000004.safetensors"))
            resumed = load_file(str(root / "resumed" / "latent_dinov3-0000004.safetensors"))
            for key in full:
                torch.testing.assert_close(full[key], resumed[key], rtol=0, atol=0)
            del full, resumed
            bad = trainer.build_parser().parse_args(common + ["--output_dir", str(root / "bad"),
                          "--learning_rate", "0.001", "--resume", str(root / "full" / "latent_dinov3-0000002.state.pt")])
            with self.assertRaisesRegex(ValueError, "Resume requires"):
                trainer.train(bad)
            bad.learning_rate = 2e-4
            bad.lr_scheduler = "linear"
            with self.assertRaisesRegex(ValueError, "Resume requires"):
                trainer.train(bad)

    def test_small_fixed_batch_can_be_learned(self):
        torch.manual_seed(17)
        model = LatentDINOEncoder(self.config())
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        z = torch.randn(2, 32, 6, 8)
        target = {"patch_tokens": torch.randn(2, 12, 8), "cls_token": torch.randn(2, 8)}
        initial = float(distillation_loss(model(z), target)[0])
        for _ in range(12):
            optimizer.zero_grad()
            loss, _ = distillation_loss(model(z), target)
            loss.backward()
            optimizer.step()
        final = float(distillation_loss(model(z), target)[0])
        self.assertLess(final, initial * 0.8)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA bf16 required")
    def test_cuda_bf16_optimizer_step(self):
        model = LatentDINOEncoder(self.config()).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        z = torch.randn(2, 32, 6, 8, device="cuda")
        teacher = {"patch_tokens": torch.randn(2, 12, 8, device="cuda"), "cls_token": torch.randn(2, 8, device="cuda")}
        initial = model.stem[0].weight.detach().clone()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = distillation_loss(model(z), teacher)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        optimizer.step()
        self.assertFalse(torch.equal(model.stem[0].weight, initial))


if __name__ == "__main__":
    unittest.main()
