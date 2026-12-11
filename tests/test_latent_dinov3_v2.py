from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import torch
from torch.nn import functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from library.latent_dinov3 import (
    FORMAT, FORMAT_V2, V2_FIELDS, LatentDINOConfig, LatentDINOEncoder,
    canonical_encoder_inputs, distillation_loss, validate_encoding_geometry,
)
from library.latent_dinov3_data import CACHE_FORMAT, digest, save_pair, write_json
from tools.diagnose_latent_dinov3 import alignment_metrics, diagnostic_pixels
from tools import diagnose_latent_dinov3 as diagnostic
import train_latent_dinov3 as trainer


class LatentDINOV2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old_threads)

    def config(self):
        return LatentDINOConfig(teacher_dim=8, width=16, heads=2, context_depth=1, readout_depth=1,
                                context_grid=2, encoder_version="v2", v2_context_grids=(1, 2, 4),
                                v2_summary_tokens=3)

    def unsupported_v1_checkpoint(self, path):
        model = LatentDINOEncoder(self.config()).eval()
        config = asdict(model.config)
        for key in (*V2_FIELDS, "encoder_version"):
            config.pop(key)
        # Negative fixture only: the released encoder has no V1 constructor.
        tensors = {key: value for key, value in model.state_dict().items() if not key.startswith("v2_")}
        save_file(tensors, str(path), metadata={"format": "flux2_latent_dinov3_v1", "config": json.dumps(config)})

    def test_only_v2_can_be_constructed_or_loaded(self):
        self.assertEqual(LatentDINOConfig().encoder_version, "v2")
        with self.assertRaisesRegex(ValueError, "Only the V2"):
            LatentDINOConfig(encoder_version="v1")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unsupported.safetensors"
            self.unsupported_v1_checkpoint(path)
            with self.assertRaisesRegex(ValueError, "Only V2"):
                LatentDINOEncoder.from_pretrained(path)
            with self.assertRaisesRegex(ValueError, "Only V2"):
                LatentDINOEncoder.from_pretrained(path, encoder_version="v2")

    def test_v2_roundtrip_is_strict_and_rejects_downgrade(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v2.safetensors"
            model = LatentDINOEncoder(self.config()).eval()
            with torch.no_grad():
                model.v2_detail_gates.fill_(0.2)
                model.v2_cls_gate.fill_(0.3)
            model.save_pretrained(path)
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                self.assertEqual(handle.metadata()["format"], FORMAT_V2)
            restored = LatentDINOEncoder.from_pretrained(path).eval()
            self.assertEqual(model.config, restored.config)
            z = torch.randn(1, 32, 6, 10)
            with torch.no_grad():
                torch.testing.assert_close(model(z)["patch_tokens"], restored(z)["patch_tokens"], rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "Only the V2"):
                LatentDINOEncoder.from_pretrained(path, encoder_version="v1")
            with self.assertRaisesRegex(ValueError, "architecture mismatch"):
                LatentDINOEncoder.from_pretrained(path, v2_summary_tokens=5)

    def test_incomplete_v2_checkpoint_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "v2.safetensors"
            model = LatentDINOEncoder(self.config())
            model.save_pretrained(path)
            with safe_open(str(path), framework="pt", device="cpu") as handle:
                meta = handle.metadata()
            tensors = model.state_dict()
            for key in ("stem.0.weight", "v2_queries"):
                incomplete = {name: value for name, value in tensors.items() if name != key}
                save_file(incomplete, str(path), metadata=meta)
                with self.assertRaisesRegex(RuntimeError, key):
                    LatentDINOEncoder.from_pretrained(path)

    def test_trainer_rejects_v1_selection(self):
        parser = trainer.build_parser()
        with self.assertRaises(SystemExit):
            parser.parse_args(["train", "--output_dir", "unused", "--encoder_version", "v1"])
        args = parser.parse_args(["train", "--output_dir", "unused"])
        self.assertEqual(args.encoder_version, "v2")

    def test_multiscale_memory_and_pool_read_every_dense_token(self):
        model = LatentDINOEncoder(self.config())
        source = torch.randn(1, 16, 6, 10)
        local = torch.randn(1, 60, 16)
        calls = []
        hook = model.v2_pool.attn.register_forward_pre_hook(lambda _, inputs: calls.append(inputs[1].shape[1]))
        memory = model._detail_memory(source, local)
        hook.remove()
        # Scale grids preserve aspect: 1x1 + 1x2 + 2x4, plus 3 learned summaries.
        self.assertEqual(memory.shape, (1, 14, 16))
        self.assertEqual(calls, [60])
        tiny = model._detail_memory(torch.randn(1, 16, 1, 1), torch.randn(1, 1, 16))
        self.assertEqual(tiny.shape[1], 4)  # one unique spatial token + summaries

    def test_gates_open_then_all_new_paths_receive_gradients(self):
        torch.manual_seed(8)
        model = LatentDINOEncoder(self.config())
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
        z = torch.randn(2, 32, 12, 20)
        target = {"patch_tokens": torch.randn(2, 60, 8), "cls_token": torch.randn(2, 8)}
        for step in range(2):
            optimizer.zero_grad(set_to_none=True)
            loss, _ = distillation_loss(model(z), target)
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
            if step == 0:
                self.assertGreater(float(model.v2_detail_gates.grad.abs().sum()), 0)
                self.assertGreater(float(model.v2_cls_gate.grad.abs()), 0)
            else:
                for name in ("v2_queries", "v2_scale_embeddings", "v2_pool.attn.in_proj_weight",
                             "v2_readouts.0.attn.in_proj_weight", "v2_cls_readout.attn.in_proj_weight"):
                    self.assertGreater(float(model.get_parameter(name).grad.abs().sum()), 0, name)
            optimizer.step()

    def test_v2_checkpointed_gradients_match(self):
        model = LatentDINOEncoder(self.config())
        with torch.no_grad():
            model.v2_detail_gates.fill_(0.2)
            model.v2_cls_gate.fill_(0.3)
        z = torch.randn(1, 32, 6, 10)
        model(z)["patch_tokens"].square().mean().backward()
        grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
        model.zero_grad(set_to_none=True)
        model.gradient_checkpointing = True
        model(z)["patch_tokens"].square().mean().backward()
        for name, value in grads.items():
            torch.testing.assert_close(model.get_parameter(name).grad, value)

    def test_canonical_rgb_affines_and_geometry_checks(self):
        pixels = diagnostic_pixels(80, 64)[None]
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        teacher, vae = canonical_encoder_inputs(pixels, mean, std, torch.float32)
        torch.testing.assert_close(teacher * std + mean, pixels)
        torch.testing.assert_close((vae + 1) / 2, pixels)
        features = {"patch_tokens": torch.randn(1, 20, 8), "cls_token": torch.randn(1, 8)}
        validate_encoding_geometry(pixels, torch.randn(1, 32, 8, 10), features)
        with self.assertRaisesRegex(ValueError, "padding/rounding"):
            validate_encoding_geometry(pixels, torch.randn(1, 32, 8, 12), features)
        with self.assertRaisesRegex(ValueError, "multiples of 16"):
            canonical_encoder_inputs(pixels[..., :-1], mean, std, torch.float32)

    def test_diagnostic_similarity_detects_permuted_patch_positions(self):
        teacher = torch.eye(16)
        metrics = alignment_metrics(teacher, teacher, (4, 4))
        self.assertEqual(metrics["corresponding_patch_cosine"], 1)
        self.assertEqual(metrics["horizontal_flip_target_cosine"], 0)
        flipped = teacher.reshape(4, 4, 16).flip(1).reshape(16, 16)
        metrics = alignment_metrics(flipped, teacher, (4, 4))
        self.assertEqual(metrics["corresponding_patch_cosine"], 0)
        self.assertEqual(metrics["horizontal_flip_target_cosine"], 1)

    def test_diagnostic_writes_visualization_and_metrics_with_toy_encoders(self):
        class Teacher(torch.nn.Module):
            config = SimpleNamespace(num_register_tokens=0)

            def forward(self, pixel_values):
                patches = F.avg_pool2d(pixel_values, 16).flatten(2).transpose(1, 2)
                return SimpleNamespace(last_hidden_state=torch.cat((patches.mean(1, keepdim=True), patches), dim=1))

        class VAE:
            def encode(self, pixels):
                mean = F.avg_pool2d(pixels, 8).repeat(1, 11, 1, 1)[:, :32]
                return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: mean))

            def decode(self, raw):
                return SimpleNamespace(sample=F.interpolate(raw[:, :3], scale_factor=8, mode="nearest"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = asdict(self.config())
            config["teacher_dim"] = 3
            LatentDINOEncoder(LatentDINOConfig(**config)).save_pretrained(root / "student.safetensors")
            args = diagnostic.build_parser().parse_args([
                "--checkpoint", str(root / "student.safetensors"), "--output_dir", str(root / "report"),
                "--teacher_model", "fake", "--vae", "fake", "--device", "cpu", "--width", "80", "--height", "64",
            ])
            with mock.patch.object(diagnostic, "load_teacher", return_value=(Teacher(), 3, [0, 0, 0], [1, 1, 1], {"fake": True})), \
                    mock.patch.object(diagnostic, "load_vae", return_value=VAE()):
                diagnostic.diagnose(args)
            metrics = json.loads((root / "report" / "metrics.json").read_text())
            self.assertEqual(metrics["grid_size"], [4, 5])
            self.assertEqual(metrics["encoder_version"], "v2")
            self.assertGreater((root / "report" / "alignment.png").stat().st_size, 1000)

    def manifest(self, root):
        provenance = {"teacher": "synthetic-test", "vae": "synthetic-test"}
        pid = digest(provenance)
        records = []
        for i in range(3):
            record = {"source_id": str(i), "width": 64, "height": 48, "repeats": 1, "batch_size": 1,
                      "view_id": str(i), "cache_file": f"{i}.safetensors"}
            tensors = {"latents": torch.randn(32, 6, 8), "patch_tokens": torch.randn(12, 8), "cls_token": torch.randn(8)}
            save_pair(root / record["cache_file"], tensors, record, pid, 8)
            records.append(record)
        manifest = root / "manifest.json"
        write_json(manifest, {"format": CACHE_FORMAT, "provenance": provenance, "provenance_id": pid,
                              "teacher_dim": 8, "records": records})
        return manifest, {"cache_provenance_id": pid, "cache_provenance": provenance}

    def test_trainer_initializes_from_v2_and_exactly_resumes_v2(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest, provenance = self.manifest(root)
            LatentDINOEncoder(self.config()).save_pretrained(root / "v2.safetensors", provenance)
            base = ["train", "--cache_manifest", str(manifest), "--device", "cpu", "--mixed_precision", "no",
                    "--max_train_steps", "4", "--save_every", "2", "--validation_fraction", "0", "--warmup_steps", "0"]
            extra = ["--encoder_version", "v2", "--v2_context_grids", "1", "2", "4", "--v2_summary_tokens", "3"]
            trainer.train(trainer.build_parser().parse_args(base + extra + ["--init_from", str(root / "v2.safetensors"),
                          "--output_dir", str(root / "full")]))
            info = json.loads((root / "full" / "training_config.json").read_text())
            self.assertEqual(info["model"]["encoder_version"], "v2")
            trainer.train(trainer.build_parser().parse_args(base + ["--resume", str(root / "full" / "latent_dinov3-0000002.state.pt"),
                          "--output_dir", str(root / "resumed")]))
            full = load_file(str(root / "full" / "latent_dinov3-0000004.safetensors"))
            resumed = load_file(str(root / "resumed" / "latent_dinov3-0000004.safetensors"))
            for key in full:
                torch.testing.assert_close(full[key], resumed[key], rtol=0, atol=0)
            self.assertGreater(float(full["v2_detail_gates"].abs().sum()), 0)
            del full, resumed

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA bf16 required")
    def test_v2_cuda_bf16_two_updates(self):
        model = LatentDINOEncoder(self.config()).cuda()
        model.gradient_checkpointing = True
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
        z = torch.randn(2, 32, 12, 20, device="cuda")
        target = {"patch_tokens": torch.randn(2, 60, 8, device="cuda"), "cls_token": torch.randn(2, 8, device="cuda")}
        for _ in range(2):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, _ = distillation_loss(model(z), target)
            loss.backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
            optimizer.step()
        self.assertGreater(float(model.v2_queries.grad.abs().sum()), 0)


if __name__ == "__main__":
    unittest.main()
