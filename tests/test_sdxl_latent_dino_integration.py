"""Exercise the actual fine-tuning hook without loading full SDXL weights."""

import ast
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def hook(filename="sdxl_train.py"):
    path = Path(__file__).resolve().parents[1] / filename
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    body = tree.body
    if filename == "train_network.py":
        body = next(n for n in body if isinstance(n, ast.ClassDef) and n.name == "NetworkTrainer").body
    train = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == "train")
    nodes = [n for n in ast.walk(train) if isinstance(n, ast.If) and
             ast.unparse(n.test) == "latent_dino_runtime is not None"]
    assert len(nodes) == 1
    if filename == "library/jina_training.py":
        class RenameJinaInputs(ast.NodeTransformer):
            def visit_Name(self, node):
                if node.id == 'noisy':
                    node.id = 'noisy_latents'
                elif node.id == 'prediction':
                    node.id = 'noise_pred'
                return node
        nodes = [RenameJinaInputs().visit(node) for node in nodes]
    return compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(path), "exec")


def environment(runtime):
    velocity = torch.randn(2, 32, 4, 4, requires_grad=True)
    weights = torch.tensor([1., 2.])
    return dict(latent_dino_runtime=runtime, latent_dino_stats={},
                accelerator=SimpleNamespace(autocast=nullcontext),
                batch={"loss_weights": weights}, loss_weights=weights, noise_pred=velocity,
                noisy_latents=torch.randn_like(velocity), latents=torch.randn_like(velocity),
                sigmas_returned=torch.tensor([0.2, 0.9]), loss=velocity.square().mean())


def test_finetune_adds_auxiliary_once_with_correct_inputs_and_logs_base_loss():
    calls = []

    def runtime(noisy, prediction, clean, sigmas, sample_weights):
        calls.append((noisy, clean, sigmas, sample_weights))
        return prediction.square().mean() * 0.1, {"latent_dino/weighted": prediction.detach().square().mean() * 0.1}

    env = environment(runtime)
    original = env["loss"]
    exec(hook(), env)
    torch.testing.assert_close(env["loss"], original * 1.1)
    torch.testing.assert_close(env["latent_dino_stats"]["latent_dino/fm"], original.detach())
    assert len(calls) == 1
    assert calls[0][0] is env["noisy_latents"]
    assert calls[0][1] is env["latents"]
    assert calls[0][2] is env["sigmas_returned"]
    assert calls[0][3] is env["batch"]["loss_weights"]
    env["loss"].backward()
    assert env["noise_pred"].grad.abs().sum() > 0


def test_disabled_hook_leaves_loss_unchanged_and_rejects_masked_auxiliary():
    env = environment(None)
    before = env["loss"]
    exec(hook(), env)
    assert env["loss"] is before
    assert env["latent_dino_stats"] == {}
    env = environment(lambda *values: None)
    env["batch"]["alpha_masks"] = torch.ones(2, 1, 32, 32)
    with pytest.raises(ValueError, match="alpha masks"):
        exec(hook(), env)


@pytest.mark.parametrize("sigmas", [[0.2, 0.9], [0.6, 1.0]])
@pytest.mark.parametrize("checkpointing", [False, True])
def test_finetune_and_lora_hooks_match_real_encoder_loss_metrics_and_gradients(sigmas, checkpointing):
    import argparse
    from library import latent_dino_loss
    from library.latent_dinov3 import LatentDINOConfig, LatentDINOEncoder

    parser = argparse.ArgumentParser()
    latent_dino_loss.add_arguments(parser)
    args = parser.parse_args(["--latent_dino_weight", "0.1", "--latent_dino_cls_weight", "0.25"])
    args.latent_dino_checkpointing = checkpointing
    config = LatentDINOConfig(teacher_dim=8, width=16, heads=2, context_depth=1,
                             readout_depth=1, context_grid=2, encoder_version="v2",
                             v2_summary_tokens=3, v2_context_grids=(1, 2))
    runtime = latent_dino_loss.LatentDINOLoss(args, torch.device("cpu"), torch.float32,
                                             0.6043, 0.0760, encoder=LatentDINOEncoder(config))
    first = environment(runtime)
    first["sigmas_returned"] = torch.tensor(sigmas)
    for filename in ("sdxl_train.py", "train_network.py", "library/jina_training.py"):
        env = dict(first)
        env["noise_pred"] = first["noise_pred"].detach().clone().requires_grad_()
        env["loss"] = env["noise_pred"].square().mean()
        env["latent_dino_stats"] = {}
        exec(hook(filename), env)
        env["loss"].backward()
        if filename == "sdxl_train.py":
            expected = env
        else:
            torch.testing.assert_close(expected["loss"], env["loss"], rtol=0, atol=0)
            torch.testing.assert_close(expected["noise_pred"].grad, env["noise_pred"].grad, rtol=0, atol=0)
            assert expected["latent_dino_stats"].keys() == env["latent_dino_stats"].keys()
            for key in expected["latent_dino_stats"]:
                torch.testing.assert_close(expected["latent_dino_stats"][key], env["latent_dino_stats"][key], rtol=0, atol=0)
    assert all(p.grad is None and not p.requires_grad for p in runtime.encoder.parameters())
