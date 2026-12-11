import argparse
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from library.latent_dino_loss import LatentDINOLoss, add_arguments, sigma_weights, validate_args
from library.latent_dinov3 import LatentDINOConfig, LatentDINOEncoder


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def args(**overrides):
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    values = vars(parser.parse_args([]))
    values.update(flow_model=True, latent_dino_weight=0.1, latent_dino_encoder="unused")
    values.update(overrides)
    return SimpleNamespace(**values)


def runtime(a=None):
    model = LatentDINOEncoder(LatentDINOConfig(teacher_dim=8, width=16, heads=2, context_depth=1,
                              readout_depth=1, context_grid=2, encoder_version="v2", v2_context_grids=(1, 2)))
    return LatentDINOLoss(a or args(), torch.device("cpu"), torch.float32, 0.6043, 0.0760, encoder=model)


def inputs():
    clean = torch.randn(2, 32, 6, 8)
    noise = torch.randn_like(clean)
    sigma = torch.tensor([0.25, 0.8])
    noisy = (1 - sigma[:, None, None, None]) * clean + sigma[:, None, None, None] * noise
    return clean, noisy, noise - clean, sigma


def test_exact_rf_prediction_agrees_and_raw_normalization_is_undone():
    loss_fn = runtime()
    clean, noisy, velocity, sigma = inputs()
    captured = []
    hook = loss_fn.encoder.register_forward_pre_hook(lambda _, values: captured.append(values[0].detach().clone()))
    loss, stats = loss_fn(noisy, velocity.requires_grad_(), clean.requires_grad_(), sigma)
    hook.remove()
    assert abs(loss.item()) < 1e-6
    torch.testing.assert_close(captured[0], clean[:1].detach() / 0.6043 + 0.0760)
    torch.testing.assert_close(captured[1], captured[0])
    assert stats["latent_dino/active_fraction"] == 0.5


def test_gradients_reach_prediction_only_and_encoder_stays_frozen():
    loss_fn = runtime()
    clean, noisy, velocity, sigma = inputs()
    velocity = (velocity + torch.randn_like(velocity) * 0.4).requires_grad_()
    clean.requires_grad_()
    loss, _ = loss_fn(noisy, velocity, clean, sigma)
    loss.backward()
    assert velocity.grad[0].abs().sum() > 0
    assert velocity.grad[1].abs().sum() == 0
    assert clean.grad is None
    assert all(p.grad is None and not p.requires_grad for p in loss_fn.encoder.parameters())
    assert not loss_fn.encoder.training


def test_all_high_noise_samples_skip_encoder_entirely():
    loss_fn = runtime()
    clean, noisy, velocity, _ = inputs()
    with mock.patch.object(loss_fn.encoder, "forward", side_effect=AssertionError("should not encode")):
        loss, stats = loss_fn(noisy, velocity.requires_grad_(), clean, torch.tensor([0.6, 1.0]))
    assert loss == 0
    assert stats["latent_dino/active_fraction"] == 0
    fm = (velocity - 1).square().mean()
    (fm + loss).backward()
    assert velocity.grad[1].abs().sum() > 0  # cutoff affects only auxiliary loss


def test_actual_sigma_weighting_and_cutoff():
    a = args()
    s = torch.tensor([0, 0.25, 0.5, 0.6, 1.0])
    torch.testing.assert_close(sigma_weights(s, a), torch.tensor([1, 0.5625, 0.25, 0, 0]))
    a.latent_dino_schedule = "constant"
    torch.testing.assert_close(sigma_weights(s, a), torch.tensor([1., 1, 1, 0, 0]))
    a.latent_dino_schedule, a.latent_dino_sigma_max = "cutoff_power", 0.5
    torch.testing.assert_close(sigma_weights(s, a), torch.tensor([1., 0.25, 0, 0, 0]))


def test_full_batch_denominator_and_sample_weights():
    loss_fn = runtime()
    clean, noisy, velocity, sigma = inputs()
    velocity = velocity + torch.randn_like(velocity)
    full, _ = loss_fn(noisy, velocity, clean, sigma)
    single, _ = loss_fn(noisy[:1], velocity[:1], clean[:1], sigma[:1])
    torch.testing.assert_close(full * 2, single)
    weighted, _ = loss_fn(noisy, velocity, clean, sigma, torch.tensor([3., 1]))
    torch.testing.assert_close(weighted, full * 3)


def test_checkpointing_preserves_input_gradients():
    loss_fn = runtime()
    clean, noisy, velocity, sigma = inputs()
    pred = (velocity + 0.3 * torch.randn_like(velocity)).requires_grad_()
    loss, _ = loss_fn(noisy, pred, clean, sigma)
    expected = torch.autograd.grad(loss, pred)[0]
    loss_fn.args.latent_dino_checkpointing = True
    loss, _ = loss_fn(noisy, pred, clean, sigma)
    actual = torch.autograd.grad(loss, pred)[0]
    torch.testing.assert_close(actual, expected)


def test_validation_rejects_unsupported_paths_and_bad_weights():
    validate_args(args())
    for override in ({"flow_model": False}, {"l2p_sdxl": True}, {"tdm": True},
                     {"self_flow_single_network": True},
                     {"latent_dino_weight": float("nan")}, {"latent_dino_sigma_max": 1.1},
                     {"latent_dino_patch_weight": 0}, {"unroll_steps": 1}):
        with pytest.raises(ValueError):
            validate_args(args(**override))


@pytest.mark.skipif(not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()), reason="CUDA bf16 required")
def test_frozen_encoder_cuda_backward_reaches_lora_like_layer():
    loss_fn = runtime(args(latent_dino_checkpointing=True))
    loss_fn.device, loss_fn.dtype = torch.device("cuda"), torch.bfloat16
    loss_fn.encoder.cuda()
    layer = torch.nn.Conv2d(32, 32, 1).cuda()
    clean, noisy, _, sigma = [x.cuda() for x in inputs()]
    velocity = layer(noisy)
    loss, _ = loss_fn(noisy, velocity, clean, sigma)
    loss.backward()
    assert torch.isfinite(layer.weight.grad).all()
    assert layer.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in loss_fn.encoder.parameters())


def test_frozen_encoder_rejects_zero_input_stem(tmp_path):
    config = LatentDINOConfig(teacher_dim=8,width=16,heads=2,context_depth=1,readout_depth=1,context_grid=2)
    model = LatentDINOEncoder(config)
    with torch.no_grad():
        model.stem[0].weight.zero_()
    path = tmp_path / 'zero-stem-v2.safetensors'
    model.save_pretrained(path)
    # Inspection/loading remains possible, but using it as a loss must fail.
    assert LatentDINOEncoder.from_pretrained(path).config.encoder_version == 'v2'
    with pytest.raises(ValueError,match='all-zero input stem'):
        LatentDINOLoss(args(latent_dino_encoder=str(path)),torch.device('cpu'),torch.float32,.6043,.0760)
