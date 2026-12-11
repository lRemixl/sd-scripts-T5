import random

import pytest
import torch

from library import custom_train_functions, multires_noise, train_util
from tests.test_input_perturbation import _args, _NoiseScheduler


def settings(**kwargs):
    return _args(flow_model=True, flow_uniform_shift=False, flow_uniform_static_ratio=None,
                 flow_use_ot=False, self_flow_single_network=False,
                 multires_noise_iterations=4, multires_noise_discount=0.3,
                 ip_noise_gamma=None, **kwargs)


def test_defaults_preserve_legacy_sampler_and_rng():
    args = settings()
    source = torch.ones(3, 4, 8, 12)
    random.seed(42)
    torch.manual_seed(42)
    expected = custom_train_functions.pyramid_noise_like(source.clone(), source.device, 4, 0.3)
    next_random = torch.rand(3)
    random.seed(42)
    torch.manual_seed(42)
    actual = multires_noise.apply_multires_noise(args, source.clone())
    assert torch.equal(actual, expected)
    assert torch.equal(torch.rand(3), next_random)


def test_probability_selects_examples_and_preserves_input(monkeypatch):
    noise = torch.arange(5.).reshape(5, 1, 1, 1)
    original = noise.clone()
    monkeypatch.setattr(torch, "rand", lambda size, **kwargs: torch.tensor([.1, .3, .9, .0, .2]))

    def mutating_pyramid(noise, device, iterations, discount):
        assert iterations == 4
        assert discount == 0.3
        noise.add_(10)
        return noise

    monkeypatch.setattr(custom_train_functions, "pyramid_noise_like", mutating_pyramid)
    actual = multires_noise.apply_multires_noise(settings(multires_noise_probability=.3), noise)
    assert torch.equal(actual.flatten(), torch.tensor([10., 1., 2., 13., 14.]))
    assert torch.equal(noise, original)


@pytest.mark.parametrize("bounds,expected", [
    ({"multires_noise_sigma_min": .2}, [False, True, True, True, True]),
    ({"multires_noise_sigma_max": .8}, [True, True, True, True, False]),
    ({"multires_noise_sigma_min": .2, "multires_noise_sigma_max": .8}, [False, True, True, True, False]),
    ({"multires_noise_sigma_min": .5, "multires_noise_sigma_max": .5}, [False, False, True, False, False]),
])
def test_sigma_window_inclusive(bounds, expected, monkeypatch):
    monkeypatch.setattr(custom_train_functions, "pyramid_noise_like", lambda noise, *a: noise + 1)
    noise = torch.zeros(5, 4, 2, 2)
    actual = multires_noise.apply_multires_noise(settings(**bounds), noise, torch.tensor([.1, .2, .5, .8, .9]))
    assert actual[:, 0, 0, 0].bool().tolist() == expected


def test_zero_probability_does_not_sample_or_mutate(monkeypatch):
    def unexpected(*a, **kw):
        raise AssertionError("No RNG should be consumed")
    monkeypatch.setattr(custom_train_functions, "pyramid_noise_like", unexpected)
    monkeypatch.setattr(torch, "rand", unexpected)
    noise = torch.ones(2, 4, 8, 8)
    assert multires_noise.apply_multires_noise(settings(multires_noise_probability=0), noise) is noise


@pytest.mark.parametrize("option,value", [
    ("multires_noise_probability", -.1), ("multires_noise_probability", 1.1),
    ("multires_noise_probability", float("nan")),
    ("multires_noise_sigma_min", -.1), ("multires_noise_sigma_max", 1.1),
    ("multires_noise_sigma_max", float("inf")),
    ("multires_noise_discount", -.1), ("multires_noise_discount", float("nan")),
    ("multires_noise_iterations", -1),
])
def test_invalid_options(option, value):
    args = settings()
    setattr(args, option, value)
    with pytest.raises(ValueError, match=option):
        multires_noise.validate_options(args)


def test_reversed_window_and_diffusion_window_rejected():
    with pytest.raises(ValueError, match="must be <="):
        multires_noise.validate_options(settings(multires_noise_sigma_min=.8, multires_noise_sigma_max=.2))
    args = settings(multires_noise_sigma_min=.2)
    args.flow_model = False
    with pytest.raises(ValueError, match="flow_model"):
        multires_noise.validate_options(args)


def test_shared_parser_exposes_new_options():
    from sdxl_train_network import setup_parser

    parser = setup_parser()
    args = parser.parse_args(["--flow_model", "--multires_noise_iterations", "6",
        "--multires_noise_discount", "0.4", "--multires_noise_probability", "0.3",
        "--multires_noise_sigma_min", "0.2", "--multires_noise_sigma_max", "0.8"])
    assert multires_noise.validate_options(args) == (6, .4, .3, .2, .8)


def test_sdxl_lora_toml_config(tmp_path, monkeypatch):
    import sys
    from sdxl_train_network import setup_parser

    config = tmp_path / "training.toml"
    config.write_text('''flow_model = true
network_module = "networks.lora"
multires_noise_iterations = 6
multires_noise_discount = 0.4
multires_noise_probability = 0.3
multires_noise_sigma_min = 0.2
multires_noise_sigma_max = 0.8
''', encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["sdxl_train_network.py", "--config_file", str(config)])
    parser = setup_parser()
    args = train_util.read_config_from_file(parser.parse_args(), parser)
    assert args.flow_model and args.network_module == "networks.lora"
    assert multires_noise.validate_options(args) == (6, .4, .3, .2, .8)


def test_probability_and_sigma_window_combine(monkeypatch):
    monkeypatch.setattr(torch, "rand", lambda size, **kw: torch.tensor([.0, .9, .1, .0]))
    monkeypatch.setattr(custom_train_functions, "pyramid_noise_like", lambda noise, *a: noise + 10)
    args = settings(multires_noise_probability=.3, multires_noise_sigma_min=.2, multires_noise_sigma_max=.8)
    actual = multires_noise.apply_multires_noise(args, torch.zeros(4, 4, 2, 2), torch.tensor([.1, .2, .8, .9]))
    assert actual[:, 0, 0, 0].tolist() == [0., 0., 10., 0.]


def test_diffusion_uses_pyramid_noise_for_both_input_and_target(monkeypatch):
    monkeypatch.setattr(custom_train_functions, "pyramid_noise_like", lambda noise, *a: noise + 10)
    args = settings(multires_noise_probability=1.)
    args.flow_model = False
    latents = torch.ones(2, 4, 2, 2)
    torch.manual_seed(12)
    expected = torch.randn_like(latents) + 10
    torch.manual_seed(12)
    noise, noisy_latents, _, _, _ = train_util.get_noise_noisy_latents_and_timesteps(
        args, _NoiseScheduler(), latents, pre_sampled_timesteps=torch.tensor([25, 75]), return_sigmas=True)
    torch.testing.assert_close(noise, expected)
    scale = torch.tensor([.25, .75]).reshape(2, 1, 1, 1)
    torch.testing.assert_close(noisy_latents, (1-scale) * latents + scale * expected)


@pytest.mark.parametrize("use_ot", [False, True])
def test_rf_input_and_velocity_target_use_same_selected_noise(use_ot, monkeypatch):
    args = settings(multires_noise_sigma_min=.2, multires_noise_sigma_max=.8)
    args.flow_use_ot = use_ot
    if use_ot:
        def reverse_assignment(*a, **kw):
            return None, (torch.arange(5), torch.arange(4, -1, -1))
        monkeypatch.setattr(train_util, "optimal_transport_assignment", reverse_assignment)
    monkeypatch.setattr(custom_train_functions, "pyramid_noise_like", lambda noise, *a: noise + 10)
    latents = torch.ones(5, 4, 2, 2)
    sigmas = torch.tensor([.1, .2, .5, .8, .9])
    torch.manual_seed(123)
    base_noise = torch.randn_like(latents)
    if use_ot:
        base_noise = base_noise.flip(0)
    expected = base_noise.clone()
    expected[1:4] += 10
    torch.manual_seed(123)
    noise, noisy_latents, times, _, returned_sigmas = train_util.get_noise_noisy_latents_and_timesteps(
        args, _NoiseScheduler(), latents, pre_sampled_sigmas=sigmas, return_sigmas=True)
    torch.testing.assert_close(noise, expected, rtol=0, atol=0)
    sigma = sigmas[:, None, None, None]
    torch.testing.assert_close(noisy_latents, sigma * expected + (1-sigma) * latents)
    # This is the velocity target used by the SDXL LoRA network trainer.
    torch.testing.assert_close(noise - latents, expected - latents)
    assert torch.equal(times, (sigmas * 100).long())
    assert torch.equal(returned_sigmas, sigmas)


def test_window_uses_final_shifted_sigma(monkeypatch):
    args = settings(multires_noise_sigma_min=.5, multires_noise_sigma_max=.7)
    args.flow_uniform_static_ratio = 2.
    monkeypatch.setattr(train_util, "sample_flow_sigmas", lambda *a: torch.tensor([.2, .4, .8]))
    monkeypatch.setattr(custom_train_functions, "pyramid_noise_like", lambda noise, *a: noise + 10)
    latents = torch.ones(3, 4, 2, 2)
    torch.manual_seed(123)
    expected = torch.randn_like(latents)
    expected[1] += 10  # shifted sigmas: 1/3, 4/7, 8/9
    torch.manual_seed(123)
    noise, _, _, _, _ = train_util.get_noise_noisy_latents_and_timesteps(args, _NoiseScheduler(), latents, return_sigmas=True)
    torch.testing.assert_close(noise, expected)
