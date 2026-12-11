from argparse import ArgumentParser, Namespace

import pytest
import torch

from library import input_perturbation_sigma as window
from library import input_perturbation_amplitude as amplitude
from library import train_util
from tests.test_input_perturbation import _args, _NoiseScheduler, _noise_with_sigmas


@pytest.mark.parametrize("prefix", ["ip_noise", "input_perturbation", "flow_input_perturbation"])
def test_argument_aliases(prefix):
    parser = ArgumentParser()
    window.add_arguments(parser)
    args = parser.parse_args([f"--{prefix}_sigma_min", "0.2", f"--{prefix}_sigma_max", "0.8"])
    assert window.validate_options(args) == (0.2, 0.8)


@pytest.mark.parametrize("lower,upper,expected", [
    (0.2, None, [False, True, True, True, True]),
    (None, 0.8, [True, True, True, True, False]),
    (0.2, 0.8, [False, True, True, True, False]),
    (0.5, 0.5, [False, False, True, False, False]),
])
def test_inclusive_window_and_spatial_maps(lower, upper, expected):
    args = Namespace(ip_noise_sigma_min=lower, ip_noise_sigma_max=upper)
    sigmas = torch.tensor([0., 0.2, 0.5, 0.8, 1.])
    reference = torch.zeros(5, 2, 1, 1)
    mask = window.application_mask(args, reference, sigmas)
    assert mask.flatten().tolist() == expected
    spatial = sigmas.reshape(1, 1, 1, 5)
    mask = window.application_mask(args, torch.zeros(1, 2, 1, 5), spatial)
    assert mask.flatten().tolist() == expected


@pytest.mark.parametrize("lower,upper", [(-0.1, None), (None, 1.1),
    (float("nan"), None), (None, float("inf")), (0.8, 0.2)])
def test_invalid_bounds(lower, upper):
    with pytest.raises(ValueError):
        window.validate_options(Namespace(ip_noise_sigma_min=lower, ip_noise_sigma_max=upper))


def test_requires_flow_and_current_sigmas():
    args = Namespace(ip_noise_sigma_min=0.2)
    with pytest.raises(ValueError, match="flow_model"):
        window.validate_options(args, require_flow=True)
    with pytest.raises(ValueError, match="current RF sigmas"):
        window.application_mask(args, torch.zeros(2, 1), None)


def test_unconfigured_window_needs_no_sigmas():
    assert window.application_mask(Namespace(), torch.zeros(2, 1), None) is None


@pytest.mark.parametrize("mode", ["fixed", "uniform_energy", "uniform_energy_rms_control"])
def test_diagnostic_rms_respects_window(mode):
    args = Namespace(ip_noise_sigma_min=0.2, ip_noise_sigma_max=0.8,
                     ip_noise_gamma=0.1, ip_noise_amplitude_mode=mode,
                     flow_input_perturbation_mode="capped_accumulated_error")
    for sigma in (0.1, 0.9):
        assert amplitude.realized_state_rms(args, sigma, 0.1) == 0
        assert amplitude.expected_state_rms(args, sigma) == 0
    for sigma in (0.2, 0.5, 0.8):
        assert amplitude.realized_state_rms(args, sigma, 0.1) > 0
        assert amplitude.expected_state_rms(args, sigma) > 0




@pytest.mark.parametrize("mode", ["standard", "sigma_decay", "accumulated_error", "capped_accumulated_error"])
@pytest.mark.parametrize("amplitude_mode", ["fixed", "uniform_energy", "uniform_energy_rms_control"])
def test_sigma_window_training_keeps_target_and_schedule(mode, amplitude_mode):
    sigmas = torch.tensor([0.1, 0.2, 0.5, 0.8, 0.9])
    latents = torch.ones(5, 2, 2, 2)
    args = _args(flow_model=True, flow_uniform_shift=False, flow_uniform_static_ratio=None,
                 flow_use_ot=False, random_noise_shift=0.0, random_noise_multiplier=0.0,
                 self_flow_single_network=False, do_signal_correction_noise_v2=False,
                 do_signal_correction_noise_v3=False, flow_input_perturbation_mode=mode,
                 ip_noise_amplitude_mode=amplitude_mode, ip_noise_gamma_probability=0.7)
    torch.manual_seed(4242)
    target, ungated, times, _, returned_sigmas = _noise_with_sigmas(
        args, _NoiseScheduler(), latents, pre_sampled_sigmas=sigmas)
    args.ip_noise_sigma_min = 0.2
    args.ip_noise_sigma_max = 0.8
    torch.manual_seed(4242)
    gated_target, gated, gated_times, _, gated_sigmas = _noise_with_sigmas(
        args, _NoiseScheduler(), latents, pre_sampled_sigmas=sigmas)
    baseline = (1-sigmas[:, None, None, None])*latents + sigmas[:, None, None, None]*target
    torch.testing.assert_close(gated[1:4], ungated[1:4], rtol=0, atol=0)
    torch.testing.assert_close(gated[[0,4]], baseline[[0,4]], rtol=0, atol=0)
    assert torch.equal(target, gated_target)
    assert torch.equal(times, gated_times)
    assert torch.equal(returned_sigmas, gated_sigmas)


def test_sigma_window_spatial_application(monkeypatch):
    monkeypatch.setattr(torch, "randn_like", lambda value: torch.ones_like(value))
    reference = torch.zeros(1, 2, 1, 5)
    sigmas = torch.tensor([0.1, 0.2, 0.5, 0.8, 0.9]).reshape(1, 1, 1, 5)
    result = train_util.apply_input_perturbation(
        _args(flow_model=True, ip_noise_sigma_min=0.2, ip_noise_sigma_max=0.8),
        reference, distribution_sigmas=sigmas)
    expected = torch.tensor([0., 0.1, 0.1, 0.1, 0.]).reshape(1, 1, 1, 5).expand_as(reference)
    torch.testing.assert_close(result, expected)
