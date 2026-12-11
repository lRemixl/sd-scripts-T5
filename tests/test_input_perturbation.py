from argparse import ArgumentParser, Namespace
from types import SimpleNamespace

import pytest
import torch

from library import train_util, flow_training


class _NoiseScheduler:
    config = SimpleNamespace(num_train_timesteps=100)

    @staticmethod
    def add_noise(latents, noise, timesteps):
        scale = timesteps.to(latents.dtype).view(-1, 1, 1, 1) / 100.0
        return (1.0 - scale) * latents + scale * noise


def _args(**overrides):
    values = dict(
        noise_offset=0.0,
        noise_offset_random_strength=False,
        adaptive_noise_scale=None,
        multires_noise_iterations=0,
        multires_noise_discount=0.3,
        noise_augmentation_cfg=False,
        flow_model=False,
        min_timestep=None,
        max_timestep=None,
        loss_type="l2",
        huber_schedule="constant",
        huber_c=0.1,
        ip_noise_gamma=0.1,
        ip_noise_gamma_random_strength=False,
        ip_noise_gamma_probability=1.0,
        ip_noise_distribution="gaussian",
        ip_noise_distribution_mix=None,
        ip_noise_distribution_mix_sigma_power=None,
        ip_noise_multiscale_levels=5,
        ip_noise_multiscale_discount=0.7,
        ip_noise_localized_blob_count=16,
        ip_noise_localized_radius_min=2.0,
        ip_noise_localized_radius_max=8.0,
        ip_noise_localized_background_fraction=0.2,
        ip_noise_localized_channel_rank=4,
        flow_input_perturbation_mode="standard",
        flow_input_perturbation_accumulation_power=0.5,
        flow_input_perturbation_decay=False,
    )
    values.update(overrides)
    return Namespace(**values)


@pytest.mark.parametrize("gamma_flag", ["--ip_noise_gamma", "--input_perturbation_gamma"])
def test_input_perturbation_argument_has_descriptive_aliases(gamma_flag):
    parser = ArgumentParser()
    train_util.add_training_arguments(parser, support_dreambooth=False)

    args = parser.parse_args(
        [gamma_flag, "0.2", "--input_perturbation_random_strength"]
    )

    assert args.ip_noise_gamma == pytest.approx(0.2)
    assert args.ip_noise_gamma_random_strength is True


@pytest.mark.parametrize(
    "probability_flag",
    ["--ip_noise_gamma_probability", "--input_perturbation_probability"],
)
def test_input_perturbation_probability_argument_aliases(probability_flag):
    parser = ArgumentParser()
    train_util.add_training_arguments(parser, support_dreambooth=False)

    args = parser.parse_args([probability_flag, "0.8"])

    assert args.ip_noise_gamma_probability == pytest.approx(0.8)


def test_input_perturbation_probability_selects_examples_independently(monkeypatch):
    noise = torch.zeros(5, 1, 1, 1)
    gamma = 0.1118

    monkeypatch.setattr(torch, "randn_like", lambda value: torch.ones_like(value))

    def fixed_uniforms(size, *, device):
        assert size == (5,)
        return torch.tensor([0.05, 0.95, 0.79, 0.80, 0.20], device=device)

    monkeypatch.setattr(torch, "rand", fixed_uniforms)

    perturbed = train_util.apply_input_perturbation(
        _args(ip_noise_gamma=gamma, ip_noise_gamma_probability=0.8),
        noise,
    )

    expected = torch.tensor([gamma, 0.0, gamma, 0.0, gamma]).view_as(noise)
    assert torch.allclose(perturbed, expected)


def test_zero_input_perturbation_probability_is_exact_noop():
    noise = torch.randn(3, 2, 2, 2)
    result = train_util.apply_input_perturbation(
        _args(ip_noise_gamma=0.1118, ip_noise_gamma_probability=0.0),
        noise,
    )

    assert result is noise


def test_diffusion_input_perturbation_does_not_change_target_noise():
    latents = torch.tensor([[[[2.0]]], [[[4.0]]]])
    timesteps = torch.tensor([25, 75])
    gamma = 0.2

    torch.manual_seed(1234)
    noise, noisy_latents, returned_timesteps, _, _ = _noise_with_sigmas(
        _args(ip_noise_gamma=gamma),
        _NoiseScheduler(),
        latents,
        pre_sampled_timesteps=timesteps,
    )

    torch.manual_seed(1234)
    expected_target_noise = torch.randn_like(latents)
    perturbation_noise = torch.randn_like(latents)
    sigma = timesteps.to(latents.dtype).view(-1, 1, 1, 1) / 100.0
    expected_input = (1.0 - sigma) * latents + sigma * (
        expected_target_noise + gamma * perturbation_noise
    )

    assert torch.equal(returned_timesteps, timesteps)
    assert torch.equal(noise, expected_target_noise)
    assert torch.allclose(noisy_latents, expected_input)


def test_flow_input_perturbation_scales_with_sigma_and_keeps_velocity_target():
    latents = torch.tensor([[[[2.0]]], [[[4.0]]]])
    sigmas = torch.tensor([0.0, 0.75])
    gamma = 0.3
    args = _args(
        flow_model=True,
        flow_uniform_shift=False,
        flow_uniform_static_ratio=None,
        flow_use_ot=False,
        random_noise_shift=0.0,
        random_noise_multiplier=0.0,
        self_flow_single_network=False,
        do_signal_correction_noise_v2=False,
        do_signal_correction_noise_v3=False,
        ip_noise_gamma=gamma,
    )

    torch.manual_seed(5678)
    noise, noisy_latents, timesteps, _, returned_sigmas = (
        _noise_with_sigmas(
            args,
            _NoiseScheduler(),
            latents,
            pre_sampled_sigmas=sigmas,
        )
    )

    torch.manual_seed(5678)
    expected_target_noise = torch.randn_like(latents)
    perturbation_noise = torch.randn_like(latents)
    sigma = sigmas.view(-1, 1, 1, 1)
    expected_input = (1.0 - sigma) * latents + sigma * (
        expected_target_noise + gamma * perturbation_noise
    )

    assert torch.equal(returned_sigmas, sigmas)
    assert torch.equal(timesteps, sigmas * 100.0)
    assert torch.equal(noise, expected_target_noise)
    assert torch.equal(noise - latents, expected_target_noise - latents)
    assert torch.allclose(noisy_latents, expected_input)
    assert torch.equal(noisy_latents[0], latents[0])


def test_flow_input_perturbation_optional_decay_uses_sigma_squared():
    latents = torch.tensor([[[[2.0]]], [[[4.0]]]])
    sigmas = torch.tensor([0.25, 0.75])
    gamma = 0.3
    args = _args(
        flow_model=True,
        flow_uniform_shift=False,
        flow_uniform_static_ratio=None,
        flow_use_ot=False,
        random_noise_shift=0.0,
        random_noise_multiplier=0.0,
        self_flow_single_network=False,
        do_signal_correction_noise_v2=False,
        do_signal_correction_noise_v3=False,
        ip_noise_gamma=gamma,
        flow_input_perturbation_decay=True,
    )

    torch.manual_seed(9012)
    noise, noisy_latents, _, _, _ = _noise_with_sigmas(
        args,
        _NoiseScheduler(),
        latents,
        pre_sampled_sigmas=sigmas,
    )

    torch.manual_seed(9012)
    expected_target_noise = torch.randn_like(latents)
    perturbation_noise = torch.randn_like(latents)
    sigma = sigmas.view(-1, 1, 1, 1)
    expected_input = (1.0 - sigma) * latents + sigma * (
        expected_target_noise + gamma * sigma * perturbation_noise
    )

    assert torch.equal(noise, expected_target_noise)
    assert torch.allclose(noisy_latents, expected_input)


def test_flow_input_perturbation_decay_argument_is_available():
    parser = ArgumentParser()
    train_util.add_training_arguments(parser, support_dreambooth=False)

    args = parser.parse_args(["--flow_input_perturbation_decay"])

    assert args.flow_input_perturbation_decay is True


@pytest.mark.parametrize("mode", ["accumulated_error", "capped_accumulated_error"])
def test_accumulated_error_mode_grows_toward_clean_endpoint_and_keeps_target(mode):
    latents = torch.tensor([[[[2.0]]], [[[4.0]]], [[[6.0]]], [[[8.0]]]])
    sigmas = torch.tensor([1.0, 0.75, 0.05, 0.0])
    gamma = 0.2
    args = _args(
        flow_model=True,
        flow_uniform_shift=False,
        flow_uniform_static_ratio=None,
        flow_use_ot=False,
        random_noise_shift=0.0,
        random_noise_multiplier=0.0,
        self_flow_single_network=False,
        do_signal_correction_noise_v2=False,
        do_signal_correction_noise_v3=False,
        ip_noise_gamma=gamma,
        flow_input_perturbation_mode=mode,
        flow_input_perturbation_accumulation_power=0.5,
    )

    torch.manual_seed(3456)
    noise, noisy_latents, _, _, _ = _noise_with_sigmas(
        args,
        _NoiseScheduler(),
        latents,
        pre_sampled_sigmas=sigmas,
    )

    torch.manual_seed(3456)
    expected_target_noise = torch.randn_like(latents)
    perturbation_noise = torch.randn_like(latents)
    sigma = sigmas.view(-1, 1, 1, 1)
    accumulated_std = gamma * (1.0 - sigma).sqrt()
    if mode == "capped_accumulated_error":
        accumulated_std = torch.minimum(accumulated_std, 0.5*sigma)
    expected_input = (1.0 - sigma) * latents + sigma * expected_target_noise
    expected_input = expected_input + accumulated_std * perturbation_noise

    assert torch.equal(noise, expected_target_noise)
    assert torch.allclose(noisy_latents, expected_input)
    assert torch.equal(noisy_latents[0], expected_target_noise[0])
    if mode == "capped_accumulated_error":
        assert torch.equal(noisy_latents[-1], latents[-1])




@pytest.mark.parametrize('ratio', [0., -1., float('nan'), float('inf')])
def test_capped_accumulation_rejects_invalid_cap(ratio):
    with pytest.raises(ValueError, match='sigma_max_ratio'):
        train_util.get_flow_accumulated_error_scale(_args(
            flow_input_perturbation_mode='capped_accumulated_error',
            flow_input_perturbation_sigma_max_ratio=ratio), torch.tensor([.5]))


def test_capped_accumulation_cli():
    parser = ArgumentParser()
    train_util.add_training_arguments(parser, support_dreambooth=False)
    args = parser.parse_args(['--flow_input_perturbation_mode', 'capped_accumulated_error',
                              '--flow_input_perturbation_sigma_max_ratio', '.4'])
    assert args.flow_input_perturbation_sigma_max_ratio == .4
    assert train_util.get_flow_input_perturbation_mode(args) == 'capped_accumulated_error'




def test_accumulated_error_power_one_models_coherent_drift_schedule():
    sigmas = torch.tensor([1.0, 0.75, 0.25, 0.0])
    scale = train_util.get_flow_accumulated_error_scale(
        _args(flow_input_perturbation_accumulation_power=1.0), sigmas
    )
    assert torch.allclose(scale, torch.tensor([0.0, 0.25, 0.75, 1.0]))


def test_uniform_input_perturbation_is_bounded_and_unit_variance_scaled(monkeypatch):
    reference = torch.zeros(2, 1, 1, 1)
    monkeypatch.setattr(torch, "rand_like", lambda value: torch.full_like(value, 0.75))
    result = train_util.apply_input_perturbation(
        _args(ip_noise_gamma=0.2, ip_noise_distribution="uniform"), reference
    )
    assert torch.allclose(result, torch.full_like(reference, 0.1 * (3.0 ** 0.5)))


def test_multiscale_gaussian_is_spatially_correlated_and_unit_rms():
    reference = torch.zeros(3, 4, 32, 24)
    args = _args(
        ip_noise_gamma=0.2,
        ip_noise_distribution="multiscale_gaussian",
        ip_noise_multiscale_levels=5,
        ip_noise_multiscale_discount=0.7,
    )

    torch.manual_seed(2468)
    result = train_util.apply_input_perturbation(args, reference)

    per_example_rms = result.float().square().mean(dim=(1, 2, 3)).sqrt()
    horizontal_neighbor_product = (result[..., :, 1:] * result[..., :, :-1]).mean()
    assert result.shape == reference.shape
    assert torch.allclose(per_example_rms, torch.full_like(per_example_rms, 0.2), atol=1e-5)
    assert horizontal_neighbor_product > 0.0


def test_multiscale_gaussian_rejects_non_image_tensor():
    with pytest.raises(ValueError, match=r"requires a 4D \[B, C, H, W\]"):
        train_util.apply_input_perturbation(
            _args(ip_noise_distribution="multiscale_gaussian"),
            torch.zeros(2, 8),
        )


def test_localized_multiscale_gaussian_is_blob_like_and_unit_rms():
    reference = torch.zeros(3, 32, 64, 48)
    args = _args(
        ip_noise_gamma=0.2,
        ip_noise_distribution="localized_multiscale_gaussian",
        ip_noise_localized_blob_count=12,
        ip_noise_localized_radius_min=2.0,
        ip_noise_localized_radius_max=7.0,
        ip_noise_localized_background_fraction=0.1,
        ip_noise_localized_channel_rank=4,
    )

    torch.manual_seed(97531)
    result = train_util.apply_input_perturbation(args, reference)

    per_example_rms = result.float().square().mean(dim=(1, 2, 3)).sqrt()
    spatial_rms = result[0].float().square().mean(dim=0).sqrt()
    spatial_coefficient_of_variation = spatial_rms.std() / spatial_rms.mean()
    assert result.shape == reference.shape
    assert torch.allclose(per_example_rms, torch.full_like(per_example_rms, 0.2), atol=1e-5)
    assert spatial_coefficient_of_variation > 0.25


def test_localized_multiscale_gaussian_rejects_non_image_tensor():
    with pytest.raises(ValueError, match=r"requires a 4D \[B, C, H, W\]"):
        train_util.apply_input_perturbation(
            _args(ip_noise_distribution="localized_multiscale_gaussian"),
            torch.zeros(2, 8),
        )


def test_distribution_mix_assigns_unclaimed_probability_to_base_distribution():
    mixture = train_util.get_input_perturbation_distribution_mix(
        _args(ip_noise_distribution_mix="localized_multiscale_gaussian:0.25")
    )
    assert dict(mixture) == pytest.approx(
        {"localized_multiscale_gaussian": 0.25, "gaussian": 0.75}
    )


def test_distribution_mix_samples_a_distribution_per_example(monkeypatch):
    reference = torch.zeros(4, 2, 2, 2)
    args = _args(ip_noise_distribution_mix="localized_multiscale_gaussian:0.25")

    def fixed_multinomial(probabilities, num_samples, replacement):
        assert probabilities.tolist() == pytest.approx([0.25, 0.75])
        assert num_samples == 4
        assert replacement is True
        return torch.tensor([0, 1, 1, 0], device=probabilities.device)

    def fixed_sampler(_args_value, sub_reference, distribution):
        value = 2.0 if distribution == "localized_multiscale_gaussian" else 1.0
        return torch.full_like(sub_reference, value)

    monkeypatch.setattr(torch, "multinomial", fixed_multinomial)
    monkeypatch.setattr(flow_training, "_sample_input_perturbation_distribution", fixed_sampler)
    result = flow_training._sample_input_perturbation(args, reference)

    assert torch.equal(result[:, 0, 0, 0], torch.tensor([2.0, 1.0, 1.0, 2.0]))


def test_sigma_conditioned_distribution_mix_interpolates_from_base_to_endpoint():
    args = _args(
        flow_model=True,
        ip_noise_distribution="gaussian",
        ip_noise_distribution_mix="localized_multiscale_gaussian:0.25",
        ip_noise_distribution_mix_sigma_power=2.0,
    )
    names, probabilities = train_util.get_sigma_conditioned_input_perturbation_probabilities(
        args,
        torch.tensor([1.0, 0.5, 0.0]),
    )

    assert names == ["localized_multiscale_gaussian", "gaussian"]
    assert torch.allclose(
        probabilities,
        torch.tensor([
            [0.0, 1.0],
            [0.0625, 0.9375],
            [0.25, 0.75],
        ]),
    )


def test_sigma_conditioned_distribution_mix_routes_each_example(monkeypatch):
    reference = torch.zeros(3, 2, 2, 2)
    args = _args(
        flow_model=True,
        ip_noise_distribution="gaussian",
        ip_noise_distribution_mix="localized_multiscale_gaussian:1.0",
        ip_noise_distribution_mix_sigma_power=1.0,
    )

    def fixed_multinomial(probabilities, num_samples, replacement):
        assert torch.allclose(
            probabilities,
            torch.tensor([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]]),
        )
        assert num_samples == 1
        assert replacement is True
        return torch.tensor([[1], [0], [0]], device=probabilities.device)

    def fixed_sampler(_args_value, sub_reference, distribution):
        value = 2.0 if distribution == "localized_multiscale_gaussian" else 1.0
        return torch.full_like(sub_reference, value)

    monkeypatch.setattr(torch, "multinomial", fixed_multinomial)
    monkeypatch.setattr(flow_training, "_sample_input_perturbation_distribution", fixed_sampler)
    result = flow_training._sample_input_perturbation(
        args,
        reference,
        distribution_sigmas=torch.tensor([1.0, 0.5, 0.0]),
    )

    assert torch.equal(result[:, 0, 0, 0], torch.tensor([1.0, 2.0, 2.0]))


def test_flow_path_passes_current_sigmas_to_distribution_schedule(monkeypatch):
    latents = torch.tensor([[[[2.0]]], [[[4.0]]], [[[6.0]]]])
    sigmas = torch.tensor([1.0, 0.5, 0.0])
    gamma = 0.2
    args = _args(
        flow_model=True,
        flow_uniform_shift=False,
        flow_uniform_static_ratio=None,
        flow_use_ot=False,
        random_noise_shift=0.0,
        random_noise_multiplier=0.0,
        self_flow_single_network=False,
        do_signal_correction_noise_v2=False,
        do_signal_correction_noise_v3=False,
        ip_noise_gamma=gamma,
        flow_input_perturbation_mode="accumulated_error",
        flow_input_perturbation_accumulation_power=0.5,
        ip_noise_distribution="gaussian",
        ip_noise_distribution_mix="localized_multiscale_gaussian:1.0",
        ip_noise_distribution_mix_sigma_power=1.0,
    )

    def fixed_multinomial(probabilities, num_samples, replacement):
        assert torch.allclose(
            probabilities,
            torch.tensor([[0.0, 1.0], [0.5, 0.5], [1.0, 0.0]]),
        )
        return torch.tensor([[1], [0], [0]], device=probabilities.device)

    def fixed_sampler(_args_value, sub_reference, distribution):
        value = 2.0 if distribution == "localized_multiscale_gaussian" else 1.0
        return torch.full_like(sub_reference, value)

    monkeypatch.setattr(torch, "multinomial", fixed_multinomial)
    monkeypatch.setattr(flow_training, "_sample_input_perturbation_distribution", fixed_sampler)
    torch.manual_seed(8642)
    noise, noisy_latents, _, _, _ = _noise_with_sigmas(
        args,
        _NoiseScheduler(),
        latents,
        pre_sampled_sigmas=sigmas,
    )

    sigma_view = sigmas.view(-1, 1, 1, 1)
    clean_path = sigma_view * noise + (1.0 - sigma_view) * latents
    sampled_fields = torch.tensor([1.0, 2.0, 2.0]).view(-1, 1, 1, 1)
    expected = clean_path + gamma * (1.0 - sigma_view).sqrt() * sampled_fields
    assert torch.allclose(noisy_latents, expected)


def test_sigma_conditioned_distribution_mix_uses_mean_sigma_for_heterogeneous_state():
    args = _args(
        flow_model=True,
        ip_noise_distribution="gaussian",
        ip_noise_distribution_mix="localized_multiscale_gaussian:1.0",
        ip_noise_distribution_mix_sigma_power=1.0,
    )
    heterogeneous_sigma = torch.tensor([
        [[[1.0, 0.0], [1.0, 0.0]]],
        [[[0.5, 0.5], [0.5, 0.5]]],
    ])
    names, probabilities = train_util.get_sigma_conditioned_input_perturbation_probabilities(
        args,
        heterogeneous_sigma,
    )

    assert names == ["localized_multiscale_gaussian", "gaussian"]
    assert torch.allclose(probabilities, torch.tensor([[0.5, 0.5], [0.5, 0.5]]))


def test_sigma_conditioned_distribution_mix_requires_sigmas_when_sampling():
    args = _args(
        flow_model=True,
        ip_noise_distribution_mix="localized_multiscale_gaussian:0.25",
        ip_noise_distribution_mix_sigma_power=1.0,
    )
    with pytest.raises(ValueError, match="requires the current Rectified Flow sigmas"):
        flow_training._sample_input_perturbation(args, torch.zeros(2, 1, 2, 2))


@pytest.mark.parametrize("sigma", [-0.01, 1.01, float("nan"), float("inf")])
def test_sigma_conditioned_distribution_mix_rejects_invalid_sigmas(sigma):
    args = _args(
        flow_model=True,
        ip_noise_distribution_mix="localized_multiscale_gaussian:0.25",
        ip_noise_distribution_mix_sigma_power=1.0,
    )
    with pytest.raises(ValueError, match=r"finite and in \[0, 1\]"):
        train_util.get_sigma_conditioned_input_perturbation_probabilities(
            args,
            torch.tensor([sigma]),
        )


@pytest.mark.parametrize(
    "mix_spec, message",
    [
        ("localized_multiscale_gaussian:0.6,uniform:0.5", "greater than 1"),
        ("not_a_distribution:0.5", "Unknown distribution"),
        ("localized_multiscale_gaussian", "distribution:probability"),
    ],
)
def test_distribution_mix_rejects_invalid_specs(mix_spec, message):
    with pytest.raises(ValueError, match=message):
        train_util.get_input_perturbation_distribution_mix(
            _args(ip_noise_distribution_mix=mix_spec)
        )


def test_accumulated_error_cli_arguments_are_available():
    parser = ArgumentParser()
    train_util.add_training_arguments(parser, support_dreambooth=False)
    args = parser.parse_args([
        "--flow_input_perturbation_mode", "accumulated_error",
        "--flow_input_perturbation_accumulation_power", "0.75",
        "--input_perturbation_distribution", "uniform",
    ])
    assert args.flow_input_perturbation_mode == "accumulated_error"
    assert args.flow_input_perturbation_accumulation_power == pytest.approx(0.75)
    assert args.ip_noise_distribution == "uniform"


def test_multiscale_gaussian_cli_arguments_are_available():
    parser = ArgumentParser()
    train_util.add_training_arguments(parser, support_dreambooth=False)
    args = parser.parse_args([
        "--input_perturbation_distribution", "multiscale_gaussian",
        "--ip_noise_multiscale_levels", "6",
        "--ip_noise_multiscale_discount", "0.8",
    ])
    assert args.ip_noise_distribution == "multiscale_gaussian"
    assert args.ip_noise_multiscale_levels == 6
    assert args.ip_noise_multiscale_discount == pytest.approx(0.8)


def test_localized_distribution_and_mixture_cli_arguments_are_available():
    parser = ArgumentParser()
    train_util.add_training_arguments(parser, support_dreambooth=False)
    args = parser.parse_args([
        "--input_perturbation_distribution", "gaussian",
        "--ip_noise_distribution_mix", "localized_multiscale_gaussian:0.25",
        "--ip_noise_distribution_mix_sigma_power", "1.5",
        "--ip_noise_localized_blob_count", "20",
        "--ip_noise_localized_radius_min", "1.5",
        "--ip_noise_localized_radius_max", "9",
        "--ip_noise_localized_background_fraction", "0.15",
        "--ip_noise_localized_channel_rank", "3",
    ])
    assert args.ip_noise_distribution == "gaussian"
    assert args.ip_noise_distribution_mix == "localized_multiscale_gaussian:0.25"
    assert args.ip_noise_distribution_mix_sigma_power == pytest.approx(1.5)
    assert args.ip_noise_localized_blob_count == 20
    assert args.ip_noise_localized_radius_min == pytest.approx(1.5)
    assert args.ip_noise_localized_radius_max == pytest.approx(9.0)
    assert args.ip_noise_localized_background_fraction == pytest.approx(0.15)
    assert args.ip_noise_localized_channel_rank == 3


def test_legacy_decay_rejects_a_second_explicit_mode():
    with pytest.raises(ValueError, match="legacy alias"):
        train_util.get_flow_input_perturbation_mode(
            _args(flow_input_perturbation_decay=True, flow_input_perturbation_mode="accumulated_error")
        )


@pytest.mark.parametrize("gamma", [-0.1, float("nan"), float("inf")])
def test_input_perturbation_rejects_invalid_gamma(gamma):
    with pytest.raises(ValueError, match="finite, non-negative"):
        train_util.apply_input_perturbation(_args(ip_noise_gamma=gamma), torch.zeros(1))


@pytest.mark.parametrize("probability", [-0.1, 1.1, float("nan"), float("inf")])
def test_input_perturbation_rejects_invalid_probability(probability):
    with pytest.raises(ValueError, match=r"must be in \[0, 1\]"):
        train_util.apply_input_perturbation(
            _args(ip_noise_gamma_probability=probability),
            torch.zeros(1),
        )






def test_per_example_amplitude_rf_input_and_target_preservation(monkeypatch):
    from library import input_perturbation_amplitude as amplitude
    a=_args(flow_model=True,flow_uniform_shift=False,flow_uniform_static_ratio=None,flow_use_ot=False,
        random_noise_shift=0.,random_noise_multiplier=0.,self_flow_single_network=False,
        do_signal_correction_noise_v2=False,do_signal_correction_noise_v3=False,
        flow_input_perturbation_mode='capped_accumulated_error',flow_input_perturbation_accumulation_power=1.3,
        ip_noise_amplitude_mode='uniform_energy',ip_noise_amplitude_spread=.75)
    monkeypatch.setattr(flow_training,'_sample_input_perturbation',lambda args,reference,**kw:torch.ones_like(reference))
    latents=torch.ones(4,2,4,4);sigmas=torch.tensor([1.,.65,.1,0.])
    torch.manual_seed(556)
    noise,noisy,*_=_noise_with_sigmas(a,_NoiseScheduler(),latents,pre_sampled_sigmas=sigmas)
    torch.manual_seed(556)
    target=torch.randn_like(latents);multipliers=amplitude.sample_multipliers(a,4)
    torch.testing.assert_close(noise,target)
    sigma=sigmas[:,None,None,None]
    expected=torch.minimum(.1*multipliers[:,None,None,None]*(1-sigma)**1.3,.5*sigma)
    torch.testing.assert_close(noisy,sigma*target+(1-sigma)*latents+expected)
    # Each example gets one shared scalar; the cap follows amplitude variation.
    for s,m,strength in zip(sigmas,multipliers,expected.flatten()):
        value=amplitude.realized_state_rms(a,float(s),.1*float(m))
        assert value==pytest.approx(float(strength),abs=1e-7)
    result=train_util.apply_input_perturbation(a,torch.zeros(4,2,4,4,dtype=torch.bfloat16),
                                             distribution_sigmas=sigmas)
    assert result.dtype==torch.bfloat16 and torch.isfinite(result).all()


def _noise_with_sigmas(args, *positional, **kwargs):
    args.flow_continuous_timesteps = True
    return train_util.get_noise_noisy_latents_and_timesteps(args, *positional, return_sigmas=True, **kwargs)
