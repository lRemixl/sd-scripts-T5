import argparse
import math
import unittest
from types import SimpleNamespace
from statistics import NormalDist
from unittest import mock

import torch

from library import train_util


def mixture_args(**overrides):
    values = {
        "flow_timestep_distribution": "logit_normal_uniform",
        "flow_logit_mean": -0.5,
        "flow_logit_std": 1.0,
        "flow_uniform_mix_ratio": 0.5,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


class FlowTimestepDistributionTests(unittest.TestCase):
    def test_logit_normal_uniform_is_a_supported_distribution(self):
        self.assertIn("logit_normal_uniform", train_util.FLOW_TIMESTEP_DISTRIBUTIONS)

    def test_mixture_selects_uniform_samples_per_batch_item(self):
        logit_quarter = math.log(0.25 / 0.75)
        logits = torch.full((4,), logit_quarter)
        mixture_selector = torch.tensor([0.1, 0.9, 0.4, 0.8])
        uniform_sigmas = torch.tensor([0.9, 0.8, 0.7, 0.6])

        with mock.patch.object(train_util.torch, "normal", return_value=logits), mock.patch.object(
            train_util.torch, "rand", side_effect=[mixture_selector, uniform_sigmas]
        ):
            sigmas = train_util.sample_flow_sigmas(mixture_args(), 4, torch.device("cpu"))

        torch.testing.assert_close(sigmas, torch.tensor([0.9, 0.25, 0.7, 0.25]))

    def test_zero_uniform_ratio_reduces_to_logit_normal(self):
        logit_quarter = math.log(0.25 / 0.75)
        logits = torch.full((3,), logit_quarter)
        with mock.patch.object(train_util.torch, "normal", return_value=logits), mock.patch.object(
            train_util.torch, "rand"
        ) as rand:
            sigmas = train_util.sample_flow_sigmas(
                mixture_args(flow_uniform_mix_ratio=0.0), 3, torch.device("cpu")
            )

        rand.assert_not_called()
        torch.testing.assert_close(sigmas, torch.full((3,), 0.25))

    def test_full_uniform_ratio_reduces_to_uniform(self):
        uniform_sigmas = torch.tensor([0.1, 0.5, 0.9])
        with mock.patch.object(train_util.torch, "rand", return_value=uniform_sigmas), mock.patch.object(
            train_util.torch, "normal"
        ) as normal:
            sigmas = train_util.sample_flow_sigmas(
                mixture_args(flow_uniform_mix_ratio=1.0), 3, torch.device("cpu")
            )

        normal.assert_not_called()
        torch.testing.assert_close(sigmas, uniform_sigmas)

    def test_uniform_ratio_must_be_a_finite_probability(self):
        for invalid_ratio in (-0.01, 1.01, float("nan"), float("inf")):
            with self.subTest(invalid_ratio=invalid_ratio), self.assertRaisesRegex(
                ValueError, "flow_uniform_mix_ratio"
            ):
                train_util.validate_flow_timestep_distribution_args(
                    mixture_args(flow_uniform_mix_ratio=invalid_ratio)
                )

    def test_description_reports_both_mixture_weights(self):
        description = train_util.describe_flow_timestep_distribution(
            mixture_args(flow_uniform_mix_ratio=0.4)
        )
        self.assertIn("uniform_ratio=0.4", description)
        self.assertIn("logit_normal_ratio=0.6", description)


class FlowCutoffRescaleTests(unittest.TestCase):
    def test_cli_defaults_and_description(self):
        parser = argparse.ArgumentParser()
        train_util.add_flow_custom_timestep_arguments(parser)
        defaults = parser.parse_args([])
        self.assertFalse(defaults.flow_cutoff_rescale)
        self.assertEqual(defaults.flow_cutoff_sigmas, 1.0)
        args = parser.parse_args(["--flow_cutoff_rescale", "--flow_cutoff_sigmas", "0.95"])
        description = train_util.describe_flow_timestep_distribution(mixture_args(**vars(args)))
        self.assertIn("sigma <= 0.95", description)
        self.assertIn("sigma_train = sigma / 0.95", description)
        self.assertIn("before shifting", description)

    def test_cutoff_must_be_finite_and_in_valid_range(self):
        for cutoff in (-0.1, 0.0, 1.01, float("nan"), float("inf")):
            with self.subTest(cutoff=cutoff), self.assertRaisesRegex(ValueError, "flow_cutoff_sigmas"):
                train_util.validate_flow_timestep_distribution_args(
                    mixture_args(flow_cutoff_rescale=True, flow_cutoff_sigmas=cutoff)
                )

    def test_disabled_or_unit_cutoff_preserves_samples_and_rng(self):
        for distribution in train_util.FLOW_TIMESTEP_DISTRIBUTIONS:
            with self.subTest(distribution=distribution), torch.random.fork_rng(devices=[]):
                args = mixture_args(flow_timestep_distribution=distribution)
                torch.manual_seed(31)
                expected = train_util.sample_flow_sigmas(args, 32, torch.device("cpu"))
                expected_state = torch.random.get_rng_state()
                for enabled, cutoff in ((False, 0.95), (True, 1.0)):
                    torch.manual_seed(31)
                    actual = train_util.sample_flow_sigmas(
                        mixture_args(**vars(args), flow_cutoff_rescale=enabled, flow_cutoff_sigmas=cutoff),
                        32, torch.device("cpu"),
                    )
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertTrue(torch.equal(torch.random.get_rng_state(), expected_state))

    def test_logit_normal_conditions_then_rescales_without_inversion(self):
        args = mixture_args(
            flow_timestep_distribution="logit_normal", flow_logit_mean=0.0,
            flow_cutoff_rescale=True, flow_cutoff_sigmas=0.5,
        )
        quantiles = [0.2, 0.5, 0.9]
        with mock.patch.object(train_util.torch, "rand", return_value=torch.tensor(quantiles)):
            actual = train_util.sample_flow_sigmas(args, 3, torch.device("cpu"))
        expected = torch.tensor([
            2.0 / (1.0 + math.exp(-NormalDist().inv_cdf(q * 0.5))) for q in quantiles
        ])
        torch.testing.assert_close(actual, expected)

    def test_rescaled_uniform_is_still_uniform(self):
        for distribution, ratio in (("uniform", 0.0), ("logit_normal_uniform", 1.0)):
            args = mixture_args(
                flow_timestep_distribution=distribution, flow_uniform_mix_ratio=ratio,
                flow_cutoff_rescale=True, flow_cutoff_sigmas=0.2,
            )
            draws = torch.tensor([0.0, 0.3, 0.9])
            with self.subTest(distribution=distribution), mock.patch.object(
                train_util.torch, "rand", return_value=draws
            ):
                torch.testing.assert_close(
                    train_util.sample_flow_sigmas(args, 3, torch.device("cpu")), draws
                )

    def test_conditional_cdf_matches_truncated_whole_mixture(self):
        # Independent analytic CDF verifies both component shapes and their
        # renormalized weights, including a fronted band fully above cutoff.
        configurations = [
            ("logit_normal", 0.95, 0.0, 0.8),
            ("logit_normal_uniform", 0.95, 0.01, 0.8),
            ("logit_normal_uniform", 0.4, 0.5, 0.8),
            ("logit_normal_fronted", 0.95, 0.4, 0.8),
            ("logit_normal_fronted", 0.5, 0.4, 0.8),
            ("logit_normal_fronted", 0.95, 1.0, 0.8),
        ]
        for distribution, cutoff, ratio, lower in configurations:
            args = mixture_args(
                flow_timestep_distribution=distribution, flow_logit_mean=1.09, flow_logit_std=0.95,
                flow_uniform_mix_ratio=ratio, flow_fronted_ratio=ratio,
                flow_fronted_min_sigma=lower, flow_fronted_power=2.0,
                flow_cutoff_rescale=True, flow_cutoff_sigmas=cutoff,
            )

            def cdf(x):
                base = NormalDist(1.09, 0.95).cdf(math.log(x / (1.0 - x)))
                if distribution == "logit_normal_uniform":
                    other = x
                elif distribution == "logit_normal_fronted":
                    other = 0.0 if x <= lower else 1.0 - ((1.0 - x) / (1.0 - lower)) ** 0.5
                else:
                    other = 0.0
                return (1.0 - ratio) * base + ratio * other

            with self.subTest(distribution=distribution, cutoff=cutoff, ratio=ratio), torch.random.fork_rng(devices=[]):
                torch.manual_seed(562)
                sigmas = train_util.sample_flow_sigmas(args, 100000, torch.device("cpu"))
                self.assertTrue(torch.isfinite(sigmas).all())
                self.assertTrue(((sigmas >= 0.0) & (sigmas <= 1.0)).all())
                self.assertEqual(int((sigmas == 1.0).sum()), 0)
                for x in (0.25, 0.5, 0.85, 0.95, 0.99):
                    self.assertAlmostEqual(float((sigmas <= x).float().mean()), cdf(x * cutoff) / cdf(cutoff), delta=0.005)
                if distribution == "logit_normal_uniform" and ratio == 0.01:
                    self.assertGreater(float(sigmas.mean()), 0.7)
                    self.assertGreater(float((sigmas > 0.5).float().mean()), 0.85)

    def test_empty_fronted_support_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "flow_cutoff_sigmas"):
            train_util.sample_flow_sigmas(mixture_args(
                flow_timestep_distribution="logit_normal_fronted", flow_fronted_ratio=1.0,
                flow_fronted_min_sigma=0.99, flow_cutoff_rescale=True, flow_cutoff_sigmas=0.95,
            ), 8, torch.device("cpu"))

    def test_negligible_logit_tail_fails_instead_of_hanging_or_returning_wrong_values(self):
        for mean in (14.0, 1000.0):
            with self.subTest(mean=mean), self.assertRaisesRegex(ValueError, "flow_cutoff_sigmas"):
                train_util.sample_flow_sigmas(mixture_args(
                    flow_timestep_distribution="logit_normal", flow_logit_mean=mean,
                    flow_cutoff_rescale=True, flow_cutoff_sigmas=0.5,
                ), 8, torch.device("cpu"))


class FlowCustomTimestepBandTests(unittest.TestCase):
    def test_cli_accepts_multiple_bands(self):
        parser = argparse.ArgumentParser()
        train_util.add_flow_custom_timestep_arguments(parser)
        args = parser.parse_args([
            "--flow_custom_timestep_bands", "0.95:1:0.2:2", "0:0.05:0.1", "1:1:0.05",
        ])
        self.assertEqual(train_util.get_flow_custom_timestep_bands(args), [
            (0.95, 1.0, 0.2, 2.0), (0.0, 0.05, 0.1, 1.0), (1.0, 1.0, 0.05, 1.0),
        ])

    def test_toml_style_string_is_accepted(self):
        args = mixture_args(flow_custom_timestep_bands="0:0:0.1 1:1:0.2")
        self.assertEqual(train_util.get_flow_custom_timestep_bands(args), [
            (0.0, 0.0, 0.1, 1.0), (1.0, 1.0, 0.2, 1.0),
        ])

    def test_missing_or_zero_ratios_leave_values_and_rng_unchanged(self):
        sigmas = torch.tensor([0.1, 0.5, 0.9])
        for bands in (None, [], ["0.95:1:0"]):
            with self.subTest(bands=bands), mock.patch.object(train_util.torch, "rand") as rand:
                result = train_util.add_flow_custom_timestep_samples(
                    sigmas, mixture_args(flow_custom_timestep_bands=bands)
                )
                self.assertIs(result, sigmas)
                rand.assert_not_called()

    def test_overlapping_bands_have_independent_shares_and_keep_base_remainder(self):
        args = mixture_args(flow_custom_timestep_bands=["0.8:1:0.2", "0.9:1:0.3"])
        selector = torch.tensor([0.1, 0.2, 0.49, 0.5, 0.9])
        with mock.patch.object(train_util.torch, "rand", side_effect=[
            selector, torch.full((5,), 0.75), torch.full((5,), 0.25),
        ]):
            sigmas = train_util.add_flow_custom_timestep_samples(torch.full((5,), 0.4), args)
        torch.testing.assert_close(sigmas, torch.tensor([0.85, 0.975, 0.975, 0.4, 0.4]))

    def test_shape_controls_both_ends_of_a_band(self):
        for power, expected in ((1, 0.95), (2, 0.975), (0.5, 1 - 0.1 * math.sqrt(0.5))):
            args = mixture_args(flow_custom_timestep_bands=[f"0.9:1:1:{power}"])
            with self.subTest(power=power), mock.patch.object(
                train_util.torch, "rand", return_value=torch.tensor([0.5])
            ):
                sigmas = train_util.add_flow_custom_timestep_samples(torch.tensor([0.2]), args)
                torch.testing.assert_close(sigmas, torch.tensor([expected]))

    def test_zero_width_bands_produce_exact_endpoints(self):
        args = mixture_args(flow_custom_timestep_bands=["0:0:0.25", "1:1:0.75"])
        with mock.patch.object(train_util.torch, "rand", return_value=torch.tensor([0.1, 0.4, 0.9])):
            sigmas = train_util.add_flow_custom_timestep_samples(torch.full((3,), 0.5), args)
        self.assertTrue(torch.equal(sigmas, torch.tensor([0.0, 1.0, 1.0])))
        self.assertTrue(torch.equal(
            train_util.flow_sigmas_to_timesteps(sigmas, 1000), torch.tensor([0.0, 1000.0, 1000.0])
        ))

    def test_empirical_mixture_shares_and_full_noise_composition(self):
        args = mixture_args(
            flow_custom_timestep_bands=["0:0.05:0.1", "0.95:0.99:0.2:2"],
            flow_full_noise_ratio=0.05,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(314159)
            sigmas = train_util.add_flow_custom_timestep_samples(torch.full((100000,), 0.5), args)
            sigmas = train_util.add_flow_full_noise_samples(sigmas, args, 1000)
        for mask, probability in (
            (sigmas <= 0.05, 0.095),
            ((sigmas >= 0.95) & (sigmas <= 0.99), 0.19),
            (sigmas == 0.5, 0.665),
            (sigmas == 1.0, 0.05),
        ):
            self.assertAlmostEqual(float(mask.float().mean()), probability, delta=0.005)
        high_sigmas = sigmas[(sigmas >= 0.95) & (sigmas <= 0.99)]
        self.assertAlmostEqual(float(high_sigmas.mean()), 0.99 - 0.04 / 3, delta=0.001)

    def test_invalid_bands_are_rejected_during_distribution_validation(self):
        invalid = [
            ["0.9:1"], ["0:1:0.1:2:3"], ["bad"], ["0:1:bad"],
            ["-0.1:1:0.2"], ["0:1.1:0.2"], ["0.9:0.1:0.2"],
            ["0:1:-0.1"], ["0:1:1.1"], ["0:1:0.1:0"], ["0:1:0.1:-2"],
            ["nan:1:0.1"], ["0:inf:0.1"], ["0:1:nan"], ["0:1:0.1:inf"],
            ["0:0.1:0.6", "0.9:1:0.5"],
        ]
        for bands in invalid:
            with self.subTest(bands=bands), self.assertRaisesRegex(ValueError, "flow_custom_timestep_bands"):
                train_util.validate_flow_timestep_distribution_args(mixture_args(flow_custom_timestep_bands=bands))

    def test_description_reports_bands_and_base_remainder(self):
        description = train_util.describe_flow_timestep_distribution(
            mixture_args(flow_custom_timestep_bands=["0.95:1:0.2:2", "0:0.05:0.1"])
        )
        self.assertIn("after shifting", description)
        self.assertIn("[0.95, 1]: ratio=0.2, power=2", description)
        self.assertIn("Remaining base ratio=0.7", description)
        self.assertIn("before exact full-noise", description)


class FlowCustomTimestepSmoothingTests(unittest.TestCase):
    def test_cli_and_description_report_smoothing(self):
        parser = argparse.ArgumentParser()
        train_util.add_flow_custom_timestep_arguments(parser)
        args = parser.parse_args([
            "--flow_custom_timestep_bands", "0.95:1:0.05:1",
            "--flow_custom_timestep_smoothing", "0.2",
        ])
        self.assertEqual(train_util.get_flow_custom_timestep_smoothing(args), 0.2)
        description = train_util.describe_flow_timestep_distribution(
            mixture_args(**vars(args))
        )
        self.assertIn("smoothing fraction=0.2", description)

    def test_invalid_smoothing_is_rejected_at_startup(self):
        for smoothing in (-0.1, 0.5001, float("nan"), float("inf")):
            with self.subTest(smoothing=smoothing), self.assertRaisesRegex(
                ValueError, "flow_custom_timestep_smoothing"
            ):
                train_util.validate_flow_timestep_distribution_args(
                    mixture_args(flow_custom_timestep_smoothing=smoothing)
                )

    def test_zero_smoothing_preserves_legacy_values_and_random_stream(self):
        args = mixture_args(flow_custom_timestep_bands=["0.95:1:0.2:2", "0:0.1:0.1"])
        base = torch.full((100,), 0.5)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            expected = train_util.add_flow_custom_timestep_samples(base, args)
            expected_state = torch.random.get_rng_state()
            torch.manual_seed(123)
            args.flow_custom_timestep_smoothing = 0.0
            result = train_util.add_flow_custom_timestep_samples(base, args)
            self.assertTrue(torch.equal(result, expected))
            self.assertTrue(torch.equal(torch.random.get_rng_state(), expected_state))

    def test_only_interior_boundaries_are_randomized(self):
        # Selector=0.5, quantile=0.5, both triangular-offset uniforms=0.5.
        cases = [
            ("0.9:1:1", 0.955, 4),
            ("0:0.1:1", 0.045, 4),
            ("0.4:0.6:1:2", 0.54, 6),
            ("0:1:1", 0.5, 2),
        ]
        for band, expected, random_calls in cases:
            with self.subTest(band=band), mock.patch.object(
                train_util.torch, "rand", return_value=torch.tensor([0.5])
            ) as rand:
                sigmas = train_util.add_flow_custom_timestep_samples(
                    torch.tensor([0.2]), mixture_args(
                        flow_custom_timestep_bands=[band], flow_custom_timestep_smoothing=0.2
                    )
                )
                torch.testing.assert_close(sigmas, torch.tensor([expected]))
                self.assertEqual(rand.call_count, random_calls)

    def test_smoothing_preserves_exact_atoms(self):
        with mock.patch.object(train_util.torch, "rand", return_value=torch.tensor([0.1, 0.4, 0.9])) as rand:
            sigmas = train_util.add_flow_custom_timestep_samples(
                torch.full((3,), 0.5), mixture_args(
                    flow_custom_timestep_bands=["0:0:0.2", "0.7:0.7:0.3", "1:1:0.5"],
                    flow_custom_timestep_smoothing=0.5,
                )
            )
        self.assertEqual(rand.call_count, 1)
        torch.testing.assert_close(sigmas, torch.tensor([0.0, 0.7, 1.0]))

    def test_smoothing_retains_band_shares_and_bounds(self):
        args = mixture_args(
            flow_custom_timestep_bands=["0:0.05:0.1:0.5", "0.4:0.6:0.2:8", "0.95:1:0.05:2"],
            flow_custom_timestep_smoothing=0.5,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(8675309)
            sigmas = train_util.add_flow_custom_timestep_samples(torch.full((100000,), 0.2), args)
        for mask, probability in (
            ((sigmas >= 0) & (sigmas <= 0.05), 0.1),
            ((sigmas >= 0.4) & (sigmas <= 0.6), 0.2),
            ((sigmas >= 0.95) & (sigmas <= 1), 0.05),
            (sigmas == 0.2, 0.65),
        ):
            self.assertAlmostEqual(float(mask.float().mean()), probability, delta=0.005)

    def test_sampled_cdf_matches_smooth_boundary_law_for_multiple_powers(self):
        # Integrate the conditional power-band CDF over the triangular lower
        # edge offset. Checking near the edge catches the old density jump.
        offsets = torch.linspace(0, 1, 20001, dtype=torch.float64)
        offset_density = 4 * torch.minimum(offsets, 1 - offsets)
        for power in (0.5, 1.0, 2.0, 8.0):
            args = mixture_args(
                flow_custom_timestep_bands=[f"0.5:1:1:{power}"],
                flow_custom_timestep_smoothing=0.2,
            )
            with self.subTest(power=power), torch.random.fork_rng(devices=[]):
                torch.manual_seed(271828)
                sigmas = train_util.add_flow_custom_timestep_samples(torch.zeros(100000), args)
                normalized = (sigmas - 0.5) / 0.5
                for x in (0.02, 0.05, 0.1, 0.2, 0.5, 0.9):
                    conditional_cdf = (1 - ((1 - x) / (1 - 0.2 * offsets)).pow(1 / power)).clamp(0, 1)
                    expected = float(torch.trapezoid(conditional_cdf * offset_density, offsets))
                    actual = float((normalized <= x).float().mean())
                    self.assertAlmostEqual(actual, expected, delta=0.005)


if __name__ == "__main__":
    unittest.main()


def _noise_with_sigmas(args, *positional, **kwargs):
    args.flow_continuous_timesteps = True
    return train_util.get_noise_noisy_latents_and_timesteps(args, *positional, return_sigmas=True, **kwargs)
