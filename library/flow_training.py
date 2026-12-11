"""Rectified-flow sampling and input-only perturbation utilities."""
import argparse
import math
import logging
from typing import Optional, List, Tuple
import torch
import torch.nn.functional as F
logger = logging.getLogger(__name__)
FLOW_TIMESTEP_DISTRIBUTIONS = ("logit_normal", "uniform", "logit_normal_uniform", "logit_normal_fronted")
INPUT_PERTURBATION_DISTRIBUTIONS = ("gaussian", "uniform", "multiscale_gaussian", "localized_multiscale_gaussian")


def add_flow_custom_timestep_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument('--flow_cutoff_rescale', action='store_true', help='truncate the base RF sigma distribution at flow_cutoff_sigmas and rescale the retained distribution to [0, 1], before timestep shifting')
    parser.add_argument('--flow_cutoff_sigmas', type=float, default=1.0, metavar='SIGMA', help='upper sigma cutoff in (0, 1] for flow_cutoff_rescale (default: 1, unchanged)')
    parser.add_argument('--flow_custom_timestep_bands', type=str, nargs='+', default=None, metavar='MIN:MAX:RATIO[:POWER]', help='custom RF sigma bands mixed into any base distribution after timestep shifting; each entry is MIN:MAX:RATIO[:POWER], with bounds in [0, 1] and total ratios <= 1. POWER defaults to 1 (uniform), >1 favors MAX, <1 favors MIN. MIN=MAX reserves an exact sigma. Ratios apply before flow_full_noise_ratio injection')
    parser.add_argument('--flow_custom_timestep_smoothing', type=float, default=0.0, metavar='FRACTION', help="smooth custom-band density into the base distribution at interior boundaries; transition width as a fraction of each band's width, in [0, 0.5] (default: 0, disabled). For 0.95:1 and fraction 0.2, the lower transition spans 0.95 to 0.96. Sigma=0/1 boundaries and exact-sigma bands are not tapered; mixture ratios are preserved")

def get_flow_custom_timestep_smoothing(args: argparse.Namespace) -> float:
    smoothing = float(getattr(args, 'flow_custom_timestep_smoothing', 0.0))
    if not math.isfinite(smoothing) or not 0.0 <= smoothing <= 0.5:
        raise ValueError('`--flow_custom_timestep_smoothing` must be finite and in [0, 0.5].')
    return smoothing

def get_flow_custom_timestep_bands(args: argparse.Namespace) -> List[Tuple[float, float, float, float]]:
    """Resolve custom bands as (min_sigma, max_sigma, mixture_ratio, power)."""
    entries = getattr(args, 'flow_custom_timestep_bands', None)
    if entries is None:
        return []
    if isinstance(entries, str):
        entries = entries.split()
    bands = []
    for entry in entries:
        try:
            fields = str(entry).split(':')
            if len(fields) not in (3, 4):
                raise ValueError('expected three or four fields')
            (lower, upper, ratio) = map(float, fields[:3])
            power = float(fields[3]) if len(fields) == 4 else 1.0
            if not all((math.isfinite(value) for value in (lower, upper, ratio, power))):
                raise ValueError('values must be finite')
            if not 0.0 <= lower <= upper <= 1.0:
                raise ValueError('bounds must satisfy 0 <= MIN <= MAX <= 1')
            if not 0.0 <= ratio <= 1.0:
                raise ValueError('RATIO must be in [0, 1]')
            if power <= 0.0:
                raise ValueError('POWER must be positive')
        except (ValueError, TypeError) as exc:
            raise ValueError(f'Invalid --flow_custom_timestep_bands entry {entry!r}: {exc}. Use MIN:MAX:RATIO[:POWER].') from exc
        bands.append((lower, upper, ratio, power))
    if math.fsum((band[2] for band in bands)) > 1.0:
        raise ValueError('`--flow_custom_timestep_bands` ratios must sum to at most 1.')
    return bands

def validate_flow_timestep_distribution_args(args: argparse.Namespace) -> None:
    distribution = getattr(args, 'flow_timestep_distribution', 'logit_normal')
    if distribution not in FLOW_TIMESTEP_DISTRIBUTIONS:
        raise ValueError(f'Unknown Rectified Flow timestep distribution: {distribution}')
    get_flow_custom_timestep_bands(args)
    get_flow_custom_timestep_smoothing(args)
    cutoff = float(getattr(args, 'flow_cutoff_sigmas', 1.0))
    if not math.isfinite(cutoff) or not 0.0 < cutoff <= 1.0:
        raise ValueError('`--flow_cutoff_sigmas` must be finite and in (0, 1].')
    if distribution in ('logit_normal', 'logit_normal_fronted', 'logit_normal_uniform'):
        logit_mean = float(getattr(args, 'flow_logit_mean', 0.0))
        logit_std = float(getattr(args, 'flow_logit_std', 1.0))
        if not math.isfinite(logit_mean):
            raise ValueError('`--flow_logit_mean` must be finite.')
        if not math.isfinite(logit_std) or logit_std <= 0:
            raise ValueError('`--flow_logit_std` must be positive.')
    if distribution == 'logit_normal_uniform':
        uniform_mix_ratio = float(getattr(args, 'flow_uniform_mix_ratio', 0.5))
        if not math.isfinite(uniform_mix_ratio) or not 0.0 <= uniform_mix_ratio <= 1.0:
            raise ValueError('`--flow_uniform_mix_ratio` must be in [0, 1].')
    if distribution == 'logit_normal_fronted':
        fronted_ratio = float(getattr(args, 'flow_fronted_ratio', 0.2))
        fronted_min_sigma = float(getattr(args, 'flow_fronted_min_sigma', 0.995))
        fronted_power = float(getattr(args, 'flow_fronted_power', 2.0))
        if not math.isfinite(fronted_ratio) or not 0.0 <= fronted_ratio <= 1.0:
            raise ValueError('`--flow_fronted_ratio` must be in [0, 1].')
        if not math.isfinite(fronted_min_sigma) or not 0.0 <= fronted_min_sigma <= 1.0:
            raise ValueError('`--flow_fronted_min_sigma` must be in [0, 1].')
        if not math.isfinite(fronted_power) or fronted_power <= 0:
            raise ValueError('`--flow_fronted_power` must be positive.')
    full_noise_ratio = getattr(args, 'flow_full_noise_ratio', None)
    if full_noise_ratio is not None:
        full_noise_ratio = float(full_noise_ratio)
        if not math.isfinite(full_noise_ratio) or not 0.0 <= full_noise_ratio <= 1.0:
            raise ValueError('`--flow_full_noise_ratio` must be in [0, 1], or omitted for automatic 1/N sampling.')

def describe_flow_timestep_distribution(args: argparse.Namespace) -> str:
    validate_flow_timestep_distribution_args(args)
    distribution = getattr(args, 'flow_timestep_distribution', 'logit_normal')
    if distribution == 'logit_normal':
        description = f'Rectified Flow timesteps sampled from logit-normal distribution with mean={args.flow_logit_mean}, std={args.flow_logit_std}.'
    elif distribution == 'logit_normal_fronted':
        description = f"Rectified Flow timesteps sampled from fronted logit-normal distribution with mean={args.flow_logit_mean}, std={args.flow_logit_std}, fronted_ratio={getattr(args, 'flow_fronted_ratio', 0.2)}, fronted_min_sigma={getattr(args, 'flow_fronted_min_sigma', 0.995)}, fronted_power={getattr(args, 'flow_fronted_power', 2.0)}."
    elif distribution == 'logit_normal_uniform':
        uniform_mix_ratio = float(getattr(args, 'flow_uniform_mix_ratio', 0.5))
        description = f'Rectified Flow timesteps sampled from a logit-normal/uniform mixture with mean={args.flow_logit_mean}, std={args.flow_logit_std}, uniform_ratio={uniform_mix_ratio}, logit_normal_ratio={1.0 - uniform_mix_ratio}.'
    elif distribution == 'uniform':
        description = 'Rectified Flow timesteps sampled uniformly in [0, 1].'
    else:
        raise ValueError(f'Unknown Rectified Flow timestep distribution: {distribution}')
    if getattr(args, 'flow_cutoff_rescale', False):
        cutoff = float(getattr(args, 'flow_cutoff_sigmas', 1.0))
        description += f' Cutoff/rescale before shifting: condition the base mixture on sigma <= {cutoff:g}, then sigma_train = sigma / {cutoff:g} (no inversion).'
    full_noise_ratio = getattr(args, 'flow_full_noise_ratio', None)
    endpoint_description = 'automatic 1/num_train_timesteps' if full_noise_ratio is None else f'{float(full_noise_ratio):g}'
    bands = get_flow_custom_timestep_bands(args)
    if bands:
        band_descriptions = '; '.join((f'[{lower:g}, {upper:g}]: ratio={ratio:g}, power={power:g}' for (lower, upper, ratio, power) in bands))
        description += f' Custom sigma bands after shifting: {band_descriptions}. Remaining base ratio={1.0 - math.fsum((band[2] for band in bands)):g}. Interior boundary smoothing fraction={get_flow_custom_timestep_smoothing(args):g}. Band/base ratios apply before exact full-noise endpoint injection.'
    return description + f' Exact sigma=1 endpoint injection probability: {endpoint_description}.'

def sample_flow_sigmas(args: argparse.Namespace, batch_size: int, device: torch.device) -> torch.Tensor:
    validate_flow_timestep_distribution_args(args)
    cutoff = float(getattr(args, 'flow_cutoff_sigmas', 1.0))
    if getattr(args, 'flow_cutoff_rescale', False) and cutoff < 1.0:
        return _sample_cutoff_flow_sigmas(args, batch_size, device, cutoff)
    distribution = getattr(args, 'flow_timestep_distribution', 'logit_normal')
    if distribution in ('logit_normal', 'logit_normal_fronted', 'logit_normal_uniform'):
        uniform_mix_ratio = None
        if distribution == 'logit_normal_uniform':
            uniform_mix_ratio = float(getattr(args, 'flow_uniform_mix_ratio', 0.5))
            if uniform_mix_ratio >= 1.0:
                return torch.rand((batch_size,), device=device)
        logits = torch.normal(mean=getattr(args, 'flow_logit_mean', 0.0), std=getattr(args, 'flow_logit_std', 1.0), size=(batch_size,), device=device)
        sigmas = torch.sigmoid(logits)
        if distribution == 'logit_normal_fronted':
            fronted_ratio = float(getattr(args, 'flow_fronted_ratio', 0.2))
            if fronted_ratio > 0.0:
                fronted_min_sigma = float(getattr(args, 'flow_fronted_min_sigma', 0.995))
                fronted_power = float(getattr(args, 'flow_fronted_power', 2.0))
                fronted_u = torch.rand((batch_size,), device=device)
                fronted_sigmas = 1.0 - (1.0 - fronted_min_sigma) * torch.pow(fronted_u, fronted_power)
                fronted_mask = torch.rand((batch_size,), device=device) < fronted_ratio
                sigmas = torch.where(fronted_mask, fronted_sigmas, sigmas)
        if distribution == 'logit_normal_uniform':
            assert uniform_mix_ratio is not None
            if uniform_mix_ratio > 0.0:
                uniform_mask = torch.rand((batch_size,), device=device) < uniform_mix_ratio
                uniform_sigmas = torch.rand((batch_size,), device=device)
                sigmas = torch.where(uniform_mask, uniform_sigmas, sigmas)
        return sigmas
    if distribution == 'uniform':
        return torch.rand((batch_size,), device=device)
    raise ValueError(f'Unknown flow_timestep_distribution: {distribution}')

def _sample_cutoff_flow_sigmas(args: argparse.Namespace, batch_size: int, device: torch.device, cutoff: float) -> torch.Tensor:
    """Sample sigma | sigma <= cutoff, then divide by cutoff, without rejection.

    Component probabilities are weighted by their retained probability mass.
    Conditioning each component while keeping its original weight would change
    the requested truncated mixture. No samples are clipped onto the cutoff.
    """
    distribution = getattr(args, 'flow_timestep_distribution', 'logit_normal')
    if distribution == 'uniform':
        return torch.rand((batch_size,), device=device)
    mean = float(getattr(args, 'flow_logit_mean', 0.0))
    std = float(getattr(args, 'flow_logit_std', 1.0))
    if distribution == 'logit_normal_uniform':
        mix_ratio = float(getattr(args, 'flow_uniform_mix_ratio', 0.5))
        component_mass = cutoff
    elif distribution == 'logit_normal_fronted':
        mix_ratio = float(getattr(args, 'flow_fronted_ratio', 0.2))
        lower = float(getattr(args, 'flow_fronted_min_sigma', 0.995))
        power = float(getattr(args, 'flow_fronted_power', 2.0))
        minimum_u = ((1.0 - cutoff) / (1.0 - lower)) ** (1.0 / power) if lower < cutoff else 1.0
        component_mass = 1.0 - minimum_u
    else:
        mix_ratio = 0.0
        component_mass = 0.0
    upper_z = (math.log(cutoff) - math.log1p(-cutoff) - mean) / std
    normal_cdf = 0.5 * math.erfc(-upper_z / math.sqrt(2.0))
    logit_mass = (1.0 - mix_ratio) * normal_cdf
    other_mass = mix_ratio * component_mass
    total_mass = logit_mass + other_mass
    if total_mass <= 0.0:
        raise ValueError('--flow_cutoff_sigmas retains no numerically representable probability mass; increase the cutoff or adjust the base distribution.')
    if logit_mass > 0.0:
        if normal_cdf < torch.finfo(torch.float32).tiny:
            raise ValueError('--flow_cutoff_sigmas retains too little logit-normal mass for float32 sampling; increase the cutoff or adjust flow_logit_mean/flow_logit_std.')
        quantiles = torch.rand((batch_size,), device=device) * normal_cdf
        z = torch.special.ndtri(quantiles.clamp_min(torch.finfo(quantiles.dtype).tiny))
        sigmas = torch.sigmoid(mean + std * z) / cutoff
    else:
        sigmas = torch.zeros((batch_size,), device=device)
    if other_mass > 0.0:
        component_u = torch.rand((batch_size,), device=device)
        if distribution == 'logit_normal_uniform':
            component_sigmas = component_u
        else:
            u = minimum_u + (1.0 - minimum_u) * component_u
            component_sigmas = (1.0 - (1.0 - lower) * u.pow(power)) / cutoff
        if logit_mass == 0.0:
            sigmas = component_sigmas
        else:
            selector = torch.rand((batch_size,), device=device) < other_mass / total_mass
            sigmas = torch.where(selector, component_sigmas, sigmas)
    return sigmas.clamp(0.0, 1.0)

def add_flow_custom_timestep_samples(sigmas: torch.Tensor, args: argparse.Namespace) -> torch.Tensor:
    """Mix custom bands into final, already shifted sigmas, before endpoint injection.

    One categorical draw per example selects a band or retains the base sample.
    Disjoint selector intervals preserve each requested ratio even when sigma
    bands overlap. A zero-width band creates probability mass at an exact sigma.

    Smoothing randomizes each interior boundary inward by a triangular offset
    over ``smoothing * band_width`` before drawing from the power-shaped band.
    This makes the added density and its first derivative vanish at interior
    support edges, including for power > 1. No rejection loop or change to the
    mixture probabilities is needed. Physical sigma=0/1 boundaries stay fixed.
    """
    bands = [band for band in get_flow_custom_timestep_bands(args) if band[2] > 0.0]
    smoothing = get_flow_custom_timestep_smoothing(args)
    if not bands or sigmas.numel() == 0:
        return sigmas
    sigma_values = sigmas.to(dtype=torch.float32)
    selector = torch.rand(sigma_values.shape, device=sigma_values.device)
    cumulative_ratio = 0.0
    for (lower, upper, ratio, power) in bands:
        next_ratio = math.fsum((cumulative_ratio, ratio))
        mask = (selector >= cumulative_ratio) & (selector < next_ratio)
        if lower == upper:
            custom_sigmas = torch.full_like(sigma_values, lower)
        else:
            u = torch.rand(sigma_values.shape, device=sigma_values.device)
            (sample_lower, sample_upper) = (lower, upper)
            if smoothing > 0.0:
                transition_width = (upper - lower) * smoothing
                if lower > 0.0:
                    lower_offset = 0.5 * (torch.rand(sigma_values.shape, device=sigma_values.device) + torch.rand(sigma_values.shape, device=sigma_values.device))
                    sample_lower = lower + transition_width * lower_offset
                if upper < 1.0:
                    upper_offset = 0.5 * (torch.rand(sigma_values.shape, device=sigma_values.device) + torch.rand(sigma_values.shape, device=sigma_values.device))
                    sample_upper = upper - transition_width * upper_offset
            custom_sigmas = sample_upper - (sample_upper - sample_lower) * u.pow(power)
            custom_sigmas = custom_sigmas.clamp(min=lower, max=upper)
        sigma_values = torch.where(mask, custom_sigmas, sigma_values)
        cumulative_ratio = next_ratio
    return sigma_values

def get_flow_full_noise_ratio(args: argparse.Namespace, num_train_timesteps: int) -> float:
    """Return the probability mass reserved for the exact pure-noise endpoint."""
    timestep_count = int(num_train_timesteps)
    if timestep_count <= 0:
        raise ValueError('num_train_timesteps must be positive.')
    configured_ratio = getattr(args, 'flow_full_noise_ratio', 0.0)
    ratio = 0.0 if configured_ratio is None else float(configured_ratio)
    if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
        raise ValueError('`--flow_full_noise_ratio` must be in [0, 1], or omitted for automatic 1/N sampling.')
    return ratio

def add_flow_full_noise_samples(sigmas: torch.Tensor, args: argparse.Namespace, num_train_timesteps: int) -> torch.Tensor:
    """Replace a small fraction of RF samples with the exact ``sigma=1`` endpoint.

    Continuous uniform and logit-normal variables have no useful probability
    mass at exactly one. Reserving one scheduler bin by default exposes the
    model to the same pure-noise endpoint from which inference starts.
    """
    sigma_values = torch.as_tensor(sigmas, device=sigmas.device if isinstance(sigmas, torch.Tensor) else None, dtype=torch.float32)
    ratio = get_flow_full_noise_ratio(args, num_train_timesteps)
    if ratio == 0.0 or sigma_values.numel() == 0:
        return sigma_values
    if ratio == 1.0:
        return torch.ones_like(sigma_values)
    endpoint_mask = torch.rand(sigma_values.shape, device=sigma_values.device) < ratio
    return torch.where(endpoint_mask, torch.ones_like(sigma_values), sigma_values)

def _validated_flow_sigmas(sigmas: torch.Tensor, *, name: str='sigmas') -> torch.Tensor:
    sigma_values = torch.as_tensor(sigmas, device=sigmas.device if isinstance(sigmas, torch.Tensor) else None, dtype=torch.float32)
    if not torch.isfinite(sigma_values).all():
        raise ValueError(f'{name} must contain only finite values.')
    if ((sigma_values < 0.0) | (sigma_values > 1.0)).any():
        sigma_min = float(sigma_values.min().detach().cpu())
        sigma_max = float(sigma_values.max().detach().cpu())
        raise ValueError(f'{name} must be in [0, 1]; got range [{sigma_min}, {sigma_max}].')
    return sigma_values

def shift_flow_sigmas(sigmas: torch.Tensor, ratios: torch.Tensor) -> torch.Tensor:
    """Apply the discrete-flow time shift while retaining the exact shifted sigma."""
    sigma_values = _validated_flow_sigmas(sigmas)
    ratio_values = torch.as_tensor(ratios, device=sigma_values.device, dtype=torch.float32)
    if not torch.isfinite(ratio_values).all() or (ratio_values <= 0.0).any():
        raise ValueError('Rectified Flow shift ratios must be finite and positive.')
    return ratio_values * sigma_values / (1.0 + (ratio_values - 1.0) * sigma_values)

def flow_sigmas_to_timesteps(sigmas: torch.Tensor, num_train_timesteps: int) -> torch.Tensor:
    """Map RF sigma to the SDXL U-Net's continuous timestep convention.

    SDXL's sinusoidal timestep embedding supports fractional values.  Keeping
    this mapping continuous guarantees that ``t / num_train_timesteps`` is the
    same sigma used to construct ``x_t``; flooring to an integer would make the
    model condition differ from the actual noising level.
    """
    timestep_count = int(num_train_timesteps)
    if timestep_count <= 0:
        raise ValueError('num_train_timesteps must be positive.')
    sigma_values = _validated_flow_sigmas(sigmas)
    return sigma_values * float(timestep_count)

def get_flow_huber_c(args, sigmas: torch.Tensor, device: torch.device) -> Optional[torch.Tensor]:
    """Compute a Huber threshold from the exact RF sigma, without a DDPM lookup."""
    if args.loss_type == 'l2':
        return None
    if args.loss_type not in ('huber', 'smooth_l1'):
        raise NotImplementedError(f'Unknown loss type {args.loss_type}')
    sigma_values = torch.as_tensor(sigmas, device=device, dtype=torch.float32)
    huber_c = float(args.huber_c)
    if args.huber_schedule == 'exponential':
        return torch.pow(torch.full_like(sigma_values, huber_c), sigma_values)
    if args.huber_schedule == 'snr':
        return (1.0 - huber_c) * (1.0 - sigma_values).square() + huber_c
    if args.huber_schedule == 'constant':
        return torch.full_like(sigma_values, huber_c)
    raise NotImplementedError(f'Unknown Huber loss schedule {args.huber_schedule}!')

def get_input_perturbation_distribution_mix(args: argparse.Namespace) -> List[Tuple[str, float]]:
    """Resolve per-example perturbation distribution probabilities.

    Explicit entries consume probability mass and any remainder is assigned to
    ``ip_noise_distribution``. This makes, for example,
    ``localized_multiscale_gaussian:0.25`` mean exactly 25% localized noise and
    75% of the configured base distribution.
    """
    base_distribution = getattr(args, 'ip_noise_distribution', 'gaussian')
    if base_distribution not in INPUT_PERTURBATION_DISTRIBUTIONS:
        raise ValueError(f'Unknown input perturbation distribution: {base_distribution!r}.')
    mix_spec = getattr(args, 'ip_noise_distribution_mix', None)
    if mix_spec is None or not str(mix_spec).strip():
        return [(base_distribution, 1.0)]
    probabilities: Dict[str, float] = {}
    order: List[str] = []
    explicit_total = 0.0
    for raw_entry in str(mix_spec).split(','):
        entry = raw_entry.strip()
        if not entry:
            raise ValueError('`--ip_noise_distribution_mix` contains an empty entry.')
        separator = ':' if ':' in entry else '=' if '=' in entry else None
        if separator is None:
            raise ValueError(f'Each `--ip_noise_distribution_mix` entry must use distribution:probability, got {entry!r}.')
        (distribution, probability_text) = (part.strip() for part in entry.split(separator, 1))
        if distribution not in INPUT_PERTURBATION_DISTRIBUTIONS:
            raise ValueError(f"Unknown distribution {distribution!r} in `--ip_noise_distribution_mix`; choose from {', '.join(INPUT_PERTURBATION_DISTRIBUTIONS)}.")
        try:
            probability = float(probability_text)
        except ValueError as exc:
            raise ValueError(f'Invalid probability {probability_text!r} for distribution {distribution!r}.') from exc
        if not math.isfinite(probability) or probability < 0.0 or probability > 1.0:
            raise ValueError('Probabilities in `--ip_noise_distribution_mix` must be finite and in [0, 1].')
        if distribution not in probabilities:
            order.append(distribution)
            probabilities[distribution] = 0.0
        probabilities[distribution] += probability
        explicit_total += probability
    tolerance = 1e-07
    if explicit_total > 1.0 + tolerance:
        raise ValueError(f'Probabilities in `--ip_noise_distribution_mix` sum to {explicit_total:g}, which is greater than 1.')
    remainder = max(0.0, 1.0 - explicit_total)
    if remainder > 0.0:
        if base_distribution not in probabilities:
            order.append(base_distribution)
            probabilities[base_distribution] = 0.0
        probabilities[base_distribution] += remainder
    resolved = [(name, probabilities[name]) for name in order if probabilities[name] > 0.0]
    if not resolved:
        return [(base_distribution, 1.0)]
    resolved_total = sum((probability for (_, probability) in resolved))
    return [(name, probability / resolved_total) for (name, probability) in resolved]

def describe_input_perturbation_distribution(args: argparse.Namespace) -> str:
    """Human-readable resolved mixture for startup logs."""

    def describe_one(name: str) -> str:
        if name == 'multiscale_gaussian':
            return f"{name}(levels={int(getattr(args, 'ip_noise_multiscale_levels', 5))}, discount={float(getattr(args, 'ip_noise_multiscale_discount', 0.7)):g})"
        if name == 'localized_multiscale_gaussian':
            return f"{name}(blobs={int(getattr(args, 'ip_noise_localized_blob_count', 16))}, radii={float(getattr(args, 'ip_noise_localized_radius_min', 2.0)):g}-{float(getattr(args, 'ip_noise_localized_radius_max', 8.0)):g}, background={float(getattr(args, 'ip_noise_localized_background_fraction', 0.2)):g}, channel_rank={int(getattr(args, 'ip_noise_localized_channel_rank', 4))})"
        return name
    mixture = get_input_perturbation_distribution_mix(args)
    if len(mixture) == 1 and mixture[0][1] == 1.0:
        description = describe_one(mixture[0][0])
    else:
        description = ' + '.join((f'{probability:.1%} {describe_one(name)}' for (name, probability) in mixture))
    sigma_power = getattr(args, 'ip_noise_distribution_mix_sigma_power', None)
    if sigma_power is not None:
        description += f"; sigma-conditioned from 100% {getattr(args, 'ip_noise_distribution', 'gaussian')} at sigma=1 with progress=(1-sigma)^{float(sigma_power):g}"
    return description

def get_sigma_conditioned_input_perturbation_probabilities(args: argparse.Namespace, sigmas: torch.Tensor) -> Tuple[List[str], torch.Tensor]:
    """Return each example's distribution probabilities at its RF sigma.

    The configured mixture is the endpoint distribution at sigma=0. At
    sigma=1 all mass belongs to the base ``ip_noise_distribution``. For
    heterogeneous self-flow states, the spatial mean sigma controls the one
    distribution selected for that example.
    """
    sigma_power = getattr(args, 'ip_noise_distribution_mix_sigma_power', None)
    if sigma_power is None:
        raise ValueError('Sigma-conditioned probabilities require a configured sigma power.')
    sigma_power = float(sigma_power)
    if not math.isfinite(sigma_power) or sigma_power <= 0.0:
        raise ValueError('`--ip_noise_distribution_mix_sigma_power` must be finite and positive.')
    sigma_values = torch.as_tensor(sigmas, dtype=torch.float32)
    if sigma_values.ndim == 0:
        sigma_values = sigma_values.reshape(1)
    else:
        sigma_values = sigma_values.reshape(sigma_values.shape[0], -1).mean(dim=1)
    if not torch.isfinite(sigma_values).all() or (sigma_values < 0.0).any() or (sigma_values > 1.0).any():
        raise ValueError('Distribution-mixture sigmas must be finite and in [0, 1].')
    endpoint_mixture = get_input_perturbation_distribution_mix(args)
    names = [name for (name, _) in endpoint_mixture]
    endpoint_probabilities = [probability for (_, probability) in endpoint_mixture]
    base_distribution = getattr(args, 'ip_noise_distribution', 'gaussian')
    if base_distribution not in names:
        names.append(base_distribution)
        endpoint_probabilities.append(0.0)
    base_index = names.index(base_distribution)
    endpoint = torch.tensor(endpoint_probabilities, device=sigma_values.device, dtype=torch.float32)
    progress = (1.0 - sigma_values).pow(sigma_power)
    probabilities = progress[:, None] * endpoint[None, :]
    probabilities[:, base_index] += 1.0 - progress
    return (names, probabilities)

def get_flow_input_perturbation_mode(args: argparse.Namespace) -> str:
    """Resolve the RF schedule while preserving the legacy decay flag."""
    mode = getattr(args, 'flow_input_perturbation_mode', 'standard')
    if mode not in ('standard', 'sigma_decay', 'accumulated_error', 'capped_accumulated_error'):
        raise ValueError(f'Unknown Rectified Flow input perturbation mode: {mode!r}.')
    if getattr(args, 'flow_input_perturbation_decay', False):
        if mode != 'standard':
            raise ValueError('`--flow_input_perturbation_decay` is a legacy alias for `--flow_input_perturbation_mode sigma_decay` and cannot be combined with another mode.')
        return 'sigma_decay'
    return mode

def get_flow_accumulated_error_scale(args: argparse.Namespace, sigmas: torch.Tensor) -> torch.Tensor:
    """State RMS envelope divided by configured gamma; supports spatial sigma maps."""
    power = float(getattr(args, 'flow_input_perturbation_accumulation_power', 0.5))
    if not math.isfinite(power) or power <= 0.0:
        raise ValueError('`--flow_input_perturbation_accumulation_power` must be finite and positive.')
    sigma_values = torch.as_tensor(sigmas)
    scale = (1.0 - sigma_values).clamp(0.0, 1.0).pow(power)
    if get_flow_input_perturbation_mode(args) == 'capped_accumulated_error':
        ratio = float(getattr(args, 'flow_input_perturbation_sigma_max_ratio', 0.5))
        gamma = float(getattr(args, 'ip_noise_gamma', 0.0) or 0.0)
        if not math.isfinite(ratio) or ratio <= 0.0:
            raise ValueError('`--flow_input_perturbation_sigma_max_ratio` must be finite and positive.')
        if not math.isfinite(gamma) or gamma < 0.0:
            raise ValueError('`--ip_noise_gamma` must be finite and non-negative.')
        if not torch.isfinite(sigma_values).all() or ((sigma_values < 0) | (sigma_values > 1)).any():
            raise ValueError('Capped input perturbation sigmas must be finite and in [0, 1].')
        if gamma == 0.0:
            return torch.zeros_like(scale)
        scale = torch.minimum(scale, ratio * sigma_values / gamma)
    return scale

def _sample_input_perturbation_distribution(args: argparse.Namespace, reference: torch.Tensor, distribution: str, distribution_sigmas: Optional[torch.Tensor]=None) -> torch.Tensor:
    if distribution == 'gaussian':
        return torch.randn_like(reference)
    if distribution == 'uniform':
        return (torch.rand_like(reference) * 2.0 - 1.0) * math.sqrt(3.0)
    if distribution == 'multiscale_gaussian':
        return _sample_multiscale_gaussian_perturbation(args, reference)
    if distribution == 'localized_multiscale_gaussian':
        return _sample_localized_multiscale_gaussian_perturbation(args, reference)
    raise ValueError(f'Unknown input perturbation distribution: {distribution!r}.')

def _sample_input_perturbation(args: argparse.Namespace, reference: torch.Tensor, distribution_sigmas: Optional[torch.Tensor]=None) -> torch.Tensor:

    def draw(distribution, sub_reference, indices=None):
        return _sample_input_perturbation_distribution(args, sub_reference, distribution)
    sigma_power = getattr(args, 'ip_noise_distribution_mix_sigma_power', None)
    if sigma_power is None:
        mixture = get_input_perturbation_distribution_mix(args)
        distributions = [name for (name, _) in mixture]
        if len(mixture) == 1:
            return draw(mixture[0][0], reference)
        probabilities = torch.tensor([probability for (_, probability) in mixture], device=reference.device, dtype=torch.float32)
        choices = torch.multinomial(probabilities, reference.shape[0], replacement=True)
    else:
        if distribution_sigmas is None:
            raise ValueError('Sigma-conditioned input perturbation requires the current Rectified Flow sigmas.')
        (distributions, probabilities) = get_sigma_conditioned_input_perturbation_probabilities(args, torch.as_tensor(distribution_sigmas, device=reference.device))
        if probabilities.shape[0] != reference.shape[0]:
            raise ValueError(f'Distribution-mixture sigma batch size does not match the perturbation batch size: {probabilities.shape[0]} versus {reference.shape[0]}.')
        if len(distributions) == 1:
            return draw(distributions[0], reference)
        choices = torch.multinomial(probabilities, 1, replacement=True).flatten()
    if reference.ndim < 1 or reference.shape[0] < 1:
        raise ValueError('A distribution mixture requires a non-empty batch dimension.')
    perturbation = torch.empty_like(reference)
    for (distribution_index, distribution) in enumerate(distributions):
        example_indices = torch.nonzero(choices == distribution_index, as_tuple=False).flatten()
        if example_indices.numel() == 0:
            continue
        sub_reference = reference.narrow(0, 0, example_indices.numel())
        samples = draw(distribution, sub_reference, example_indices)
        perturbation.index_copy_(0, example_indices, samples)
    return perturbation

def _normalize_perturbation_per_example(perturbation: torch.Tensor) -> torch.Tensor:
    reduction_dims = tuple(range(1, perturbation.ndim))
    rms = perturbation.float().square().mean(dim=reduction_dims, keepdim=True).sqrt()
    eps = torch.finfo(torch.float32).eps
    return perturbation / rms.clamp_min(eps).to(dtype=perturbation.dtype)

def _sample_multiscale_gaussian_perturbation(args: argparse.Namespace, reference: torch.Tensor) -> torch.Tensor:
    """Sample a unit-RMS spatially correlated Gaussian field in latent space.

    Integrated denoiser errors are coherent over receptive fields and attention
    regions, rather than independent for every latent element.  Summing
    independently sampled spatial octaves gives the perturbation both local and
    large-scale components.  Per-example RMS normalization keeps
    ``ip_noise_gamma`` comparable to the iid distributions.
    """
    if reference.ndim != 4:
        raise ValueError('`multiscale_gaussian` input perturbation requires a 4D [B, C, H, W] latent tensor.')
    levels = int(getattr(args, 'ip_noise_multiscale_levels', 5))
    discount = float(getattr(args, 'ip_noise_multiscale_discount', 0.7))
    if levels < 1:
        raise ValueError('`--ip_noise_multiscale_levels` must be at least 1.')
    if not math.isfinite(discount) or not 0.0 < discount <= 1.0:
        raise ValueError('`--ip_noise_multiscale_discount` must be finite and in (0, 1].')
    (batch, channels, height, width) = reference.shape
    perturbation = torch.zeros_like(reference)
    weight = 1.0
    previous_size = None
    for level in range(levels):
        divisor = 2 ** level
        octave_height = max(1, math.ceil(height / divisor))
        octave_width = max(1, math.ceil(width / divisor))
        octave_size = (octave_height, octave_width)
        if octave_size == previous_size:
            break
        previous_size = octave_size
        octave = torch.randn((batch, channels, octave_height, octave_width), device=reference.device, dtype=reference.dtype)
        if octave_size != (height, width):
            octave = torch.nn.functional.interpolate(octave, size=(height, width), mode='bilinear', align_corners=False)
        perturbation = perturbation + weight * octave
        weight *= discount
    return _normalize_perturbation_per_example(perturbation)

def _sample_localized_multiscale_gaussian_perturbation(args: argparse.Namespace, reference: torch.Tensor) -> torch.Tensor:
    """Sample unit-RMS localized fields with coherent latent-channel directions.

    Each example is a sum of elliptical Gaussian envelopes whose radii are
    log-uniform over the configured scale range. Blob channel vectors live in a
    low-rank random subspace, matching the fact that a localized denoiser error
    normally moves several latent channels coherently rather than perturbing
    every channel independently. A configurable iid background keeps the mode
    from becoming blind to small unstructured errors.
    """
    if reference.ndim != 4:
        raise ValueError('`localized_multiscale_gaussian` input perturbation requires a 4D [B, C, H, W] latent tensor.')
    blob_count = int(getattr(args, 'ip_noise_localized_blob_count', 16))
    radius_min = float(getattr(args, 'ip_noise_localized_radius_min', 2.0))
    radius_max = float(getattr(args, 'ip_noise_localized_radius_max', 8.0))
    background_fraction = float(getattr(args, 'ip_noise_localized_background_fraction', 0.2))
    channel_rank = int(getattr(args, 'ip_noise_localized_channel_rank', 4))
    if blob_count < 1:
        raise ValueError('`--ip_noise_localized_blob_count` must be at least 1.')
    if not math.isfinite(radius_min) or radius_min <= 0.0:
        raise ValueError('`--ip_noise_localized_radius_min` must be finite and positive.')
    if not math.isfinite(radius_max) or radius_max < radius_min:
        raise ValueError('`--ip_noise_localized_radius_max` must be finite and at least `--ip_noise_localized_radius_min`.')
    if not math.isfinite(background_fraction) or not 0.0 <= background_fraction <= 1.0:
        raise ValueError('`--ip_noise_localized_background_fraction` must be finite and in [0, 1].')
    if channel_rank < 1:
        raise ValueError('`--ip_noise_localized_channel_rank` must be at least 1.')
    (batch, channels, height, width) = reference.shape
    device = reference.device
    work_dtype = torch.float32
    rank = min(channel_rank, channels)
    channel_basis = torch.randn((batch, rank, channels), device=device, dtype=work_dtype)
    channel_basis = _normalize_perturbation_per_example(channel_basis)
    coefficients = torch.randn((batch, blob_count, rank), device=device, dtype=work_dtype)
    directions = torch.einsum('bkr,brc->bkc', coefficients, channel_basis)
    direction_rms = directions.square().mean(dim=-1, keepdim=True).sqrt()
    directions = directions / direction_rms.clamp_min(torch.finfo(work_dtype).eps)
    amplitudes = torch.randn((batch, blob_count, 1, 1), device=device, dtype=work_dtype)
    center_y = torch.rand((batch, blob_count, 1, 1), device=device, dtype=work_dtype) * max(height - 1, 1)
    center_x = torch.rand((batch, blob_count, 1, 1), device=device, dtype=work_dtype) * max(width - 1, 1)
    log_radius_min = math.log(radius_min)
    log_radius_range = math.log(radius_max) - log_radius_min
    radius_y = torch.exp(log_radius_min + torch.rand((batch, blob_count, 1, 1), device=device, dtype=work_dtype) * log_radius_range)
    radius_x = torch.exp(log_radius_min + torch.rand((batch, blob_count, 1, 1), device=device, dtype=work_dtype) * log_radius_range)
    yy = torch.arange(height, device=device, dtype=work_dtype).view(1, 1, height, 1)
    xx = torch.arange(width, device=device, dtype=work_dtype).view(1, 1, 1, width)
    squared_distance = ((yy - center_y) / radius_y).square() + ((xx - center_x) / radius_x).square()
    envelopes = torch.exp(-0.5 * squared_distance) * amplitudes
    localized = torch.einsum('bkhw,bkc->bchw', envelopes, directions)
    localized = _normalize_perturbation_per_example(localized)
    if background_fraction <= 0.0:
        combined = localized
    elif background_fraction >= 1.0:
        combined = torch.randn((batch, channels, height, width), device=device, dtype=work_dtype)
    else:
        background = torch.randn((batch, channels, height, width), device=device, dtype=work_dtype)
        background = _normalize_perturbation_per_example(background)
        combined = math.sqrt(1.0 - background_fraction) * localized + math.sqrt(background_fraction) * background
    combined = _normalize_perturbation_per_example(combined)
    return combined.to(dtype=reference.dtype)

def apply_input_perturbation(args: argparse.Namespace, noise: torch.Tensor, strength_scale: Optional[torch.Tensor]=None, distribution_sigmas: Optional[torch.Tensor]=None) -> torch.Tensor:
    """Add the paper's independent input-only noise without changing the training target."""
    from library.input_perturbation_sigma import application_mask as sigma_application_mask, validate_options as validate_sigma_options
    validate_sigma_options(args, require_flow=True)
    sigma_mask = sigma_application_mask(args, noise, distribution_sigmas)
    gamma_arg = getattr(args, 'ip_noise_gamma', None)
    if gamma_arg is None:
        return noise
    gamma = float(gamma_arg)
    if not math.isfinite(gamma) or gamma < 0.0:
        raise ValueError('`--ip_noise_gamma` must be a finite, non-negative value.')
    application_probability = float(getattr(args, 'ip_noise_gamma_probability', 1.0))
    if not math.isfinite(application_probability) or not 0.0 <= application_probability <= 1.0:
        raise ValueError('`--ip_noise_gamma_probability` must be in [0, 1].')
    if gamma == 0.0 or application_probability == 0.0:
        return noise
    amplitude_mode = getattr(args, 'ip_noise_amplitude_mode', 'fixed')
    if amplitude_mode != 'fixed':
        from library.input_perturbation_amplitude import sample_multipliers, strength_tensor
        if noise.ndim < 1:
            raise ValueError('Per-example IP amplitude requires a batch dimension')
        multipliers = sample_multipliers(args, noise.shape[0], noise.device)
        strength = strength_tensor(args, noise, gamma, multipliers, strength_scale, distribution_sigmas)
        strength = strength.to(dtype=noise.dtype)
    elif getattr(args, 'ip_noise_gamma_random_strength', False):
        strength = torch.rand((), device=noise.device, dtype=torch.float32) * gamma
    else:
        strength = gamma
    perturbation = strength * _sample_input_perturbation(args, noise, distribution_sigmas=distribution_sigmas)
    if strength_scale is not None and amplitude_mode == 'fixed':
        perturbation = perturbation * torch.as_tensor(strength_scale, device=noise.device, dtype=noise.dtype)
    if application_probability < 1.0:
        application_mask = torch.rand((noise.shape[0],), device=noise.device) < application_probability
        application_mask = application_mask.reshape(noise.shape[0], *(1,) * (noise.ndim - 1))
        perturbation = perturbation * application_mask.to(dtype=noise.dtype)
    if sigma_mask is not None:
        perturbation = torch.where(sigma_mask, perturbation, torch.zeros_like(perturbation))
    return noise + perturbation

def add_flow_training_arguments(parser):
    if "--flow_continuous_timesteps" in parser._option_string_actions:
        return
    add_flow_custom_timestep_arguments(parser)
    from library.input_perturbation_amplitude import add_arguments
    add_arguments(parser)
    from library.input_perturbation_sigma import add_arguments as add_sigma_arguments
    add_sigma_arguments(parser)
    parser.add_argument('--ip_noise_gamma_probability', '--input_perturbation_probability', dest='ip_noise_gamma_probability', type=float, default=1.0, help='probability that input perturbation is applied independently to each training example (default: 1.0); for example, 0.8 gives an expected 20%% gamma=0 / 80%% configured gamma mixture')
    parser.add_argument('--flow_input_perturbation_decay', action='store_true', help='apply an additional linear-in-sigma decay to Rectified Flow input perturbation; the resulting state-space perturbation is gamma * sigma^2 instead of the default gamma * sigma')
    parser.add_argument('--flow_input_perturbation_mode', choices=('standard', 'sigma_decay', 'accumulated_error', 'capped_accumulated_error'), default='standard', help='Rectified Flow input-perturbation schedule: standard gives state std gamma*sigma; sigma_decay gives gamma*sigma^2; accumulated_error perturbs the constructed state with std gamma*(1-sigma)^power; capped_accumulated_error limits that nominal state RMS to flow_input_perturbation_sigma_max_ratio*sigma')
    parser.add_argument('--flow_input_perturbation_accumulation_power', type=float, default=0.5, help='power used by --flow_input_perturbation_mode accumulated_error (default 0.5 models independent per-step errors/random-walk variance accumulation; 1.0 models coherent drift)')
    parser.add_argument('--flow_input_perturbation_sigma_max_ratio', type=float, default=0.5, help='positive cap k for capped_accumulated_error: nominal state RMS is min(gamma*(1-sigma)^power, k*sigma). Random strength scales this entire envelope. This limits a noise scale, not individual elements or the maximum local blob amplitude.')
    parser.add_argument('--ip_noise_distribution', '--input_perturbation_distribution', dest='ip_noise_distribution', choices=('gaussian', 'uniform', 'multiscale_gaussian', 'localized_multiscale_gaussian'), default='gaussian', help='unit-RMS distribution for input-only perturbation; uniform is bounded to [-sqrt(3), sqrt(3)], while multiscale_gaussian adds spatially correlated Gaussian fields and localized_multiscale_gaussian adds spatially localized, cross-channel-coherent Gaussian blobs')
    parser.add_argument('--ip_noise_distribution_mix', type=str, default=None, help='optional comma-separated distribution:probability alternatives sampled independently per example; any probability left over uses --ip_noise_distribution. For example, localized_multiscale_gaussian:0.25 uses localized blobs 25%% of the time and the base distribution 75%% of the time')
    parser.add_argument('--ip_noise_distribution_mix_sigma_power', type=float, default=None, help='optionally vary the distribution mixture over Rectified Flow sigma: interpolate from 100%% --ip_noise_distribution at sigma=1 to the configured mixture at sigma=0 using progress=(1-sigma)^power; values above 1 delay alternatives toward cleaner states')
    parser.add_argument('--ip_noise_multiscale_levels', type=int, default=5, help='number of spatial octaves for --ip_noise_distribution multiscale_gaussian (default: 5, including the full latent resolution)')
    parser.add_argument('--ip_noise_multiscale_discount', type=float, default=0.7, help='relative amplitude of each successively coarser octave for --ip_noise_distribution multiscale_gaussian (default: 0.7)')
    parser.add_argument('--ip_noise_localized_blob_count', type=int, default=16, help='number of Gaussian blobs in localized_multiscale_gaussian (default: 16)')
    parser.add_argument('--ip_noise_localized_radius_min', type=float, default=2.0, help='minimum Gaussian-blob radius in latent pixels (default: 2)')
    parser.add_argument('--ip_noise_localized_radius_max', type=float, default=8.0, help='maximum Gaussian-blob radius in latent pixels (default: 8)')
    parser.add_argument('--ip_noise_localized_background_fraction', type=float, default=0.2, help='fraction of localized_multiscale_gaussian variance assigned to an iid Gaussian background; 0 gives only blobs and 1 gives only iid noise (default: 0.2)')
    parser.add_argument('--ip_noise_localized_channel_rank', type=int, default=4, help='number of shared latent-channel directions used by localized blobs; lower values make the spatial error more cross-channel coherent (default: 4)')
    parser.add_argument('--flow_ot_cost', type=str, default='cosine', choices=('cosine', 'squared_euclidean'), help='OT assignment cost used with --flow_use_ot: cosine preserves legacy behavior; squared_euclidean minimizes mean squared straight-path displacement without L2 normalization')
    parser.add_argument('--flow_uniform_mix_ratio', type=float, default=0.5, help='fraction of logit_normal_uniform samples drawn uniformly from [0, 1] (default: 0.5)')
    parser.add_argument('--flow_full_noise_ratio', type=float, default=0.0, help='probability of replacing a sampled RF sigma with the exact pure-noise endpoint sigma=1; default is 0 (disabled); use 0.001 to reserve one in 1000 samples')
    parser.add_argument('--flow_fronted_ratio', type=float, default=0.2, help='fraction of logit_normal_fronted samples drawn from the terminal sigma band')
    parser.add_argument('--flow_fronted_min_sigma', type=float, default=0.995, help='lower bound of the terminal sigma band for logit_normal_fronted')
    parser.add_argument('--flow_fronted_power', type=float, default=2.0, help='shape for terminal-band samples; larger values bias closer to sigma=1')
    parser.add_argument("--flow_continuous_timesteps", action="store_true", help="Use exact floating-point RF sigma conditioning")
