"""Probability and RF sigma controls for the existing pyramid training noise."""
import math

import torch


def add_arguments(parser):
    parser.add_argument(
        "--multires_noise_probability", type=float, default=1.0,
        help="per-example probability of pyramid training noise when multires_noise_iterations > 0 (default: 1)",
    )
    for bound in ("min", "max"):
        parser.add_argument(
            f"--multires_noise_sigma_{bound}", type=float, default=None,
            help=f"inclusive {bound}imum RF sigma for pyramid training noise, in [0, 1]; requires --flow_model",
        )


def has_sigma_bounds(args):
    return any(getattr(args, f"multires_noise_sigma_{bound}", None) is not None for bound in ("min", "max"))


def validate_options(args):
    iterations = getattr(args, "multires_noise_iterations", None) or 0
    if int(iterations) != iterations or iterations < 0:
        raise ValueError("`--multires_noise_iterations` must be a non-negative integer.")
    discount = float(getattr(args, "multires_noise_discount", 0.3))
    if not math.isfinite(discount) or discount < 0:
        raise ValueError("`--multires_noise_discount` must be finite and non-negative.")
    probability = float(getattr(args, "multires_noise_probability", 1.0))
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("`--multires_noise_probability` must be finite and in [0, 1].")
    lower = getattr(args, "multires_noise_sigma_min", None)
    upper = getattr(args, "multires_noise_sigma_max", None)
    for bound, value in (("min", lower), ("max", upper)):
        if value is not None and (not math.isfinite(float(value)) or not 0 <= float(value) <= 1):
            raise ValueError(f"`--multires_noise_sigma_{bound}` must be finite and in [0, 1].")
    if lower is not None and upper is not None and lower > upper:
        raise ValueError("`--multires_noise_sigma_min` must be <= `--multires_noise_sigma_max`.")
    if has_sigma_bounds(args) and not getattr(args, "flow_model", False):
        raise ValueError("Pyramid noise sigma bounds require `--flow_model`.")
    return int(iterations), discount, probability, lower, upper


def apply_multires_noise(args, noise, sigmas=None):
    """Return the base noise used by BOTH the interpolation and its target.

    Preserve legacy RNG and normalization when all examples are selected.
    The legacy sampler mutates its input; partial batches must use a copy.
    """
    iterations, discount, probability, lower, upper = validate_options(args)
    if iterations == 0 or probability == 0:
        return noise
    from library.custom_train_functions import pyramid_noise_like

    if lower is None and upper is None and probability == 1:
        return pyramid_noise_like(noise, noise.device, iterations, discount)

    selected = torch.ones(noise.shape[0], dtype=torch.bool, device=noise.device)
    if lower is not None or upper is not None:
        if sigmas is None:
            raise ValueError("Pyramid noise sigma bounds require current RF sigmas.")
        sigma = torch.as_tensor(sigmas, device=noise.device, dtype=torch.float32).reshape(-1)
        if sigma.numel() != noise.shape[0]:
            raise ValueError("Pyramid noise requires one sigma per training example.")
        if not torch.isfinite(sigma).all() or ((sigma < 0) | (sigma > 1)).any():
            raise ValueError("Pyramid noise sigmas must be finite and in [0, 1].")
        if lower is not None:
            selected &= sigma >= lower
        if upper is not None:
            selected &= sigma <= upper
    if probability < 1:
        selected &= torch.rand(noise.shape[0], device=noise.device) < probability
    indices = selected.nonzero(as_tuple=True)[0]
    if indices.numel() == 0:
        return noise
    samples = pyramid_noise_like(noise.index_select(0, indices), noise.device, iterations, discount)
    result = noise.clone()
    result.index_copy_(0, indices, samples)
    return result


def training_metadata(args):
    names = ('multires_noise_iterations', 'multires_noise_discount', 'multires_noise_probability',
             'multires_noise_sigma_min', 'multires_noise_sigma_max')
    return {'ss_' + name: str(getattr(args, name)) for name in names if hasattr(args, name)}
