"""Inclusive RF sigma window for input-only perturbation."""
import math

import torch


def add_arguments(parser):
    for bound in ("min", "max"):
        parser.add_argument(
            f"--ip_noise_sigma_{bound}",
            f"--input_perturbation_sigma_{bound}",
            f"--flow_input_perturbation_sigma_{bound}",
            dest=f"ip_noise_sigma_{bound}",
            type=float,
            default=None,
            help=(f"inclusive {bound}imum RF sigma for input perturbation, in [0, 1]; "
                  "omit for no bound; requires --flow_model"),
        )


def validate_options(args, require_flow=False):
    lower = getattr(args, "ip_noise_sigma_min", None)
    upper = getattr(args, "ip_noise_sigma_max", None)
    for name, value in (("min", lower), ("max", upper)):
        if value is not None and (not math.isfinite(float(value)) or not 0 <= float(value) <= 1):
            raise ValueError(f"`--ip_noise_sigma_{name}` must be finite and in [0, 1].")
    if lower is not None and upper is not None and float(lower) > float(upper):
        raise ValueError("`--ip_noise_sigma_min` must be <= `--ip_noise_sigma_max`.")
    if require_flow and (lower is not None or upper is not None) and not getattr(args, "flow_model", False):
        raise ValueError("Input perturbation sigma bounds require `--flow_model`.")
    return lower, upper


def contains(args, sigma):
    """Scalar form for diagnostic RMS curves."""
    lower, upper = validate_options(args)
    return (lower is None or sigma >= lower) and (upper is None or sigma <= upper)


def application_mask(args, reference, sigmas):
    lower, upper = validate_options(args)
    if lower is None and upper is None:
        return None
    if sigmas is None:
        raise ValueError("Input perturbation sigma bounds require current RF sigmas.")
    sigma = torch.as_tensor(sigmas, device=reference.device, dtype=torch.float32)
    if sigma.numel() == reference.shape[0]:
        sigma = sigma.reshape(reference.shape[0], *((1,) * (reference.ndim - 1)))
    if torch.broadcast_shapes(sigma.shape, reference.shape) != reference.shape:
        raise ValueError("Input perturbation sigmas must broadcast to the input shape.")
    if not torch.isfinite(sigma).all() or ((sigma < 0) | (sigma > 1)).any():
        raise ValueError("Input perturbation sigmas must be finite and in [0, 1].")
    mask = torch.ones_like(sigma, dtype=torch.bool)
    if lower is not None:
        mask = mask & (sigma >= lower)
    if upper is not None:
        mask = mask & (sigma <= upper)
    return mask
