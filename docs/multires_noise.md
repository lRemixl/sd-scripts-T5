# Pyramid training noise for SDXL Rectified Flow

The shared training-noise utility supports multi-resolution (pyramid) noise in
both `sdxl_train.py` and `sdxl_train_network.py`, including Jina full finetuning,
built-in LoRA, and LyCORIS flow-matching training.
Enable it with a positive iteration count:

```toml
flow_model = true
network_module = "networks.lora"

multires_noise_iterations = 6
multires_noise_discount = 0.30
multires_noise_probability = 0.30
multires_noise_sigma_min = 0.20
multires_noise_sigma_max = 0.80
```

This configuration selects pyramid noise independently for 30% of examples
whose final sampled sigma is in **[0.20, 0.80]**, including both boundaries.
All other examples retain their original training noise. The probability is
conditional on being inside the window, so it does not imply 30% of the entire
training set will receive pyramid noise.

The same names work as CLI arguments with a `--` prefix.

| Argument | Default | Meaning |
|---|---|---|
| `multires_noise_iterations` | unset | Positive count enables pyramid noise; unset or zero disables it. |
| `multires_noise_discount` | `0.30` | Amplitude discount for successive pyramid levels; finite and non-negative. |
| `multires_noise_probability` | `1.0` | Per-example application probability in [0, 1]; zero disables application. |
| `multires_noise_sigma_min` | unset | Inclusive minimum RF sigma in [0, 1]. |
| `multires_noise_sigma_max` | unset | Inclusive maximum RF sigma in [0, 1]. |

Set only the minimum to apply above a threshold, only the maximum to apply below
a threshold, or both to restrict application to a range. The minimum must not
exceed the maximum. Sigma bounds require `flow_model = true`; probability and
discount also work with the existing diffusion training path.

The generator retains the existing randomized pyramid construction and its
batch standard-deviation normalization. Larger discounts give coarser levels
more weight. Keeping probability at 1 and leaving the bounds unset preserves
the legacy pyramid behavior and random-number sequence.

Pyramid noise changes the **training noise endpoint**. RF constructs
`x_sigma = (1-sigma)*x0 + sigma*noise` and trains against `noise - x0` using
that same selected noise. This differs from [input-only perturbation](flow_input_perturbation.md),
which changes the model input while retaining the original target. Both may be
enabled, with independent probability and sigma controls.

Sigma gating uses the final sigma after resolution shifts and custom timestep
sampling. When gated pyramid noise is combined with OT, OT first assigns noise
rows, then pyramid noise is applied to eligible rows so assignment cannot move
it outside the requested window. Both continuous and discrete timestep modes
use the actual interpolation sigma for the gate, including supplied sigmas.

Full and network training metadata record all five pyramid-noise settings. These controls
do not change timestep sampling. Full model training and other network trainers
using the same utility also receive the controls.
