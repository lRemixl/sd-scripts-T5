# Rectified Flow input-only perturbation

[Per-sample amplitude variation](input_perturbation_amplitude.md) is available
with `--ip_noise_amplitude_mode uniform_energy`, including an exact post-cap
energy-matched fixed-amplitude control.

`--ip_noise_gamma` perturbs the model input while leaving the supervised RF
velocity target `epsilon - x0` unchanged. This is an input-robustness objective;
arbitrary perturbed inputs with the original target are not exact new RF pairs,
and recovery to the original clean endpoint is not guaranteed.

## Modes

Select the RF state-space schedule with `--flow_input_perturbation_mode`:

| Mode | State perturbation standard deviation | Intended use |
|---|---|---|
| `standard` | `gamma * sigma` | Existing DDPM-style input perturbation |
| `sigma_decay` | `gamma * sigma^2` | Existing `--flow_input_perturbation_decay` behavior |
| `accumulated_error` | `gamma * (1-sigma)^power` | Simulated global error accumulated while integrating from full noise |
| `capped_accumulated_error` | `min(gamma * (1-sigma)^power, k*sigma)` | Growing perturbation with a late-sigma scale limit |

The legacy `--flow_input_perturbation_decay` flag remains supported as an
alias for `sigma_decay`. Do not specify it together with an explicit
non-standard mode.

## Recommended pilot after the October 2026 residual measurements

The measurements found content-correlated drift, substantial variation between
prompts, and excessive concentration in the original localized defaults. They
also found that a fixed 0.118-RMS disturbance at sigma=0.03 largely survived into
the predicted clean latent. This motivates a **controlled ablation**, not a
claim that any synthetic distribution reproduces true model error.

Start with:

```text
--flow_input_perturbation_mode capped_accumulated_error
--flow_input_perturbation_accumulation_power 1.3
--flow_input_perturbation_sigma_max_ratio 0.5
--ip_noise_gamma 0.1
--ip_noise_gamma_probability 0.75
--ip_noise_distribution gaussian
--ip_noise_distribution_mix localized_multiscale_gaussian:0.25
--ip_noise_localized_blob_count 64
--ip_noise_localized_radius_min 2
--ip_noise_localized_radius_max 8
--ip_noise_localized_background_fraction 0.5
--ip_noise_localized_channel_rank 4
```

This leaves 25% of examples unperturbed. Among perturbed examples, 75% use iid
noise and 25% use the softer localized distribution. Background fraction 0.5
assigns half of the localized component's variance to its iid background; it is
separate from the 25% distribution-selection probability.

The new cap is `k = --flow_input_perturbation_sigma_max_ratio`. It acts on the
**nominal RMS envelope**, not on individual values or the largest local blob.
Gaussian fields have statistical RMS fluctuations; normalized structured fields
have unit per-example RMS before the envelope is applied.
Random-strength mode, if enabled, multiplies the
entire capped envelope by one per-batch uniform draw in [0,1].

Unlike uncapped accumulation, this mode is zero at both endpoints. Gamma is now
an amplitude coefficient, **not terminal RMS**. The cap's 0.5 default is a
conservative experimental choice, not a fitted optimum. Likewise, power 1.3
describes much of the measured Euler drift growth but is not a universal law.
The weaker pilot gamma of 0.1 is not intended to match the much larger solver
discrepancies, which include different generated structures.

Do not enable `--ip_noise_distribution_mix_sigma_power` for this first comparison:
that option increases structured-example frequency toward low sigma, whereas
the measured drift became relatively less low-frequency toward low sigma. A
fixed modest fraction is easier to interpret. Remove any old setting from your
command/config if present. `ip_noise_multiscale_levels/discount` do not affect
the localized generator and are unnecessary here.

For attribution, compare capped versus uncapped accumulation with **identical**
gamma, power, distribution, probability, learning rate, dataset, and timestep
sampling; separately compare softened blobs versus Gaussian-only perturbation.
Keep fixed-seed generation evaluations. Better input-statistic matching does not
by itself demonstrate better generated images. The original modes and defaults
remain available unchanged. The shared training utility supports full U-Net,
adapter, and network training, for RF batches.


For `accumulated_error`, `gamma` is the terminal accumulated state-error RMS,
not a per-step error. The default power of `0.5` follows independent local
errors: accumulated variance grows in proportion to elapsed integration time,
so standard deviation grows as its square root. Power `1.0` approximates
coherently aligned/systematic errors. Intermediate powers interpolate between
those assumptions.

The schedule is monotonic:

```text
sigma=1 (initial noise)                         sigma=0 (image endpoint)
accumulated std = 0  -------------------------> accumulated std = gamma
```

This differs from a parabolic curvature schedule. It models the state already
being displaced by all previous solver/model errors, not just the local error
of the current integration interval.

## Distribution

`--ip_noise_distribution gaussian` is the default and follows the central-
limit model for many independent local errors. `uniform` uses a bounded
unit-variance distribution on `[-sqrt(3), sqrt(3)]`; gamma therefore keeps the
same RMS meaning without Gaussian-tail outliers.

`--ip_noise_distribution multiscale_gaussian` models a different and important
property of rollout error: its spatial covariance. Denoiser prediction errors
are produced by convolutional and attention features and are consequently
coherent across regions of the latent, rather than independent for every
element. This mode sums Gaussian fields at progressively coarser latent
resolutions, then normalizes every example to unit RMS. It therefore retains
the same interpretation of gamma while including both local errors and
large-scale pose, composition, and camera drift.

Control its spectrum with:

- `--ip_noise_multiscale_levels` (default `5`), including the full-resolution
  octave. More levels add larger-scale spatial structure.
- `--ip_noise_multiscale_discount` (default `0.7`), the amplitude multiplier
  for each successively coarser octave. Larger values emphasize coarse error.

`--ip_noise_distribution localized_multiscale_gaussian` instead constructs a
sum of elliptical Gaussian blobs at log-uniform spatial scales. The blobs use
shared low-rank latent-channel directions, so the error is localized in both
space and latent feature direction rather than being independently redrawn in
all 32 channels. A weak iid background retains small unstructured errors. The
complete field is normalized per example to unit global RMS, so `gamma` keeps
the same global meaning; local peaks are deliberately higher than `gamma`.

Its controls are:

- `--ip_noise_localized_blob_count` (default `16`).
- `--ip_noise_localized_radius_min` and
  `--ip_noise_localized_radius_max` (defaults `2` and `8` latent pixels).
  Radii are sampled log-uniformly and independently on x/y.
- `--ip_noise_localized_background_fraction` (default `0.2`), the fraction of
  variance allocated to iid background noise.
- `--ip_noise_localized_channel_rank` (default `4`), the dimension of the
  shared channel subspace. Lower ranks make blobs more channel-coherent.

Use `--ip_noise_distribution_mix` to draw a different distribution for each
training example. Entries use `distribution:probability`; any unclaimed
probability is assigned to the base `--ip_noise_distribution`. Therefore:

```text
--ip_noise_distribution gaussian \
--ip_noise_distribution_mix localized_multiscale_gaussian:0.25
```

means 25% localized fields and 75% regular iid Gaussian fields. Multiple
explicit entries are supported, for example
`gaussian:0.5,multiscale_gaussian:0.25,localized_multiscale_gaussian:0.25`.
Their explicit probabilities may not exceed one. Distribution mixing is
conditional on perturbation being enabled for that example; the separate
`--input_perturbation_probability` still controls whether any perturbation is
applied at all.

### Sigma-dependent mixture

For Rectified Flow, `--ip_noise_distribution_mix_sigma_power P` changes the
mixture per example according to its sampled sigma. Let `Q0` be the configured
endpoint mixture and `Qbase` put 100% probability on
`--ip_noise_distribution`. Training samples from:

```text
g(sigma) = (1 - sigma)^P
Q(sigma) = g(sigma) * Q0 + (1 - g(sigma)) * Qbase
```

Consequently, sigma `1` always uses the base distribution, while sigma `0`
uses the exact configured mixture. Power `1` gives a linear transition; power
above `1` postpones alternative distributions toward cleaner states, and
power below `1` introduces them earlier. The choice remains independent for
every example in a batch.

For example:

```text
--ip_noise_distribution gaussian \
--ip_noise_distribution_mix localized_multiscale_gaussian:0.25 \
--ip_noise_distribution_mix_sigma_power 1.0
```

gives localized probabilities of 0%, 6.25%, 12.5%, 18.75%, and 25% at sigmas
1, 0.75, 0.5, 0.25, and 0 respectively. To transition all the way from 100%
Gaussian at sigma 1 to 100% localized at sigma 0, use
`--ip_noise_distribution_mix localized_multiscale_gaussian:1.0`.

This option requires both `--flow_model` and
`--ip_noise_distribution_mix`. The distribution is selected once per latent
example, not independently at every pixel.

This is more useful than adding another fixed accumulation curve: the existing
`power` already spans random-walk and coherent growth laws, whereas multiscale
noise changes the error geometry that the model must recover from.

Existing options remain active:

- `--input_perturbation_probability` applies perturbation independently per
  training example.
- `--input_perturbation_random_strength` samples a batch-level gamma uniformly
  between zero and the configured maximum.

## Example

```text
--flow_model \
--ip_noise_gamma 0.03 \
--flow_input_perturbation_mode accumulated_error \
--flow_input_perturbation_accumulation_power 0.5 \
--ip_noise_distribution gaussian \
--ip_noise_distribution_mix localized_multiscale_gaussian:0.25 \
--ip_noise_distribution_mix_sigma_power 1.0 \
--ip_noise_localized_blob_count 16 \
--ip_noise_localized_radius_min 2 \
--ip_noise_localized_radius_max 8 \
--ip_noise_localized_background_fraction 0.2 \
--ip_noise_localized_channel_rank 4 \
--input_perturbation_probability 0.5
```

Gamma is not directly transferable between `standard` and `accumulated_error`:
the former has state RMS `gamma*sigma`, while the latter approaches gamma near
the image endpoint. If the established standard setting is gamma `0.1`, a
useful accumulated-mode comparison is `0.05`, `0.075`, and `0.1`, with
probability `0.25` or `0.5`. Multiscale Gaussian fields retain the same global
latent RMS, but their coherent spatial components can have a larger perceptual
effect. Monitor unperturbed validation and generation; perturbed-state training
loss is not by itself a quality metric.

## Limitations

This is still a synthetic robustness distribution. Multiscale Gaussian fields
approximate spatial correlation, and the localized mode approximates sparse
regional errors, but neither learns the actual direction, anisotropy, spatial
frequency spectrum, or prompt dependence of errors produced by a particular
solver, CFG scale, and checkpoint. Gaussian accumulation is theoretically
motivated only when local errors are approximately zero-mean. Prompt-switch
and rollout diagnostics should still be used to verify improved recovery on
actual generated trajectories. A genuinely faithful distribution would
require collecting one-step or rollout residuals from the model and sampler
being deployed.



## Restrict perturbation to a sigma interval

Set `ip_noise_sigma_min` and/or `ip_noise_sigma_max` to apply perturbation only
inside an inclusive interval of RF sigma, from 0 (clean) to 1 (full noise):

```toml
flow_model = true
ip_noise_gamma = 0.1
ip_noise_sigma_min = 0.2
ip_noise_sigma_max = 0.8
```

Both bounds default to unset, preserving existing behavior. One bound is enough;
equal bounds select only that exact sigma. Bounds must be finite values in
`[0,1]`, minimum must not exceed maximum, and configured bounds require RF mode.
Aliases `input_perturbation_sigma_min/max` and
`flow_input_perturbation_sigma_min/max` work in CLI arguments and training TOML.
These bounds gate the perturbation, not timestep sampling. The base noise,
velocity target, timestep, schedule and per-example probability are unchanged.
They compose with all included non-spectral distributions and amplitude modes.
