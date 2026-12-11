> This guide applies to `sdxl_train.py` and `sdxl_train_network.py`. Continuous conditioning requires `--flow_continuous_timesteps`; omitted full-noise injection defaults to zero.

# Custom Rectified Flow timestep sampling

Use `--flow_custom_timestep_bands` to reserve samples near either end, at exact
endpoints, or anywhere else without changing the mean, standard deviation, or
shift of your base distribution. It works with `logit_normal`,
`logit_normal_uniform`, `logit_normal_fronted`, and `uniform`; a new distribution
name is not needed.

Available through `sdxl_train.py` and `sdxl_train_network.py`.

## Syntax

Pass one or more `MIN:MAX:RATIO[:POWER]` entries after the flag:

```text
--flow_custom_timestep_bands 0.95:1:0.2:2 0:0.05:0.1
```

| Field | Meaning |
| --- | --- |
| `MIN`, `MAX` | Final sigma bounds, with `0 <= MIN <= MAX <= 1`. Timesteps are `T = sigma * num_train_timesteps`. |
| `RATIO` | Per-example probability of selecting this band before full-noise endpoint injection. All band ratios together must be at most 1. |
| `POWER` | Optional positive shape parameter, default 1. At 1 the band is uniform; above 1 favors `MAX`; below 1 favors `MIN`. |

Equal bounds select that exact sigma: `1:1:0.05` reserves 5% at `T=t_max`,
and `0:0:0.05` reserves 5% at `T=0`, before endpoint injection. A band can also
select an exact interior timestep. All values must be finite.

The shape is `sigma = MAX - (MAX - MIN) * U**POWER`, with `U` uniform in
`[0, 1)`. For example, `POWER=2` puts the band's mean two thirds of the way
from `MIN` to `MAX`. Use `POWER=0.5` for the corresponding bias toward `MIN`.
Use an equal-bounds band or `--flow_full_noise_ratio` to assign an explicit
probability to an exact endpoint; a continuous band does not reserve endpoint
probability, although floating point rounding can produce endpoint values.

## Keep logit-normal and add high-end coverage

```text
--flow_timestep_distribution logit_normal --flow_logit_mean 0 --flow_logit_std 1 --flow_custom_timestep_bands 0.95:1:0.2:2 --flow_full_noise_ratio 0.05
```

First draw from logit-normal, apply any configured shift, then replace 20% of
samples with custom draws in `[0.95, 1]` biased toward 1. Finally, independently
replace 5% of samples with exactly `sigma=1`.

The resulting mixture weights are 76% base distribution, 19% custom high-end
band, and 5% injected pure-noise endpoint. With 1,000 training timesteps, the
custom band spans `T=950` to `T=1000`. The base distribution can also naturally
sample inside that band, so total coverage there can exceed the reserved share.

## Keep a logit-normal/uniform mixture and add both ends

TOML configuration:

```toml
flow_timestep_distribution = "logit_normal_uniform"
flow_logit_mean = 0.0
flow_logit_std = 1.0
flow_uniform_mix_ratio = 0.5
flow_custom_timestep_bands = [
    "0.95:1:0.20:2",   # 20% near the high end, biased toward 1
    "0:0.05:0.10:0.5", # 10% near the low end, biased toward 0
]
flow_full_noise_ratio = 0.05
```

Before endpoint injection, 70% retains the original 50/50 base mixture:
35% logit-normal, 35% uniform, 20% custom high-end, 10% custom low-end.
After the 5% endpoint injection, these become 33.25%, 33.25%, 19%, and 9.5%,
plus 5% at exactly `T=t_max`.

A whitespace-separated string is also accepted in TOML:

```toml
flow_custom_timestep_bands = "0.95:1:0.20:2 0:0.05:0.10:0.5"
```

## Exact band shares with endpoints included

To express every component in the band list and avoid a later endpoint
replacement, set `flow_full_noise_ratio = 0`:

```toml
flow_timestep_distribution = "logit_normal_uniform"
flow_uniform_mix_ratio = 0.5
flow_custom_timestep_bands = [
    "0.95:1:0.20:2", # 20% continuous high-end band
    "0:0.05:0.10",  # 10% uniform low-end band
    "1:1:0.05",     # 5% exactly T=t_max
    "0:0:0.02",     # 2% exactly T=0
]
flow_full_noise_ratio = 0.0
```

The remaining 63% uses the configured base distribution. A total band ratio of
1 replaces the entire base distribution. These are probabilities over training
examples, not fixed counts within each minibatch. Overlapping bands keep their
individual selection probabilities; each example selects at most one band.

## Smooth transitions into the base distribution

A hard band starts adding density immediately at its lower bound and stops
at its upper bound. To remove those jumps at interior bounds, add
`--flow_custom_timestep_smoothing FRACTION`. The fraction is in `[0, 0.5]` and
defaults to `0` (the original hard-band behavior).

For example, keep this base configuration:

```text
--flow_timestep_distribution logit_normal_uniform --flow_uniform_static_ratio 1.0 --flow_logit_mean 1.0 --flow_logit_std 1.0 --flow_uniform_mix_ratio 0.70
```

Then add:

```text
--flow_custom_timestep_bands 0.95:1.0:0.05:1.0 --flow_custom_timestep_smoothing 0.2
```

The added density starts at zero at `0.95` and rises smoothly across
`0.95` to `0.96` (`0.2 * 0.05 = 0.01` in sigma, or 10 timesteps for a
1,000-timestep scheduler). Its first derivative also joins smoothly at `0.95`.
The total continuous density therefore joins the retained base distribution
without a step or a corner. The smoothing applies to every custom band.

| Smoothing | Transition for the `[0.95, 1]` band |
| --- | --- |
| `0` | Hard start at `0.95` |
| `0.1` | Smooth rise from `0.95` to `0.955` |
| `0.2` | Smooth rise from `0.95` to `0.96` |
| `0.5` | Broader smooth rise from `0.95` to `0.975` |

![Density comparison using the example base distribution](images/flow_timestep_smoothing.png)

The band still gets 5% of draws before endpoint injection; smoothing does not
leak samples outside `[0.95, 1]`. Since that probability is preserved, reducing
density near the join increases it elsewhere in the band. For `POWER=1`, the
added density is constant after the lower transition. For other powers, it
continues to follow a smoothed version of the chosen shape.

Only interior bounds are tapered. A `[0, 0.05]` band tapers toward zero at its
upper boundary; a `[0.4, 0.6]` band tapers at both boundaries. A bound at exactly
`sigma=0` or `sigma=1` stays fixed, preserving coverage at the physical ends.
Exact-sigma bands such as `1:1:0.05` are unchanged, and `[0, 1]` has no interior
boundary to smooth. Explicit endpoint probability masses remain discrete;
smoothing addresses the continuous band density.

TOML equivalent:

```toml
flow_custom_timestep_bands = ["0.95:1.0:0.05:1.0"]
flow_custom_timestep_smoothing = 0.2
```

The implementation samples an inward offset for each interior edge, then
draws from the resulting narrower band using the existing `POWER` formula.
Each offset is `FRACTION * (MAX - MIN) * (U1 + U2) / 2`, where `U1` and `U2`
are independent uniform draws. The triangular offset density makes the added
band density and its first derivative vanish at the original interior bounds,
including when `POWER > 1`. This is an exact sampling construction with no
numerical CDF approximation or rejection loop. The transition ends at one
offset width from the original edge; samples always remain inside the original
band.

## Truncate and rescale the base distribution

Enable `--flow_cutoff_rescale` and set `--flow_cutoff_sigmas C` to condition the
existing base distribution on `sigma <= C`, then stretch the retained interval
back to the full training range with `sigma_train = sigma / C`.

```text
--flow_timestep_distribution logit_normal_uniform --flow_uniform_mix_ratio 0.01 --flow_uniform_static_ratio 1.0 --flow_logit_mean 1.09 --flow_logit_std 0.95 --flow_cutoff_rescale --flow_cutoff_sigmas 0.95
```

This preserves the current `sigma = sigmoid(logit)` direction: positive logit
means favor noisy inputs. There is no `1 - sigma` inversion. For cutoff 0.95,
original sigma 0.475 maps to training sigma 0.5, and the retained interval
`[0, 0.95]` maps to `[0, 1]`. Values above 0.95 are excluded from the source
distribution; they are not clamped to 0.95 or piled up at training sigma 1.

The cutoff must be finite and in `(0, 1]`; its default is 1 (no change).
Setting the cutoff alone does not enable the feature. Disabling the feature,
or using cutoff 1, preserves existing samples and random-number usage.

The cutoff applies to the entire base mixture, including uniform or fronted
components. Their weights are renormalized according to the mass each retains.
A uniform distribution remains uniform after truncation and rescaling.
A fronted component entirely above the cutoff is removed; if no probability
mass remains, sampling raises an error. Numerically unrepresentable logit-normal
tails also raise an error instead of repeatedly rejecting samples.

TOML equivalent:

```toml
flow_cutoff_rescale = true
flow_cutoff_sigmas = 0.95
```

Available through the two SDXL training entrypoints. Shifting,
custom bands, and exact full-noise injection apply afterward. Custom band
bounds and endpoint probabilities therefore keep their existing meanings.

## Ordering and compatibility

1. Sample the configured base distribution, including its uniform/fronted mix;
   when cutoff/rescale is enabled, condition on `sigma <= C` and divide by `C`.
2. Apply static or resolution-dependent timestep shifting, if configured.
3. Select a custom band (with optional boundary smoothing) or retain the shifted base sample.
4. Apply the existing `flow_full_noise_ratio` endpoint injection.
5. Use the same final sigma for noising, continuous timestep conditioning, and
   sigma-dependent losses.

Custom bounds describe the actual training sigma after shifting. For example,
`0.95:1` stays in the final 5% even when `flow_uniform_static_ratio` changes.
Only the retained base samples are affected by that shift.

When the endpoint injection probability is `p` and a band ratio is `q`, its
final mixture weight is `(1-p)*q`. Exact sigma=1 bands add their own endpoint
mass to the injected mass. Without an explicit `flow_full_noise_ratio`, the
existing default remains `1/num_train_timesteps` (0.001 for 1,000 timesteps).

Omitting custom bands preserves existing sampling and random-number usage.
Zero-ratio bands also do nothing. Pre-sampled sigmas/timesteps retain their original values. Training bands do not alter the RF preview schedule.
Smoothing defaults to zero, preserving the original custom-band sampling and
random-number usage unless explicitly enabled.
