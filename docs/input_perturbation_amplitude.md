# Per-sample input perturbation amplitude

Append these options to an existing IP configuration:

```text
--ip_noise_amplitude_mode uniform_energy
--ip_noise_amplitude_spread 0.75
```

Remove `--ip_noise_gamma_random_strength` (and its alias). Combining the legacy
random-strength flag with either new amplitude mode is rejected. The default
amplitude mode is `fixed`, preserving existing behavior and RNG consumption.
The new mode works with all existing IP distributions and mixtures through the
shared utility used by full, adapter, and network training. It does not change
the supervised target.

For every example independently, draw `u ~ Uniform(0,1)` and use

`m = sqrt(1 + spread*(2*u-1))`.

One multiplier is shared across all channels and positions of that example.
It has `E[m²]=1`; thus nominal expected perturbation energy matches fixed gamma
before sigma capping. This is a bounded experimental radius distribution, not
a fit to the few captured prompts. Spread must be finite and in [0,1].

| Spread | Multiplier range |
|---|---|
| 0 | 1 (fixed-amplitude control) |
| 0.5 | about 0.707–1.225 |
| 0.75 | 0.5–about 1.323 |
| 1 | 0–about 1.414 |

The spread changes **squared amplitude**, not amplitude directly. At 0.75 and
gamma=0.1, gamma*m ranges from 0.05 to approximately 0.1323 before the sigma
schedule. Gamma is no longer a maximum sampled amplitude in this mode.

The separate `ip_noise_gamma_probability` still controls whether an example
is perturbed. It supplies clean examples; amplitude variation does not replace it.

## Sigma cap

For `capped_accumulated_error`, variation is applied **before** the cap:

`a_i(sigma) = min(gamma*m_i*(1-sigma)^power, k*sigma)`.

The implementation reconstructs the uncapped envelope before capping; it does
not multiply an already capped envelope by m.
The cap bounds nominal RMS scale, not individual Gaussian values or local peaks.

Cap clipping reduces expected energy relative to the fixed nominal envelope.
Once that fixed envelope equals the cap, no nonconstant bounded random amplitude
can retain the same second moment while staying below the same cap. Variation
therefore becomes weaker and can disappear at low sigma. Both endpoints remain
unperturbed in the capped accumulated mode.

## Matched experimental control

For a fixed-amplitude control matched on expected energy **after capping**, use:

```text
--ip_noise_amplitude_mode uniform_energy_rms_control
--ip_noise_amplitude_spread 0.75
```

This uses `sqrt(E[a_i(sigma)²])` at each sigma instead of a random amplitude. It
keeps the same spread setting because that defines the distribution being
matched. Its scalar amplitude is fixed at a given sigma, not across all sigmas.
For uncapped schedules it equals the usual nominal strength.

Both new modes consume the same number of amplitude RNG draws, even in control
mode or at spread=0. With otherwise identical settings/seeds, this preserves
subsequent field-sampling RNG for paired comparisons. The old `fixed` mode
consumes no amplitude draws and preserves legacy seeded behavior.

The post-cap expectation is calculated analytically for `m² ~ Uniform(1-v,1+v)`.
The visualization reports both one example's sampled strength and the population
`sqrt(E[a²])`. It also writes `amplitude_distribution.png`, conditional on IP
being applied. Application probability p multiplies population energy by p
(population RMS by sqrt(p)). Normalized structured fields have the specified
RMS; iid Gaussian fields have additional finite-sample RMS variation.

The legacy random-strength flag draws **one scalar for the whole batch** from
Uniform(0,gamma). It has expected squared strength gamma²/3. The new mode draws
one scalar per example and avoids that automatic threefold energy reduction
before capping. Both behaviors remain available.

