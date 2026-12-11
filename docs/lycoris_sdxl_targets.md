# LyCORIS targets for the original-format SDXL U-Net

`sdxl_train_network.py` automatically resolves explicit Diffusers-style U-Net
targets in the selected LyCORIS preset to this repository's SDXL module names.
This also applies to the rectified-flow U-Net with 32-channel Flux2 VAE latents.

| Preset target | Native SDXL target |
|---|---|
| `conv_in` | `input_blocks.0.0` |
| `conv_out` | `out.2` |
| `time_embedding.linear_1` | `time_embed.0` |
| `time_embedding.linear_2` | `time_embed.2` |

The original `full` preset covered 49 of 51 convolutions: it included ResNet,
downsample, and upsample convolutions but missed the input stem and output
head. The resolved preset covers all 51. It also includes the two shared time
MLP linear layers. All 17 per-ResNet `emb_layers.1` projections were already
covered through the `ResnetBlock2D` class target.

For standard SDXL, the time path is:

```text
sigma / timestep
  -> fixed sinusoidal features (no trainable parameters)
  -> time_embed.0 -> SiLU -> time_embed.2
  -> add label_emb(pooled text + size/crop metadata)
  -> 17 ResNet emb_layers.1 projections
```

The separate two-layer `label_emb` MLP is outside the default full preset's
targets. This alias fix does not add pooled conditioning targets or custom
timestep scalers/gates. Direct scalar/gate training remains controlled by its
existing arguments and checkpoint sidecars.

Only aliases already requested by the selected preset are resolved. In
particular, `attn-only` remains attention-only, `full-lin` adds only the two
shared time linear layers, and `unet-convblock-only` adds only the two missing
convolutions. Regex/fnmatch modes, wrapper prefixes, per-name rank/algorithm
overrides, and Jina preset composition are supported. Built-in presets are
cloned rather than modified in place.

For the V3 Jina + full-preset configuration with `train_norm=True`, expect
1047 U-Net modules (792 LoCon + 255 Norm) and 42 adapter modules during
construction. The combined construction table is therefore 834 LoCon + 255
Norm. With `--network_train_unet_only`, those 42 text-adapter modules are
discarded before optimizer setup and checkpoint export.

Warnings about V2-only `attention_pooler`/`pooled_projection` targets and module
classes from other architectures can still appear. They are independent of
the four resolved U-Net aliases.

## Full coverage without the shared timestep MLP

Use `full-no-shared-timestep` (also `full-no-shared-timesteps`) for the same
targets as `full`, excluding only `time_embed.0` and `time_embed.2`:

```text
--network_module lycoris.kohya
--network_dim 64 --network_alpha 64
--network_args "preset=full-no-shared-timestep" "algo=locon" "conv_dim=8" "conv_alpha=8"
```

All 17 per-ResNet `emb_layers.1` projections remain targeted. Convolutions,
attention/feed-forward layers, normalization selection, and Jina adapter targets
retain the full preset's coverage and settings. The ResNet class targets are
preserved. With the `train_norm=True` configuration above, this removes only two
U-Net modules: 1045 total (790 LoCon + 255 Norm).

| Preset | Shared timestep MLP | Per-ResNet timestep projections |
|---|---|---|
| `full` | Included | Included |
| `full-no-shared-timestep` | Excluded | Included |
| `full-no-timestep` | Excluded | Excluded |

## Full coverage without timestep projections

Use the SDXL-specific `full-no-timestep` preset to retain the full preset's
other targets while excluding all 19 learned timestep projections:

```text
--network_module lycoris.kohya
--network_dim 64 --network_alpha 64
--network_train_unet_only
--network_args "preset=full-no-timestep" "algo=locon" "conv_dim=8" "conv_alpha=8"
```

This excludes `time_embed.0`, `time_embed.2`, and all 17 ResNet
`emb_layers.1` projections. It retains all 51 convolutions, the attention
and feed-forward projections, and normalization targets when `train_norm=True`.
The selected algorithm and convolution options still determine which of those
targets actually receive trainable adapters. The separate `label_emb` MLP
retains the full preset's existing coverage (untargeted by default), and the
Jina adapter target list is unchanged. Custom timestep scalers/gates trained
through separate arguments remain controlled by those arguments.

With the same `train_norm=True` configuration described above, this produces
1028 U-Net modules (773 LoCon + 255 Norm), exactly 19 fewer than `full`.

The implementation expands the full preset's eligible modules to exact paths
before excluding the timestep projections. Removing only the shared time MLP
names would leave the ResNet time projections targeted, because LyCORIS
recursively includes children of `ResnetBlock2D`.

## Convolution rank and alpha

For LyCORIS `algo=locon`/`algo=lora`, a full preset does not require explicit
convolution arguments. In the supported LyCORIS implementation, omitted
`conv_dim` defaults to `network_dim`, and omitted `conv_alpha` defaults to
`network_alpha`. The added 3x3 input/output convolutions follow those same
rules as the existing convolutions.

Pass `conv_dim=0` explicitly to disable 3x3 convolution adapters. 1x1
convolutions can still use the linear rank. `conv_alpha` controls scaling;
setting it to zero does not disable convolution adapters (LyCORIS uses the
rank as the effective alpha in that case). The SDXL alias fix and the new
preset preserve these upstream settings without adding an implicit opt-in.

## Continuing an older LoRA

The new modules use native checkpoint keys such as
`lora_unet_input_blocks_0_0.lora_up.weight` and
`lora_unet_time_embed_0.lora_up.weight`. Existing target names are unchanged.
For a normal new network initialized with `--network_weights`, the four new
modules start with zero contribution while the previous weights are loaded.

An optimizer-state resume requires the same parameter set as the saved run;
initialize a new run from LoRA weights when adding the new targets. Also,
`--dim_from_weights` reconstructs only modules present in the input LoRA file,
so it will retain an older file's original coverage. Omit it and supply the
desired rank/alpha to expand the target set.
Similarly, omit `--dim_from_weights` when switching an existing LoRA to
`full-no-timestep` or `full-no-shared-timestep`, so the preset can determine the new module set. An exact
optimizer-state resume from a full-preset run will not match the reduced set.


`full-no-timesteps` is accepted as an alias for `full-no-timestep`.
