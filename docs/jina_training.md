# SDXL RF training with Jina CLIP v2

These scripts train the SDXL UNet and/or Jina-to-SDXL text adapter for rectified-flow
models, including the raw 32-channel Flux 2 VAE layout. Jina's text tower stays
frozen. Both CLIP-L and CLIP-G may be absent from the input checkpoint.

## Installation and first run

Use a separate Python 3.12 environment. Install matching CUDA builds of PyTorch
and torchvision first. Then install:

```text
python -m pip install -r requirements-jina.txt
python -m pip install -r requirements-lycoris.txt
```

The second command is optional. SDPA is the baseline attention implementation;
xformers and flash-attention extensions are optional. Additional optimizers
require their own packages. Runtime dependency versions are pinned in
`requirements-jina.txt`.

Edit the model, VAE, adapter, image, and output paths in the examples before
running. Paths in configs are interpreted relative to the working directory;
run these commands from the repository root. Registered CLI aliases also work in
training TOML, including negative boolean flags with their correct polarity.
CLI values override TOML aliases; conflicting alias/canonical TOML values fail
clearly. Exported configs use canonical destination names:


```text
accelerate launch sdxl_train.py --config_file config_examples/jina/full.toml
accelerate launch sdxl_train_network.py --config_file config_examples/jina/lora.toml
accelerate launch sdxl_train_network.py --config_file config_examples/jina/lycoris.toml
```

Use an actual Flux 2 VAE directory or file, not a normal four-channel SDXL VAE.
Keep `vae_custom_scale` and `vae_custom_shift` consistent with the trained model;
the examples use the Mugen values 0.6043 and 0.0760. Stored NPZ latents remain in
the raw VAE coordinate system, before this training scale/shift.

Jina loads trusted model code. `llm_model_revision` and `llm_code_revision` pin
model assets and trusted code separately. Local model directories are supported;
cache their required nested trusted modules before using an offline environment.

## Selecting what trains

`adapter_jina = true` selects Jina conditioning and implies
`use_llm_as_text_encoder`. Defaults are adapter V3, existing explicit attention
projections, and valid-token cross-attention masks.

| Full training | Settings |
|---|---|
| UNet only | Positive `learning_rate`; `adapter_learning_rate = 0` |
| Adapter only | `learning_rate = 0`; positive `adapter_learning_rate` |
| Both | Both learning rates positive |
| V3 new modules only | Positive new-module LR, `train_jina_v3_new_modules_only = true`, and a compatible V2/V3 base |

`jina_v3_inherited_learning_rate` and `jina_v3_new_modules_learning_rate` override
the adapter LR for the inherited sequence path and new fusion/pooled path.
`jina_adapter_lr_healing_scheduler` uses linear/cosine decay, the separate
`lr_warmup_steps_jina`, and the normal decay/minimum-ratio controls.

A new V3 adapter can initialize without a checkpoint when it is trained. V2
requires a checkpoint. Frozen V3 and all adapter LoRA runs require a complete V3
checkpoint: a V2 warm start would leave new frozen modules untrained.

For legacy combined q/k/v weights, set `adapter_not_mha = true`. Explicitly
select `jina_adapter_version = 'v2'` for V2. The old positive flags remain
accepted. `no_jina_adapter_cross_attn_mask` is a compatibility opt-out; artist
libraries and caption-length bucketing require masks.

Jina tower training flags are rejected. Generic CLIP text-output caches are also
rejected, because conditioning must follow the processed caption of each batch.
DeepSpeed and the fused backward/optimizer-group modes are not supported by the
shared Jina trainer.

## Context length and precision

`max_token_length` accepts every integer from 1 through 1024 in Jina mode.
`jina_max_length`, when supplied, takes precedence. The default is 512.
This budget includes tokenizer special tokens. Token IDs are truncated first;
the batch's longest input is then padded to a multiple of 77 **before encoding**.
For example, full 512-token inputs pad to 539 and 1024-token inputs to 1078.
Padding is masked. Shorter batches need fewer positions. Ordinary CLIP training
retains its existing context-length restrictions.

`mixed_precision = 'bf16'` retains the original BF16 base-weight storage unless
`fp32_parameters_bf16_autocast = true` is set. That option loads/stores the UNet
in FP32 and leaves BF16 autocast enabled; it rejects full-BF16/full-FP16 and FP8
base modes. Adapter base parameters stay FP32. Jina remains frozen in BF16.
`jina_adapter_fp32` additionally disables autocast inside adapter computation.
`torch_compile_jina_adapter` compiles the adapter in place and preserves its
parameter identities and checkpoint keys; it cannot be combined with global
compilation. `pin_memory` enables page-locked training batches.

## LoRA and LyCORIS

The network defaults to both UNet and adapter. Select only one using
`network_train_unet_only` or `network_train_adapter_only`. The existing
`network_train_text_encoder_only` spelling also means adapter-only in Jina mode.
`text_encoder_lr` controls adapter LoRA; `unet_lr` controls UNet LoRA, with the
usual default learning-rate fallback.

`jina_adapter_lora_targets` is optional and defaults to `['*']`, selecting all
eligible adapter linears when adapter network training is enabled. A positive
`text_encoder_lr` does not require an explicit target list. Use
`jina_adapter_lora_targets` and `jina_adapter_lora_exclude` to narrow the selection
with shell-style globs. For example:

```toml
jina_adapter_lora_targets = ['seq_projection.*', 'attention_blocks.*']
jina_adapter_lora_exclude = ['*.k_proj']
```

Default targets cover eligible projection, attention, fusion, and MLP linears.
Standalone gates/depth embeddings, normalization parameters, and V2's fused
native attention pooler are excluded from ordinary LoRA. Matched paths are
logged. Enabled selections must contain trainable modules.

LyCORIS `full` resolves its input/output convolution and timestep aliases to the
native SDXL UNet names. `full-no-timestep` (also `full-no-timesteps`) removes the
shared timestep MLP and every ResNet timestep projection, preserving the other
full-preset targets and selected adapter targets. `full-no-shared-timestep`
(also `full-no-shared-timesteps`) excludes only the two shared timestep MLP
linears and retains all per-ResNet timestep projections. See
[preset details](lycoris_sdxl_targets.md). These preset names are LyCORIS-specific.

`network_weights` initializes or continues from a saved network. When changing
target coverage, create a fresh optimizer; `dim_from_weights` reconstructs the
modules present in the saved file. Preserve the matching base UNet and adapter
when applying or merging network weights. Network metadata records the encoder,
adapter version/reference, and resolved adapter targets.

## Captions, artist libraries, and local archives

Choose a starting dataset config:

- [Plain NLP](../config_examples/jina/dataset-nlp.toml): `caption_format = 'nlp'`
  preserves multiline text with any basename. `auto` retains source-format
  recognition; `tags` explicitly uses ordinary tag processing.
- [Merged captions](../config_examples/jina/dataset-merged.toml): weighted modes,
  composites, field selection, and optional visual-field cleanup.
- [Local latent archives](../config_examples/jina/dataset-latent-tar.toml): use
  a local `.tar` or a directory of tar/JSONL pairs.

Subset settings override dataset settings, which override `[general]`, with
training arguments/defaults as fallback. Explicitly configure merged NLP mode
weights: the historical defaults primarily select Booru modes. Selection weights
choose a candidate; section dropout acts after that choice. Full-caption dropout
removes everything. See [merged NLP](merged_nlp_captions.md) and
[optional policies](merged_caption_opt_in.md).

`natural_language_caption_loss_weight` scales NLP sample losses. NLP filters,
artist dropout/balancing, protected/anatomy tags, extra tags, sparse/brief modes,
and structured one-field/select-N variants are included. `remove_filter` rules
filter samples before DreamBooth dataset registration.

Preview final captions without models or CUDA:

```text
python tools/preview_dataset_captions.py --dataset-config config_examples/jina/dataset-merged.toml --output-dir caption-previews --samples-per-image 5 --seed 42
python tools/pack_latents_tar.py /path/to/npz /path/to/new-latents.tar
```

Preview output must be new/empty. Packaging preserves complete merged containers
in each JSONL `caption` string. It does not sample caption modes or upload data.
Archives are read directly without extracting members. Stale offsets, duplicate
members, incompatible shapes, and incomplete metadata fail with context.

For artist conditioning, set `enable_artist_conditioning_library = true` on
selected subsets. Each subset can set a literal `artist_tag_format` containing
exactly one `{artist}` placeholder. The default is `'@ {artist}'`; examples are
`'@{artist}'`, `'by the artist: {artist}'`, and `'artist[{artist}]'`. A tag must
occupy a field at the start, after a comma/newline, or after a completed sentence.
Use `'@{{{artist}}}'` to match literal braces, such as `@{Artist Name}`.
Names may contain spaces and dots. Ordinary prose is not matched unless it uses
the configured field template. Templates cannot contain commas or newlines.
The same setting drives training, previews, repeat balancing, dataset scanning,
and sample-prompt extraction. Enabled subsets can use different templates.

```toml
[general]
enable_artist_conditioning_library = true
artist_tag_format = 'by the artist: {artist}'
caption_tag_dropout_rate = 0.15
# Unset artist_tag_dropout_rate follows each subset's caption_tag_dropout_rate.

[[datasets]]
resolution = 1024
batch_size = 1
[[datasets.subsets]]
image_dir = '/path/to/images'
caption_extension = '.txt'
artist_tag_dropout_rate = 0.0 # Retain artists while other tags can drop.
```

Artist fields receive **one** artist dropout decision. An explicit
`artist_tag_dropout_rate` overrides ordinary tag dropout for artists, including
merged-caption section/tag/sentence dropout. When absent, it follows the subset's
`caption_tag_dropout_rate`. Full-caption dropout still removes everything;
selection of merged modes/fields still controls which artists are eligible.
`keep_artist_tags` (also `keep_artist_tag`) is a deprecated, unnecessary
compatibility flag. Artist dropout works the same with it omitted.

To use a prebuilt library, supply `artist_conditioning_library_path`. Surviving
artist fields are removed from Jina text, looked up, and appended as CLIP content
rows after valid Jina tokens. Jina pooled conditioning is preserved. The library
stays on CPU; only selected rows move to the accelerator. Missing artists fail
unless `artist_conditioning_allow_missing` is explicitly enabled. Optional
`artist_conditioning_consolidate` includes compatible inference sidecars in a
training snapshot.

Both `sdxl_train.py` and `sdxl_train_network.py` can create a library before
loading the training models. Supply either:

- `--artist_conditioning_sdxl_model_path /path/to/clip-equipped-sdxl.safetensors`
- Both `--artist_conditioning_clip_l_path /path/to/clip-l` and
  `--artist_conditioning_clip_g_path /path/to/clip-g`. Each path can be a local
  Hugging Face directory or a `.safetensors` tower file in HF/original SDXL format.

The artist CLIP source is independent of the training checkpoint, which may be
CLIP-free. Startup scans raw captions in enabled dataset-config subsets,
including all merged sections, ordinary JSON metadata, standalone `metadata.jsonl`
records, and captions in local tar/JSONL datasets. Discovery applies no dropout
and consumes no caption RNG. Standalone JSONL records require `filename` and may
include `caption`, `tags`, and `train_resolution`/`bucket_reso`; relative filenames
resolve under `image_dir`, or beside the metadata file if `image_dir` is omitted.

With `artist_conditioning_library_path`, startup encodes only missing names and
preserves existing rows, dtype, prompt format, and auxiliary tensors such as the
Comfy baseline. Without it, startup creates a library. Output defaults to a unique
`artist-conditioning-*.safetensors` plus JSON manifest in `output_dir`; set
`artist_conditioning_library_output_path` to choose a new destination. Existing
files are never overwritten by training. If all artists already exist, startup
reuses the supplied library without loading CLIP. Rank zero builds the library
and shares the resulting path or failure with the other processes. CLIP models
are released before Jina/UNet loading.

`artist_conditioning_batch_size` defaults to 32; `artist_conditioning_device`
defaults to `auto`. `artist_conditioning_prompt_format` controls the **CLIP prompt**
with `{name}`, independently of the dataset's `{artist}` tag template. It defaults
to the existing library's format, or `'{name}'` for a new library. Extending with a
checkpoint retains the exporter's source-compatibility checks. Separate tower
sources are recorded in the manifest; use towers matching the existing library
when extending it. Comfy sidecar additions require consolidation first.

```text
accelerate launch sdxl_train_network.py --config_file config_examples/jina/lora.toml --dataset_config config_examples/jina/dataset-artists.toml --artist_conditioning_clip_l_path /models/clip_l.safetensors --artist_conditioning_clip_g_path /models/clip_g.safetensors
```

Artist library exports strip machine-local paths from source provenance,
including nested separate-tower sources and legacy source fields, without
modifying the supplied input library. Checkpoint filenames and compatibility
information remain available.

To extract a standalone artist list without loading models:

```text
python llm_adapter_lib/jina/extract_caption_artists.py --input_path /data/captions --output_path /data/artists.txt --recursive --artist_tag_format "by the artist: {artist}"
```

This helper scans ordinary caption files and merged `trigger`/`tags` sections,
ignoring merged NLP prose. Training startup discovery scans enabled datasets
through the loaded dataset interface as described above.

The standalone export/extension utility,
`llm_adapter_lib/jina/export_sdxl_artist_conditioning.py`, also accepts
`--clip_l_path` plus `--clip_g_path` instead of `--sdxl_model_path`.

`enable_caption_length_bucketing` groups nearby shuffled captions by estimated
padded length within each resolution bucket. It preserves membership, repeats,
and epoch length. `caption_length_cache_dir`, `caption_length_scan_workers`,
`caption_length_scan_batch_size`, and `caption_length_bucket_window_batches`
control persistent estimates and startup scanning.

## Latent DINO and pyramid noise

An optional frozen V2 latent-DINO encoder can add patch/CLS perceptual loss
on `x0_hat = x_sigma - sigma * predicted_velocity`. Set `latent_dino_encoder`
and a positive `latent_dino_weight` in either trainer's config; zero is the
default and loads no encoder. It supports full finetuning, built-in LoRA, and
LyCORIS, with UNet and/or adapter training. Only model gradients flow through
the frozen predicted-feature branch. Actual RF sigmas control the schedule and
exclusive upper cutoff; model scale/shift are undone before the encoder applies
its own checkpoint normalization. Alpha masks and masked loss are unsupported.
See [loss options](latent_dino_lora_loss.md),
[the combined example](../config_examples/jina/lora-latent-dino.toml), and
[standalone V2 encoder training](latent_dinov3.md).

`multires_noise_iterations > 0` enables pyramid training noise. The optional
`multires_noise_probability` (default 1) selects examples; inclusive
`multires_noise_sigma_min/max` bounds restrict selection by final RF sigma,
after timestep shifts and OT. Both the interpolated input and velocity target
use the selected endpoint. This differs from input-only perturbation. Default
unset iterations disable it; no bounds and probability 1 preserve the legacy
pyramid algorithm and RNG sequence. See [pyramid controls](multires_noise.md).

## RF controls, previews, and outputs

Discrete RF timestep conditioning remains the default. Opt in to exact floating
conditioning with `flow_continuous_timesteps = true`. Full-noise endpoint
injection defaults to zero; use `flow_full_noise_ratio = 0.001` to reproduce
the experimental one-bin endpoint probability at 1000 timesteps.

The four distributions, mixtures/fronted samples, shifts, cutoff/rescale, custom
bands, and smoothing are described in [timestep sampling](flow_timestep_sampling.md).
`flow_ot_cost = 'squared_euclidean'` selects unconditional squared-distance OT
with `flow_use_ot = true`; cosine remains the default. Non-spectral input-only
perturbation settings are described [here](flow_input_perturbation.md), including
[per-sample amplitudes](input_perturbation_amplitude.md). Perturbation leaves the
supervised velocity target unchanged.

Set `sample_prompts` to the [JSON example](../config_examples/jina/sample-prompts.json)
and select `sample_every_n_steps` or `sample_every_n_epochs`.
`sample_at_first` adds an initial preview. `sample_sampler = 'auto'` selects RF
Euler in Jina mode; `flow_heun` is also supported. `sample_flow_shift` defaults
to 1. Training-time sampling bands do not define the inference schedule.
Previews use active network weights, CFG, masks, artist conditioning when a
library is configured, and the configured VAE scale/shift. Prompt encoding does
not apply stochastic dataset dropout. RNG, model modes, and VAE placement are
restored after previews.

Step, epoch, and final saves include each trained component. Full training writes
CLIP-free UNet/VAE checkpoints and separate `llm_adapter-*.safetensors` files.
LoRA/LyCORIS writes network files. Keep the base Jina model/revision and matching
adapter with the result. Oversized network metadata is reduced automatically:
caption-frequency maps first, then optional metadata, retaining loading-critical
information and a reduction marker. Unrelated save errors still propagate.

Epoch checkpoint retention is supported by the shared Jina trainer for full
training, built-in LoRA and LyCORIS:

```toml
save_every_n_epochs = 1
save_last_n_epochs = 3
# Optional training-state saves:
# save_state = true
# save_last_n_epochs_state = 2
```

`save_last_n_epochs` keeps the most recent N **epoch checkpoints**, with the final
checkpoint retained separately. For example, saving every two epochs with a
limit of two retains epochs 4 and 6 after epoch 6. Full-training UNet/adapter
components are pruned together by epoch. Omit the limit to keep every epoch save;
configured limits must be positive integers.

When `save_state=true`, epoch state directories use the same limit unless
`save_last_n_epochs_state` explicitly overrides it. The model and state limits
are independent. Final/step checkpoints and their states are unaffected.
Cleanup runs on the main process after the current checkpoint and any requested
training state have saved successfully. It matches only the active checkpoint
prefixes in the output directory; unrelated names, redirected paths and epoch
numbers later than the current training position are left alone.

`save_state` saves Accelerate model/optimizer/scheduler/RNG state and training
progress. Resume with `resume = '/path/to/model-step-0000100-state'`.
`max_train_steps` is the cumulative target. Keep network selection, model
architecture, optimizer groups, frozen base references, and dataset geometry
consistent. Worker randomness can differ after restart.

For a real-checkpoint smoke run, edit the examples, then override:

```text
accelerate launch sdxl_train_network.py --config_file config_examples/jina/lora.toml --max_train_steps 2 --save_every_n_steps 1 --sample_prompts config_examples/jina/sample-prompts.json --sample_every_n_steps 1
```

Verify the two sample images, step/final network files, state directory, and a
continuation with `--resume` and `--max_train_steps 3` before a long run.


## Checkpoint storage precision

To produce a separate FP16 or BF16 safetensors copy while preserving tensor
names, integer tensors and metadata:

```text
python tools/convert_checkpoint_precision.py /models/model.safetensors --dtype bf16 --output /models/model_bf16.safetensors
```

The converter streams one tensor at a time on CPU, rejects non-finite converted
values and never overwrites the input or an existing destination. It changes
checkpoint storage precision; training parameter dtype remains controlled by
the training precision arguments.

