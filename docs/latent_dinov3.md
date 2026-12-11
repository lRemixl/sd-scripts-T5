# DINOv3 V2 features from cached FLUX.2 latents

The latent-DINO encoder supports only **V2**. Fresh training,
checkpoint loading and exact resume all use V2. V1 checkpoints and migration
are not supported.

`train_latent_dinov3.py` trains a reusable clean-latent feature encoder,
independent of SDXL and prompts. Inference needs only PyTorch and safetensors;
DINOv3 and the VAE are preparation-time dependencies. The standalone trainer
uses one CUDA GPU or CPU, with fp32, bf16, or CUDA fp16. Do not launch it with
multiple torchrun/accelerate processes. Optional online training runs the two
frozen preparation models on the fly. For use inside SDXL training, see
[the frozen RF perceptual loss](latent_dino_lora_loss.md).

## V2 architecture and feature contract

```text
raw [B,32,H/8,W/8] FLUX.2 posterior latents
  -> checkpoint scalar normalization -> local convolution stem, stride 2
  -> dense patch features + normalized positions
       | bounded pooled context + CLS -> context Transformer/readouts
       | spatial memory at 8/16/32 scales + learned full-dense summaries
       + gated detail cross-attention -> patch head
            final dense sequence -> gated CLS readout -> CLS head
```

Default width 512 and teacher dimension 768 give **29,033,986 parameters**.
The teacher dimension is detected during preparation. Dense features preserve
the full patch grid and rectangular aspect ratio. Only context/memory are
pooled; no full self-attention over the combined dense and memory sequence is
required. Scale banks preserve aspect ratio, never upscale features, and omit
repeated effective grids. Learned summaries read all dense local patches.
The separate CLS readout attends to final dense features.

At 1024x1024, the dense sequence has 4,096 patches and detail memory has at
most 1,408 tokens. Cross-attention cost depends on both lengths; benchmark the
resolution and batch size intended for training.

- `--encoder_version v2` is optional; V2 is the only accepted version.
- `--width`, `--heads`, `--context_depth`, `--readout_depth`, and
  `--context_grid` control the main architecture.
- `--v2_context_grids 8 16 32` sets increasing spatial memory grids.
- `--v2_summary_tokens 64` sets full-dense pooling queries.
- `--v2_readout_depth 1` sets gated detail readout depth.
- `--v2_mlp_ratio 2` sets expansion in the detail branches.

The detail and CLS gates initialize to zero in fresh models. Initially the
gates receive the branch-learning signal; branch weights begin learning as
gates move away from zero. All backbone and branch parameters are trainable.

## Continue from a V2 encoder

```powershell
python train_latent_dinov3.py train --cache_manifest "D:/cache/latent-dino/manifest.json" --output_dir "D:/outputs/latent-dino-v2" --init_from "D:/models/latent-dinov3-v2.safetensors" --learning_rate 0.00005 --warmup_steps 200 --max_train_steps 10000 --gradient_checkpointing
```

`--init_from` loads a complete V2 checkpoint with a fresh optimizer. Use
`--resume` with a V2 `.state.pt` file for exact optimizer/schedule/RNG resume.
Checkpoint architecture and normalization remain fixed when loading; resizing
branches and incomplete checkpoints are rejected. Prepared feature caches are
independent of encoder architecture and can be reused when their provenance
and feature contracts match.

```python
from library.latent_dinov3 import LatentDINOEncoder

model = LatentDINOEncoder.from_pretrained("latent-dinov3-v2.safetensors")
model.save_pretrained("v2-copy.safetensors")
```

The predicted features are the selected DINOv3 ViT's final normalized patch and
CLS tokens, before any task-specific classifier. Register tokens are excluded.
The patch grid preserves row-major order and rectangular aspect ratios. The
heads predict raw teacher vectors, not unit-length vectors; apply L2
normalization for cosine retrieval. `features` also exposes the student's dense
internal representation for downstream adapters.

The input contract is raw, unpacked, **32-channel, stride-8** VAE latents.
FLUX.2's packed 128-channel/BN-normalized diffusion input is a different space
and is rejected. Defaults `(raw - 0.0760) * 0.6043` are this repository's SDXL
scalar convention, stored in the student checkpoint. They are not a replacement
for FLUX.2's channel-wise normalization. Pass raw tensors; normalization occurs
inside the student exactly once. This trainer does not validate or change the
normalization used elsewhere in your diffusion pipeline.

Only **clean latents** are supervised. There is no diffusion timestep. A frozen
trained encoder remains differentiable with respect to its input, so it can
later provide a perceptual loss on a predicted clean latent. That does not
establish reliable behavior on noisy latents or adversarial predictions.
DINO features also retain style, layout, and background information; character
disentanglement still belongs in the downstream task's data/objective.

## Alignment checks and visualization

Image-only preparation and online training share `canonical_encoder_inputs`:
both branches start with the same already-cropped floating RGB [0,1] tensor.
Only their affine normalizations differ. HF teacher mean/std and its
`do_normalize` setting are read from the selected processor; the official Meta
loader uses ImageNet mean/std. The processor's classification resize/center
crop is deliberately bypassed to preserve the full dense training view. This
uses the ViT backbone at the chosen patch16-compatible resolution, rather than
claiming to reproduce its classification evaluation pipeline.
See the [official DINOv3 transforms](https://github.com/facebookresearch/dinov3/blob/main/dinov3/data/transforms.py).

Both paths check that the VAE returns exactly raw [B,32,H/8,W/8] and the teacher
returns H/16 by W/16 patches, rejecting internal padding/rounding instead of
interpolating teacher targets. These structural checks **do not prove semantic
alignment** of imported cached latents. Legacy resize filters, unrecorded
random crops, incorrect source images, and incompatible VAE versions still need
inspection. V2 cannot fix contradictory cached supervision.

Run an asymmetric synthetic diagnostic (quadrants, stripes, and markers):

```powershell
python tools/diagnose_latent_dinov3.py --checkpoint "D:/outputs/student.safetensors" --teacher_model "D:/models/dinov3" --vae "D:/models/flux2/vae" --output_dir "D:/reports/alignment" --width 704 --height 512 --device cuda --mixed_precision bf16
```

To inspect a real dataset view, including its imported NPZ latent, add:

```text
--dataset_config dataset.toml --sample_index 0
```

The diagnostic requires matplotlib and writes `alignment.png` and `metrics.json`.
The figure contains the canonical RGB view, VAE reconstruction of the actual
student input, corresponding teacher/student patch cosine, and teacher-anchor
similarity maps over teacher/student features. Metrics include aligned, flipped,
and one-patch-shift target similarities, plus DINO agreement between the VAE
reconstruction and original view. Always select the teacher that trained the
student; matching embedding dimension alone does not identify its feature space.

Inspect reconstruction landmarks first. Flips, crops, and padding can then be
distinguished from a student that simply predicts poor features. Synthetic
patterns may be outside the student's training distribution; negative-control
similarities and heatmaps are diagnostic evidence, not an automatic alignment
pass/fail test. Reconstruction disagreement is also not a strict lower bound on
the achievable student loss. Test real images and character regions as well.

## Dataset configuration

Start with [the example](../config_examples/latent_dinov3_dataset.toml). The loader
uses the familiar `[general]`, `[[datasets]]`, `[[datasets.subsets]]` structure.
Each section can inherit/override resolution, bucket settings, batch size, and
flip augmentation; each subset provides `image_dir` and `num_repeats`.

- `resolution = 704` is approximately 0.5 MP. `[width,height]` is also accepted.
- Each dataset can have different resolutions and training batch sizes. Batches
  are homogeneous in dimensions. Repeats affect batches per epoch; different
  batch sizes also affect each resolution's share of optimization updates.
- `enable_bucket = true` chooses aspect buckets under `width*height` pixel area,
  bounded by `min_bucket_reso`, `max_bucket_reso`, and `bucket_reso_steps`. These
  are standalone area-bounded buckets, not guaranteed identical to SDXL's
  BucketManager. `bucket_no_upscale` scales down only and rounds to /16.
- Relative paths resolve against the TOML file. Image folders are recursive;
  image TAR archives are read directly without extraction.
- The same file in several resolution groups gets several correctly encoded
  views. Repeats share cached files. Flips are independently encoded from flipped
  pixels; latents and DINO tokens are never naively mirrored or interpolated.
- Captions and caption dropout settings are unused. `random_crop` and `color_aug`
  are supported for image-only **online training**, and rejected during offline
  preparation/import. Alpha-mask training and face-crop augmentation remain
  unsupported. `flip_aug` works in both modes.
- Existing latent NPZ TARs are supported with a separate pixel directory (below).
  Generic caption `metadata_file` datasets are not supported; for latent TARs,
  `metadata_file` is an alias for the JSONL `latent_metadata` setting.
  A prepared pair manifest permits fully pixel-free training.

## Existing latent TARs plus source images

Use the supplied images to compute DINO targets while reading the VAE latents
directly from the archive. A VAE is **not loaded** for these subsets. Use local
archives or downloaded shards; dataset `hf://` paths are rejected. Normal Hub
model loading for DINOv3 and the VAE remains available independently.

```toml
[[datasets]]
batch_size = 4

  [[datasets.subsets]]
  latent_tar = "/path/to/part-00000.tar"  # or a directory of .tar shards
  image_dir = "/path/to/original-pixel-images"
  # Default: sibling part-00000_metadata.jsonl. Override for a single TAR:
  # latent_metadata = "/path/to/custom-metadata.jsonl"
  num_repeats = 1
  flip_aug = false
  latent_crop_mode = "sd_scripts_center"
  latent_resize_interpolation = "area"
```

An equivalent form for existing sd-scripts dataset configs is:

```toml
  [[datasets.subsets]]
  image_dir = "/path/to/downloaded-latent-shards"
  downloaded_huggingface_tar = true
  source_image_dir = "/path/to/original-pixel-images"
```

`latent_image_dir` is an alias for `source_image_dir`. Pixel directories must be
local and are searched recursively. Latent TAR dimensions are authoritative:
`resolution` / bucket settings do not resize, interpolate, or re-bucket an
existing latent. Supply separately cached latent shards for other resolutions.
Cached and image-only subsets can be mixed; only image-only subsets require
`--vae` and use the dataset's configured resolution selection.

JSONL records use `filename` for the exact NPZ TAR member. `original_size` is
`[width,height]`, with bucket dimensions from `bucket_reso` or `latent_shape`.
Older metadata can omit these dimensions if they can be read from the NPZ.
Local archives are indexed once and supplied byte ranges are checked against
the actual member. Local JSONL may provide `offset_data` and `size`; otherwise,
archive headers are indexed once to find each NPZ member. Archives must be
uncompressed TARs and are read without extraction.

Images are matched first by relative filename/stem, then by a unique basename.
Optional `image_filename`, `image_path`, `original_filename` or `source_image`
JSONL fields can specify the pixel path, with `image_filename` preferred.
Missing and ambiguous matches fail. For duplicated basenames, add e.g.
`"image_filename": "subfolder/123.png"` to the corresponding record.

The NPZ must contain **raw, unpacked 32-channel** `latents`. fp16/fp32 arrays and
bf16-as-uint16 arrays (`latents_dtype="bfloat16"`) are supported. `flip_aug=true`
requires actual `latents_flipped` arrays; raw tensors are never mirrored to
invent a flipped encoding. The JSONL may also declare `latents_dtype`.
`--posterior` applies only to latents being newly VAE-encoded, not imported ones.

Choose how the pixel view is reconstructed:

- `sd_scripts_center` (default): check source `original_size`, cover-resize with
  rounded intermediate dimensions, then integer center crop to the cached
  bucket. **`crop_ltrb` is SDXL conditioning metadata, not the pixel crop**, so
  it is deliberately not used to crop the image.
- `metadata`: JSONL must additionally provide `resized_size=[width,height]` and
  `crop_box=[left,top,right,bottom]` in **resized pixel coordinates**. This can
  describe a recorded random crop. Bounds and output dimensions are checked.
- `preprocessed`: supplied images must already be the cached bucket's exact
  view and size. No resize/crop is applied. This is useful when retaining the
  original preprocessed pixels beside latent caches.

`latent_resize_interpolation` accepts `area`, `lanczos`, `bicubic`, or `bilinear`.
The repo's older cache generator can randomly choose its downsampling filter
and does not always record random crops. Legacy center-crop reconstruction
matches geometry but cannot guarantee bit-identical pixels for such caches.
Use recorded crop metadata or saved preprocessed pixels when exact matching is
needed; re-encoding from originals is another option. A JSONL `random_crop=true`
record is rejected unless its crop is provided or pixels are preprocessed.

Prepare imported latent subsets, with batched DINO inference:

```powershell
python train_latent_dinov3.py prepare --dataset_config config_examples/latent_dinov3_cached_dataset.toml --teacher_model "D:/models/dinov3-vitb16" --cache_dir "D:/cache/latent-dino-imported" --cache_batch_size 8 --cache_num_workers 4 --skip_existing
```

## Prepare aligned training pairs

Use a local Hugging Face-format DINOv3 ViT directory or a model ID you can access.
The local Transformers version must expose DINOv3 ViT. Diffusers must expose
`AutoencoderKLFlux2`. No trust_remote_code is needed.
Prefer `--teacher_model /content/dinov3/` over a weights filename. A local
`model.safetensors` or `pytorch_model.bin` path is also accepted by loading its
parent directory, which must contain the matching Hugging Face `config.json`
and processor configuration. A standalone weight file cannot identify the
teacher architecture. Invalid single-file paths fail before scanning a dataset.

```powershell
python train_latent_dinov3.py prepare --dataset_config config_examples/latent_dinov3_dataset.toml --teacher_model "D:/models/dinov3-vitl16" --vae "D:/models/flux2/vae" --cache_dir "D:/cache/latent-dino-stage1" --mixed_precision bf16 --skip_existing
```

For a full FLUX.2 Diffusers repository, add `--vae_subfolder vae`. For a single
VAE checkpoint use `--vae path/to/vae.safetensors --vae_config path/to/config-dir`.
Optional `--teacher_revision` / `--vae_revision` pin remote models; local-only
preparation is available with `--local_files_only`.

Official Meta .pth weights are also supported using a local DINOv3 checkout:

```powershell
python train_latent_dinov3.py prepare --dataset_config config_examples/latent_dinov3_dataset.toml --teacher_backend torch_hub --teacher_repo "D:/repos/dinov3" --teacher_model dinov3_vitl16 --teacher_weights "D:/models/dinov3_vitl16_pretrain.pth" --vae "D:/models/flux2/vae" --cache_dir "D:/cache/latent-dino-stage1" --skip_existing
```

Preparation applies EXIF orientation, RGB conversion, one deterministic center
crop/resize, and optional flip. The VAE receives these pixels in [-1,1]; DINO
receives **the same crop** with its own normalization, without processor resizing
or cropping. Outputs are checked against the exact /8 and /16 grids.

`--posterior mode` (default) uses deterministic posterior means. `sample` caches
one reproducible posterior sample per view, seeded from the view identity and
seed. Choose the convention expected by downstream tasks. Both raw latents and
teacher targets are saved as bf16 safetensors. `--cache_batch_size` (default 4)
sets the maximum **preparation** batch size. Views are grouped by resolution
and whether their latents are imported or newly encoded; partial final batches
are supported. Both DINO and VAE inference are batched, where a VAE is needed.
`--cache_num_workers` (default 0) overlaps CPU image/NPZ reading through DataLoader
workers. `--batch_size` remains the default **training** batch size when the
dataset has none. Posterior noise uses independent per-view seeds, so changing
the batch size/worker count or skipping cached views does not change its RNG
stream (GPU kernels can still introduce small numerical differences).
Preparation keeps the teacher and any needed VAE on the chosen device.

Preparation prints flushed progress from startup: filename scanning, image
planning, latent-metadata matching, teacher/VAE loading, existing-cache checks,
and batch encoding. Image-only planning uses orientation-aware metadata reads
without decoding RGB pixels; fixed-resolution datasets need no image reads at
all until the cache loader starts. Headers are reused across resolution groups
within the run. `--cache_num_workers` controls the later pixel/NPZ loading step,
not initial planning. On Colab, `!python -u ...` also makes third-party stdout
unbuffered. A traceback inside planning means no GPU caching batch has started.

Cache paths include model/preprocessing provenance and source-view identity.
Local model identity includes paths, sizes and modification times; remote HF
identity includes the resolved model revision where exposed. Changing a local
model without changing its size/mtime will not be detected. `--skip_existing`
checks metadata, shape, and finiteness before reuse. The manifest is written
atomically after all views succeed. Cache files are atomic too.

For faster repeat preparation, use `--skip_existing_fast` (it implies
`--skip_existing`). This only checks whether each expected pair file exists;
it does **not** open its header, read its tensors, or run shape/finiteness checks.
Missing files are still generated and validated normally. Existing corrupted or
truncated files are trusted in this mode and will fail when training loads them;
delete/rebuild those files or use normal `--skip_existing` to validate them.
Dataset planning, provenance/model loading, and manifest writing still run. This
is useful when changing training batch sizes/repeats without rereading all dense
feature files: the new manifest gets the updated settings and reuses pair files.

```powershell
python train_latent_dinov3.py prepare --dataset_config dataset.toml --teacher_model "D:/models/dinov3" --vae "D:/models/flux2/vae" --cache_dir "D:/cache/latent-dino" --skip_existing_fast
```

Dense targets require substantial disk space: a 704x704 view with a 1024-wide
teacher needs about 4 MB just for bf16 patch features, plus latents. Flips and
multiple resolutions increase this. Existing `.vision_embed.safetensors` are
not blindly reused because they do not prove matching crops, normalization,
CLS targets, or teacher identity. Existing raw latent NPZ TARs can be imported
through the explicitly paired configuration above.

## Train and continue at higher resolution

```powershell
python train_latent_dinov3.py train --cache_manifest "D:/cache/latent-dino-stage1/manifest.json" --output_dir "D:/outputs/latent-dino-stage1" --mixed_precision bf16 --gradient_checkpointing --max_train_steps 20000 --num_workers 4
```

Cached training loads neither large model. The objective is:

```text
1.00 * mean patch cosine distance
+ 0.25 * mean CLS cosine distance
+ 0.10 * mean(patch, CLS scale-normalized SmoothL1 regression)
+ 0.10 * MSE(predicted spatial cosine Gram, teacher spatial cosine Gram)
```

The magnitude term divides patch and CLS vectors by their respective per-image
teacher RMS before regression; it complements cosine matching. The relation term uses at most
128 evenly spaced patch positions to bound its quadratic memory. All loss
calculations use fp32. Losses average over tokens and samples within each
microbatch, rather than growing with resolution. Every coefficient is exposed
as a CLI option. AdamW, selectable LR scheduling with warmup, gradient accumulation,
gradient clipping, and fp16 scaling are supported.

Choose `--lr_scheduler cosine` (default), `linear`, or `constant`.
All three start with linear warmup over `--warmup_steps` optimizer updates
(default 500; use 0 to disable). Cosine and linear then decay from
`--learning_rate` toward `--learning_rate * --min_lr_ratio` over the remaining
training steps; the default floor ratio is 0.1. Set `--min_lr_ratio 0` for decay
toward zero. Constant stays at the base learning rate after warmup and ignores
the floor ratio. For example:

```powershell
python train_latent_dinov3.py train --cache_manifest cache/latent-dino/manifest.json --output_dir outputs/latent-dino --lr_scheduler linear --warmup_steps 200 --min_lr_ratio 0
```

The selected schedule is checked on resume. Older checkpoints without a
selector are treated as cosine, preserving their previous behavior. To change
scheduler for a new stage, use `--init_from` instead of exact `--resume`.

Validation holds out source image paths, keeping all their flips/resolutions in
one split. It reports aggregate and per-resolution metrics in `metrics.jsonl`.
Identical image copies at different paths, related frames, or characters are
not automatically grouped; prepare suitable held-out data for those cases.
For very small smoke datasets, explicitly set `--validation_fraction 0`; an
unexpectedly empty nonzero validation split is an error. Optional
`--validation_batches` caps validation, in which case only those batches are
reported. Cosine loss is `1 - cosine similarity`.

After the low-resolution stage, change resolutions in a copy of the TOML and
prepare a new cache directory using the same teacher/VAE/preparation settings.
Start the higher-resolution stage with:

```powershell
python train_latent_dinov3.py train --cache_manifest "D:/cache/latent-dino-stage2/manifest.json" --output_dir "D:/outputs/latent-dino-stage2" --init_from "D:/outputs/latent-dino-stage1/latent_dinov3-0020000.safetensors" --learning_rate 0.00005 --max_train_steps 5000 --warmup_steps 100 --gradient_checkpointing
```

`--init_from` resets optimizer/schedule and preserves the checkpoint architecture.
Explicit architecture arguments must match it. `--resume path/to/*.state.pt`
instead restores optimizer, scaler, RNG and batch cursor; its paired safetensors
file must remain alongside it. Exact resume requires the same manifest, split,
loss coefficients and schedule. Stage initialization also validates matching
teacher/VAE cache provenance to avoid silently changing the feature space.

Normalized coordinates and bounded context allow larger inputs; they do not make
the network scale invariant. Validate at the intended inference resolution and
include higher-resolution training if details degrade. Do not downsample cached
latents as a substitute for encoding correctly resized pixels.

## Online DINOv3 and VAE encoding during training

Use `train --online_encoding` with an image dataset TOML instead of a prepared
cache manifest. No preparation stage or feature-cache directory is needed:

```powershell
python train_latent_dinov3.py train --online_encoding --dataset_config dataset.toml --teacher_model "/content/dinov3/" --vae "/content/out/vae/" --output_dir "/content/outputs/latent-dino-online" --mixed_precision bf16 --num_workers 8 --encoding_batch_size 4 --lr_scheduler cosine --warmup_steps 500
```

The same HF-directory/weight-file and local torch.hub teacher options supported
by preparation are available here. Each batch loads images on CPU; the training
process runs DINOv3 and the FLUX.2 VAE in eval mode under `no_grad`, then trains
only the student. Frozen models and their gradients are excluded from the
optimizer/checkpoint. Their original weights must remain available on resume.
Both encoders see the exact same crop and flip. Image folders and image TARs,
multiple subsets, resolutions, per-dataset `batch_size`, repeats, and source-level
train/validation splitting work as in preparation. Latent-NPZ TAR subsets are
not accepted in this mode: supply image-only subsets when encoding the VAE
online. Existing cached-manifest training remains available independently.

Online training also supports the dataset augmentation settings:

```toml
[general]
random_crop = true
color_aug = true
flip_aug = true

# Optional color-jitter amplitudes (these are the defaults):
color_aug_brightness = 0.1
color_aug_contrast = 0.1
color_aug_saturation = 0.1
color_aug_hue = 0.02
```

These settings inherit and override at dataset/subset level like other image
settings. The augmentation is sampled **once on CPU before either encoder**;
DINO and VAE see identical geometry and colors with their respective affine
normalizations. Color jitter applies brightness/contrast/saturation factors in
`[1-amplitude,1+amplitude]` and hue shifts of up to the specified fraction of a
full hue cycle, in randomized operation order. Brightness/contrast/saturation
amplitudes accept [0,1], hue [0,0.5]. Setting an amplitude to zero disables that
operation. This is a standalone PIL jitter policy, not a claim of bit parity
with the legacy SDXL trainer's color augmenter.

`random_crop` randomly positions the aspect-ratio crop within the source image.
It does not introduce random zoom/scaling: an image matching the target aspect
has no crop-position freedom. Color jitter and random crop are training-only;
validation uses a fixed center crop and no color jitter. `flip_aug` retains the
existing original-plus-flipped view policy, including deterministic held-out
views; it does not double-encode features and then flip their tensors.

Augmentation seeds depend on source/view, epoch, and draw position. Repeats can
receive fresh augmentations, while DataLoader worker count/prefetch and exact
resume do not change those views. The seed is generated through sampler indices,
so persistent workers do not need mutable per-epoch RNG state. Enabling or
changing augmentation changes the dataset manifest: use `--init_from` for that
new stage rather than resuming a state created with different settings.

Offline `prepare` still rejects `random_crop` and `color_aug`, including for
imported latent TARs: their fixed latents cannot follow newly sampled geometry
or colors. For offline flip augmentation, real flipped VAE latents/targets are
prepared or loaded as described above.

`--encoding_batch_size` limits the number of images processed by DINO/VAE at
once, independently of the student's batch size. For example, a dataset batch
size of 48 and encoding batch size of 4 performs 12 encoder chunks, then one
student batch of 48. This limits frozen-encoder temporary memory; it does not
reduce the student batch or the final target tensors. `--num_workers` controls
CPU image loading. `--batch_size` is the fallback when the TOML has none.

`--posterior mode` is deterministic. With `--posterior sample`, training draws
new latent noise each visit; validation uses fixed per-view noise so comparisons
are stable across visits and encoding chunk sizes. Online targets keep the
encoder output precision rather than passing through bf16 disk serialization.

Online runs save `online_dataset_manifest.json` (source views/provenance, not
feature tensors) and normal student/state checkpoints. Exact `--resume` checks
the dataset, teacher/VAE provenance, schedule and encoding batch size, and
restores sampling RNG. Cached student checkpoints can initialize an online
stage with `--init_from` when teacher/VAE provenance and architecture match.
Use `--init_from` rather than `--resume` when switching cached/online modes.

If initialization reports a provenance mismatch, the error lists the changed
fields. The fingerprint includes source-model paths and file sizes/mtimes as
well as seed, precision, posterior mode and preprocessing. Re-downloading the
same weights on a new Colab runtime can therefore change it. For intentional
weight transfer to a new stage, add `--allow_init_provenance_mismatch` alongside
`--init_from`. This prints the differing fields and resets the optimizer as
usual; it does not establish that different files contain identical weights.
Student architecture, latent normalization overrides and teacher feature
dimensions are still checked. The flag is invalid with `--resume`, which
continues to require identical provenance and dataset/schedule state.

Online encoding adds repeated teacher/VAE compute and keeps both frozen models
resident alongside the student. It trades cache storage for compute; it is not
expected to match the throughput of fully cached training.

## Reuse the trained encoder

```python
import torch
from library.latent_dinov3 import LatentDINOEncoder

encoder = LatentDINOEncoder.from_pretrained("latent_dinov3-0020000.safetensors", "cuda")
encoder.eval().requires_grad_(False)
with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
    outputs = encoder(raw_flux2_latents.float().cuda())
patches = outputs["patch_tokens"]  # B,N,D; outputs["grid_size"] is (height,width)
global_features = outputs["cls_token"]
```

For a downstream differentiable loss, remove `torch.no_grad()` and enable input
gradients; keep encoder parameters frozen. For a character-reference adapter,
feed patches into its resampler/injection heads and cache the resulting features.
The SDXL trainers use the encoder as a frozen RF perceptual loss.

Interface references: [DINOv3 Transformers documentation](https://huggingface.co/docs/transformers/model_doc/dinov3),
[official DINOv3 backbones](https://github.com/facebookresearch/dinov3/blob/main/dinov3/hub/backbones.py),
[Diffusers FLUX.2 VAE](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/autoencoders/autoencoder_kl_flux2.py).
