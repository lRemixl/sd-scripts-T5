# SDXL RF training with optional latent DINO loss

The same `latent_dino_*` arguments also work in `sdxl_train.py` for native RF
SDXL fine-tuning (including a trainable Jina text adapter). Add them to your existing
fine-tuning TOML; do not pass LoRA `network_*` arguments to that script. The
frozen V2 encoder, raw-latent normalization, per-sample sigma weighting,
exclusive high-noise cutoff, checkpointing and `latent_dino/*` metrics are
shared with LoRA training. Weight 0 loads no encoder and preserves the base
objective. Use the fine-tuning command:

```bash
accelerate launch --num_processes 1 sdxl_train.py --config_file your-finetune.toml
```

```toml
latent_dino_encoder = "/path/to/latent-dinov3-v2.safetensors"
latent_dino_weight = 0.1
latent_dino_patch_weight = 1.0
latent_dino_cls_weight = 0.0
latent_dino_schedule = "signal_power"
latent_dino_sigma_power = 2.0
latent_dino_sigma_max = 0.6
latent_dino_batch_size = 1
latent_dino_checkpointing = true
```

This requires standard native 32-channel RF latents. Masked/alpha-mask losses
are rejected when enabled. The encoder is independent of the text encoder and
does not require REPA or RGB images during SDXL training. V2 trained encoder
checkpoints are supported; a regular pixel DINOv3 checkpoint cannot be used as
`latent_dino_encoder`. Train or obtain the latent surrogate first using
[the encoder workflow](latent_dinov3.md).

Run `sdxl_train_network.py`, not the encoder trainer:

```bash
accelerate launch --num_processes 1 sdxl_train_network.py --config_file config_examples/jina/lora-latent-dino.toml
```

Copy/edit the [training example](../config_examples/jina/lora-latent-dino.toml)
and [dataset example](../config_examples/jina/dataset-nlp.toml).
Use your released RF U-Net, frozen Jina V3 adapter, matching VAE, and actual
model normalization. This is a conservative experiment starting point, not a
validated universal release preset or a promise of faster convergence.
The example uses the existing NLP dataset config, rank 16 UNet LoRA,
gradient checkpointing and SDPA. Edit its paths and batch settings for your GPU. BF16 requires a capable GPU.
AdamW only maintains optimizer state for the LoRA, so an 8-bit optimizer is
not a necessary extra dependency. Jina is frozen; native CLIP text-output caching
is deliberately not enabled for this Jina path. Captions longer than the
configured token limit need a larger limit. No extra vision encoder or VAE
decoder is used by the DINO loss, and it adds no inference dependency to LoRAs.

## Objective and noise schedule

The repository's linear RF convention is
`x_sigma = (1-sigma)*x0 + sigma*noise`, `v = noise - x0`.
Therefore `x0_hat = x_sigma - sigma*v_hat`. Both x0_hat and the clean target are
in diffusion-model latent space. The loss undoes the MODEL's scalar scale/shift
to raw unpacked 32-channel latents before the frozen encoder applies its OWN
checkpoint normalization. These two normalizations need not be identical.

```text
L = L_FM + lambda/B * sum_i sample_weight_i * w(sigma_i)
                     * [patch_weight * patch_cosine_distance_i
                        + cls_weight * CLS_cosine_distance_i]
```

Targets are `encoder(clean_raw_latent)`, not DINO on the original RGB image.
This makes identical clean/predicted latents agree even if the surrogate has
imperfect DINO fidelity. It does not remove surrogate blind spots or establish
that low embedding error guarantees character identity. Start with patch-only
supervision given the current encoder's weaker CLS agreement. FM remains present
for every sample. Dataset sample weights also apply to the auxiliary loss.
The denominator is the original batch size, not the active subset size.

- `latent_dino_weight = 0.0`: baseline, no checkpoint loading/extra compute.
- Start experiment B at `0.1` as a hypothesis, and compare with `0.03` if the
  auxiliary term hurts pose following or detail. Loss values alone do not set
  the appropriate relative gradient strength.
- `latent_dino_schedule = "signal_power"`: `(1-sigma)^power`, default power 2.
- `"constant"`: no attenuation inside the active interval.
- `"cutoff_power"`: `max(0,1-sigma/sigma_max)^power`, reaching zero at the cutoff.
- `latent_dino_sigma_min <= sigma < latent_dino_sigma_max`: active interval;
  default `[0,0.6)`. Actual sampled sigma is used, not an integer timestep or
  unshifted sampling variable. High-sigma samples skip encoder computation.
- `latent_dino_batch_size = 1` limits encoder calls; `latent_dino_checkpointing`
  recomputes prediction features in backward to reduce saved activations. It
  adds compute; chunking without checkpointing does not eliminate all saved
  activations across chunks. No latent resizing is used to save memory.

The high-noise cutoff is reasonable: a single predicted clean image at high
noise is uncertain, and the perceptual loss can encourage an unsuitable semantic
compromise. This is not a `1/(1-sigma)` numerical singularity: reconstruction
uses subtraction, not division by signal strength. Its velocity gradient already
includes a factor sigma; very low-noise samples consequently have little leverage.
Do not divide by sigma squared to compensate near zero. The default schedule
is an experimental compromise, not a measured optimal threshold.

The encoder is frozen/eval, but its predicted-input forward is differentiable.
Only the clean target forward uses no_grad. All-inactive batches perform no
encoder forward. Only V2 checkpoints are supported. Both public SDXL trainers use this same runtime, including the Jina
full/network path and ordinary CLIP conditioning. Full-image loss is required.
The encoder stays outside optimizers, saved model tensors, and inference.
Set weight zero to disable it without loading the checkpoint or consuming RNG.

## Fair comparison before publishing a release preset

Run A with weight 0; run B with weight 0.1 and distinct output names/directories.
Keep data, captions, base checkpoint, LoRA rank, timestep distribution, LR,
effective batch, seed, and step budget identical. Compare checkpoints at equal
optimizer steps AND elapsed wall time; the auxiliary encoder costs time. Use
several seeds before concluding that convergence is faster.

Track `latent_dino/fm`, `latent_dino/weighted`, patch/CLS distances, active
fraction, and schedule mean. `latent_dino/fm` is the base loss before the new
auxiliary loss (the example disables other auxiliaries). Training loss is not
directly comparable between A and B because their objectives differ.

Evaluate held-out images/poses and prompts with fixed generation seeds. Compare
character identity, prompt adherence, outfit control, diversity, and artifacts.
Use real DINO/RGB inspection or another independent measure in addition to the
surrogate being optimized; a LoRA can exploit its feature blind spots. Measure
peak VRAM and step time on the GPU you intend to advertise. Only then publish
the preset's observed speed, VRAM, and quality claims.

Pyramid training noise can be enabled alongside this loss; its selected noise is
used consistently in RF interpolation and the velocity target. See
[pyramid controls](multires_noise.md). Input-only perturbation retains its
existing velocity target; the perceptual term reconstructs from the actual model
input, including any enabled perturbation.

The frozen loss rejects an all-zero input-stem checkpoint, because that encoder
cannot depend on its input and supplies no perceptual training gradient. Normal
encoder loading remains available for inspection. V1 checkpoints are rejected.
