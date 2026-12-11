"""Shared SDXL RF full/network trainer for frozen Jina text conditioning.

The original CLIP training entrypoints dispatch here only for --adapter_jina.
Datasets, optimizers, schedulers, latent formats and network backends are shared
with the existing trainers; experimental model architectures are not imported.
"""
import contextlib
import importlib
import json
import logging
import math
import os
from pathlib import Path
from multiprocessing import Value
from types import SimpleNamespace

import torch
from accelerate.utils import set_seed
from diffusers import DDPMScheduler
from safetensors.torch import save_file
from tqdm import tqdm

from library import config_util, custom_sdxl_utils, sdxl_model_util, sdxl_train_util, train_util
from library import jina_conditioning as conditioning
from library import lycoris_sdxl, safetensors_metadata
from library.checkpoint_retention import prune_epoch_checkpoints, validate_epoch_retention
from llm_adapter_lib.jina.artist_conditioning import (
    configure_artist_conditioning_training, apply_artist_conditioning_to_text_conds,
)

logger = logging.getLogger(__name__)


class CaptionOnlyTokenizer:
    """Dataset protocol for raw-caption conditioning; produces no CLIP features."""
    caption_only = True
    model_max_length = 77
    pad_token_id = 0
    eos_token_id = 2

    def __call__(self, captions, max_length=77, **kwargs):
        count = len(captions) if isinstance(captions, (list, tuple)) else 1
        return SimpleNamespace(input_ids=torch.zeros(count, max_length, dtype=torch.long))


def collate_batch(items):
    # Kohya datasets already assemble their configured training batch.
    return items[0]


def build_dataset(args):
    tokenizer = CaptionOnlyTokenizer()
    if args.dataset_config:
        user_config = config_util.load_user_config(args.dataset_config)
    else:
        subsets = config_util.generate_dreambooth_subsets_config_by_subdirs(
            args.train_data_dir, args.reg_data_dir
        )
        user_config = {"datasets": [{"subsets": subsets}]}
    blueprint = config_util.BlueprintGenerator(config_util.ConfigSanitizer(True, True, False, True)).generate(
        user_config, args, tokenizer=tokenizer,
    )
    group = config_util.generate_dataset_group_by_blueprint(blueprint.dataset_group)
    if not len(group):
        raise ValueError("The dataset contains no training batches")
    group.verify_bucket_reso_steps(32)
    for child in group.datasets:
        child.set_seed(args.seed or 0)
    return group


def load_models(args, accelerator, compute_dtype):
    parameter_dtype = train_util.prepare_model_parameter_dtype(args, compute_dtype)
    if os.path.isdir(args.pretrained_model_name_or_path):
        loaded = sdxl_train_util._load_target_model(
            args.pretrained_model_name_or_path, None, sdxl_model_util.MODEL_VERSION_SDXL_BASE_V1_0,
            compute_dtype, "cpu", parameter_dtype, skip_text_encoders=True,
        )
        _, _, _, vae, unet, _, info = loaded
        channels = args.latent_channels or (32 if args.vae_type == "flux2" else 4)
        unet = custom_sdxl_utils.patch_unet_for_latent_channels(unet, channels)
    else:
        _, _, vae, unet, _, info = custom_sdxl_utils.load_custom_sdxl_checkpoint(
            args.pretrained_model_name_or_path, "cpu", compute_dtype,
            custom_vae_type=args.vae_type, latent_channels_override=args.latent_channels,
            skip_text_encoders=True, unet_dtype=parameter_dtype,
        )
    if args.vae_type:
        vae = custom_sdxl_utils.load_custom_vae(args.vae, args.vae_type, compute_dtype, "cpu")
    elif args.vae:
        from library import model_util
        vae = model_util.load_vae(args.vae, compute_dtype)
    if vae is None or any(parameter.is_meta for parameter in vae.parameters()):
        raise ValueError("A valid VAE is required; supply --vae and the matching --vae_type")
    vae.requires_grad_(False).eval()
    if args.vae_reflection_padding:
        from library import model_util
        vae = model_util.use_reflection_padding(vae)
    scale, shift = custom_sdxl_utils.get_vae_scale_and_shift(args.vae_type)
    args.vae_scale_factor = scale if args.vae_custom_scale is None else args.vae_custom_scale
    args.vae_shift_factor = shift if args.vae_custom_shift is None else args.vae_custom_shift
    if not math.isfinite(args.vae_scale_factor) or args.vae_scale_factor <= 0:
        raise ValueError("VAE scale must be finite and positive")
    unet.to(accelerator.device, dtype=parameter_dtype)
    train_util.replace_unet_modules(unet, args.mem_eff_attn, args.xformers, args.sdpa)
    if args.gradient_checkpointing:
        unet.enable_gradient_checkpointing()
    return unet, vae, info


def build_network(args, adapter, unet, vae):
    module = importlib.import_module(args.network_module)
    kwargs = dict(item.split("=", 1) for item in (args.network_args or []))
    targets = conditioning.resolve_adapter_targets(
        adapter, ["*"] if args.network_train_unet_only else args.jina_adapter_lora_targets,
        [] if args.network_train_unet_only else args.jina_adapter_lora_exclude
    )
    lycoris_sdxl.configure_sdxl_lycoris_preset(module, kwargs, unet)
    if hasattr(module, "LycorisNetworkKohya"):
        import re
        preset = module.PRESET[kwargs.get("preset", "full")]
        names = targets if preset.get("use_fnmatch", False) else ["^" + re.escape(name) + "$" for name in targets]
        lycoris_sdxl.configure_jina_adapter_lycoris_preset(module, kwargs, adapter, names)
    else:
        kwargs["adapter_target_modules"] = targets
    if args.dim_from_weights:
        if not args.network_weights:
            raise ValueError("dim_from_weights requires network_weights")
        network, _ = module.create_network_from_weights(1.0, args.network_weights, vae, adapter, unet, **kwargs)
    else:
        network = module.create_network(1.0, args.network_dim, args.network_alpha, vae, adapter, unet,
                                        neuron_dropout=args.network_dropout, **kwargs)
    network.apply_to(adapter, unet, not args.network_train_unet_only, not args.network_train_text_encoder_only)
    if args.network_weights:
        network.load_weights(args.network_weights)
    params = network.prepare_optimizer_params(args.text_encoder_lr, args.unet_lr, args.learning_rate)
    if isinstance(params, tuple):
        params = params[0]
    if not any(group.get("params") for group in params):
        raise ValueError("The selected network components contain no trainable parameters")
    if not args.network_train_unet_only and hasattr(network, "text_encoder_loras") and not network.text_encoder_loras:
        raise ValueError("The enabled adapter network selection contains no trainable modules")
    if not args.network_train_text_encoder_only and hasattr(network, "unet_loras") and not network.unet_loras:
        raise ValueError("The enabled UNet network selection contains no trainable modules")
    args.resolved_adapter_lora_targets = [] if args.network_train_unet_only else targets
    return network, params


def call_unet(args, unet, latent, timesteps, text, batch, compute_dtype):
    sizes = sdxl_train_util.get_size_embeddings(
        batch["original_sizes_hw"], batch["crop_top_lefts"], batch["target_sizes_hw"], latent.device
    ).to(compute_dtype)
    context = text["prompt_embeds"].to(compute_dtype)
    vector = torch.cat((text["pooled_prompt_embeds"].to(compute_dtype), sizes), dim=1)
    mask = text["attention_mask"] if args.jina_adapter_cross_attn_mask else None
    return unet(latent.to(compute_dtype), timesteps, context, vector, cross_attention_mask=mask)


def _parameters(groups):
    return [parameter for group in groups for parameter in group["params"]]


def train(args, network=False):
    conditioning.normalize_args(args)
    from library import latent_dino_loss
    latent_dino_loss.validate_args(args)
    validate_epoch_retention(args)
    if not args.flow_model:
        raise ValueError("The Jina release trainer requires --flow_model")
    for flag in ("deepspeed", "fused_backward_pass", "fused_optimizer_groups"):
        if getattr(args, flag, False):
            raise ValueError(f"Jina training does not support --{flag}")
    if args.v_parameterization:
        raise ValueError("RF predicts velocity directly; v_parameterization is incompatible")
    if args.max_train_steps <= 0 or (args.max_train_epochs is not None and args.max_train_epochs <= 0):
        raise ValueError("Training step and epoch budgets must be positive")
    train_util.verify_training_args(args)
    train_util.prepare_dataset_args(args, True)
    train_util.validate_flow_timestep_distribution_args(args)
    from library.input_perturbation_amplitude import validate_options
    validate_options(args)
    if args.natural_language_caption_loss_weight < 0 or not math.isfinite(args.natural_language_caption_loss_weight):
        raise ValueError("natural_language_caption_loss_weight must be finite and non-negative")
    if args.seed is not None:
        set_seed(args.seed)
    accelerator = train_util.prepare_accelerator(args)
    accelerator.init_trackers(args.log_tracker_name or "jina-rf", config=conditioning.metadata(args))
    compute_dtype, save_dtype = train_util.prepare_dtype(args)
    dataset = build_dataset(args)
    for child in dataset.datasets:
        child.keep_artist_tags = args.keep_artist_tags
        child.protected_tags_file = args.protected_tags_file
        child.log_caption_dropout = args.log_caption_dropout
        child.log_caption_tag_dropout = args.log_caption_tag_dropout
    from library.artist_library_builder import prepare_artist_conditioning_library
    prepare_artist_conditioning_library(args, dataset, accelerator)
    unet, vae, ckpt_info = load_models(args, accelerator, compute_dtype)
    latent_dino_runtime = None
    if latent_dino_loss.enabled(args):
        latent_dino_runtime = latent_dino_loss.LatentDINOLoss(
            args, accelerator.device, compute_dtype, args.vae_scale_factor, args.vae_shift_factor,
        )
    train_adapter = not network and any(rate is not None and rate > 0 for rate in (
        args.adapter_learning_rate, args.jina_v3_inherited_learning_rate, args.jina_v3_new_modules_learning_rate
    ))
    text = conditioning.load_conditioning(args, accelerator.device, train_adapter)
    configure_artist_conditioning_training(args, dataset, text)
    if args.enable_caption_length_bucketing:
        train_util.configure_caption_length_bucketing(args, dataset, text.tokenizer, args.jina_max_length)
    if args.cache_latents or args.cache_latents_to_disk:
        if not dataset.is_latent_cacheable():
            raise ValueError("Latent caching is incompatible with color augmentation and random cropping")
        custom_sdxl_utils.cache_latents_custom(vae, dataset, args, accelerator,
                                             vae_type=args.vae_type, latent_channels=args.latent_channels)
        accelerator.wait_for_everyone()
    train_unet = not network and args.learning_rate > 0
    unet.requires_grad_(train_unet)
    text.llm_adapter.requires_grad_(train_adapter)
    if train_adapter and args.train_jina_v3_new_modules_only:
        text.llm_adapter.seq_projection.requires_grad_(False)
        text.llm_adapter.attention_blocks.requires_grad_(False)
    if network:
        net, groups = build_network(args, text.llm_adapter, unet, vae)
    else:
        net = None
        groups = ([{"params": list(unet.parameters()), "lr": args.learning_rate}] if train_unet else [])
        groups += conditioning.adapter_optimizer_groups(text.llm_adapter, args)
    if not groups:
        raise ValueError("Enable UNet and/or adapter training with a positive learning rate")
    trainable = _parameters(groups)
    _, _, optimizer = train_util.get_optimizer(args, groups)
    shared_epoch, shared_step = Value("i", 0), Value("i", 0)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=1, shuffle=True, collate_fn=train_util.collator_class(shared_epoch, shared_step, dataset if args.max_data_loader_n_workers == 0 else None),
        num_workers=args.max_data_loader_n_workers, pin_memory=args.pin_memory,
        persistent_workers=bool(args.persistent_data_loader_workers and args.max_data_loader_n_workers > 0),
    )
    if args.max_train_epochs:
        updates_per_epoch = math.ceil(math.ceil(len(loader) / accelerator.num_processes) / args.gradient_accumulation_steps)
        args.max_train_steps = args.max_train_epochs * updates_per_epoch
    dataset.set_max_train_steps(args.max_train_steps)
    scheduler = train_util.get_scheduler_fix(args, optimizer, accelerator.num_processes)
    if args.jina_adapter_lr_healing_scheduler:
        from library.adapter_schedule import AdapterHealingLRScheduler
        for group in groups:
            if any(id(parameter) in {id(p) for p in text.llm_adapter.parameters()} for parameter in group["params"]):
                group["lr_schedule"] = "jina_adapter_healing"
        indices = [index for index, group in enumerate(optimizer.param_groups) if group.get("lr_schedule") == "jina_adapter_healing"]
        if args.lr_scheduler not in ("linear", "cosine"):
            raise ValueError("Adapter healing requires a linear or cosine scheduler")
        scheduler = AdapterHealingLRScheduler(scheduler, optimizer, indices, args.lr_warmup_steps_jina,
                                              args.lr_decay_steps or max(1, len(loader) - args.lr_warmup_steps_jina),
                                              args.lr_scheduler_min_lr_ratio or 0.0, args.lr_scheduler)
    if net is not None:
        net.to(accelerator.device, dtype=torch.float32)
        net = accelerator.prepare_model(net, evaluation_mode=True)
        optimizer, loader, scheduler = accelerator.prepare(optimizer, loader, scheduler)
    else:
        modules = []
        if train_unet:
            modules.append(unet)
        if train_adapter:
            modules.append(text.llm_adapter)
        prepared = accelerator.prepare(*modules, optimizer, loader, scheduler)
        index = 0
        if train_unet:
            unet = prepared[index]
            index += 1
        if train_adapter:
            text.llm_adapter = prepared[index]
        optimizer, loader, scheduler = prepared[-3:]
    if args.torch_compile_jina_adapter:
        conditioning.compile_jina_adapter_if_requested(args, accelerator.unwrap_model(text.llm_adapter), logger.info)
    if args.jina_adapter_lr_healing_scheduler:
        accelerator.register_for_checkpointing(scheduler)
    progress = ProgressState({
        "batches": len(loader), "processes": accelerator.num_processes,
        "accumulation": args.gradient_accumulation_steps,
        "base_model": str(args.pretrained_model_name_or_path),
        "conditioning": conditioning.metadata(args),
    })
    accelerator.register_for_checkpointing(progress)
    if args.resume:
        accelerator.load_state(args.resume)
        if progress.global_step >= args.max_train_steps:
            raise ValueError("max_train_steps must exceed the restored global_step")
    output = Path(args.output_dir or "output")
    output.mkdir(parents=True, exist_ok=True)
    metadata = conditioning.metadata(args)
    metadata.update({"ss_base_model_version": "sdxl_base_v1-0", "ss_network_module": str(getattr(args, "network_module", "")),
                     "ss_network_dim": str(getattr(args, "network_dim", "")),
                     "ss_network_alpha": str(getattr(args, "network_alpha", "")),
                     "ss_network_args": json.dumps(getattr(args, "network_args", None)),
                     "ss_adapter_lora_targets": json.dumps(getattr(args, "resolved_adapter_lora_targets", []))})
    metadata["ss_artist_conditioning_library_path"] = str(getattr(args, "artist_conditioning_library_path", None) or "")
    metadata.update({f'ss_ip_noise_sigma_{bound}': str(getattr(args, f'ip_noise_sigma_{bound}', None)) for bound in ('min','max')})
    metadata.update(latent_dino_loss.training_metadata(args))
    from library import multires_noise
    metadata.update(multires_noise.training_metadata(args))
    minimum_metadata = dict(metadata)
    metadata["ss_tag_frequency"] = json.dumps({str(index): getattr(child, "tag_frequency", {}) for index, child in enumerate(dataset.datasets)}, ensure_ascii=False)
    metadata["ss_dataset_config"] = str(args.dataset_config or "")

    def save(tag):
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            name = args.output_name or "model"
            current_metadata = {**metadata, "ss_steps": str(progress.global_step), "ss_epoch": str(progress.epoch)}
            if net is not None:
                safetensors_metadata.save_weights_with_metadata_fallback(
                    accelerator.unwrap_model(net).save_weights, str(output / f"{name}-{tag}.safetensors"),
                    save_dtype, current_metadata, {**minimum_metadata, "ss_steps": str(progress.global_step)}, logger,
                )
            else:
                if train_unet:
                    sdxl_model_util.save_stable_diffusion_checkpoint(
                        str(output / f"{name}-{tag}.safetensors"), None, None, accelerator.unwrap_model(unet),
                        progress.epoch, progress.global_step, ckpt_info, vae, None, current_metadata, save_dtype,
                    )
                if train_adapter:
                    adapter_state = {key: value.detach().cpu().contiguous() for key, value in
                                     accelerator.unwrap_model(text.llm_adapter).state_dict().items()}
                    save_file(adapter_state, str(output / f"llm_adapter-{tag}.safetensors"), minimum_metadata)
        if args.save_state or (tag == "final" and args.save_state_on_train_end):
            accelerator.save_state(str(output / f"{args.output_name or 'model'}-{tag}-state"))
        if tag.startswith("epoch-"):
            # All ranks must finish saving before rank zero removes older files.
            accelerator.wait_for_everyone()
            if accelerator.is_main_process:
                prefixes = [args.output_name or "model"] if net is not None or train_unet else []
                if train_adapter:
                    prefixes.append("llm_adapter")
                keep_states = args.save_last_n_epochs_state
                if keep_states is None:
                    keep_states = args.save_last_n_epochs
                prune_epoch_checkpoints(
                    output, prefixes, progress.epoch, args.save_last_n_epochs,
                    state_prefix=(args.output_name or "model") if args.save_state else None,
                    keep_states=keep_states,
                )
            accelerator.wait_for_everyone()

    scheduler_noise = DDPMScheduler(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012,
                                   beta_schedule="scaled_linear", clip_sample=False)
    from library.jina_sampling import sample_images
    sample_images(args, accelerator, unet, text, vae, progress.epoch, progress.global_step, at_start=True, network=net)
    bar = tqdm(total=args.max_train_steps, initial=progress.global_step, disable=not accelerator.is_local_main_process)
    vae_dtype = torch.float32 if args.no_half_vae else compute_dtype
    while progress.global_step < args.max_train_steps:
        shared_epoch.value = progress.epoch + 1
        dataset.set_current_epoch(shared_epoch.value)
        if hasattr(loader, "set_epoch"):
            loader.set_epoch(progress.epoch)
        unet.train()
        text.train(train_adapter or (network and not args.network_train_unet_only))
        if net is not None:
            net.train()
        for batch_index, batch in enumerate(loader):
            if batch_index < progress.batch_in_epoch:
                continue
            shared_step.value = progress.global_step
            dataset.set_current_step(progress.global_step)
            accumulate = [net] if net is not None else ([unet] if train_unet else []) + ([text.llm_adapter] if train_adapter else [])
            with accelerator.accumulate(accumulate[0]), contextlib.ExitStack() as extra_contexts:
                if not accelerator.sync_gradients:
                    for module in accumulate[1:]:
                        extra_contexts.enter_context(accelerator.no_sync(module))
                with torch.no_grad():
                    if batch["latents"] is None:
                        vae.to(accelerator.device, dtype=vae_dtype)
                        latents = train_util.get_vae_latents(vae, batch["images"].to(accelerator.device, dtype=vae_dtype))
                    else:
                        latents = batch["latents"].to(accelerator.device)
                    latents = (latents - args.vae_shift_factor) * args.vae_scale_factor
                if args.gradient_checkpointing:
                    latents.requires_grad_(True)
                with accelerator.autocast():
                    text_conds = text(batch["captions"])
                    text_conds = apply_artist_conditioning_to_text_conds(text_conds, batch, text)
                    pixels = batch["target_sizes_hw"].prod(dim=1)
                    noise_sample = train_util.get_noise_noisy_latents_and_timesteps(
                        args, scheduler_noise, latents, pixel_counts=pixels,
                        return_sigmas=latent_dino_runtime is not None,
                    )
                    noise, noisy, timesteps, huber_c = noise_sample[:4]
                    sigmas_returned = noise_sample[4] if latent_dino_runtime is not None else None
                    prediction = call_unet(args, unet, noisy, timesteps, text_conds, batch, compute_dtype)
                    loss = train_util.conditional_loss(prediction.float(), (noise - latents).float(), "none", args.loss_type, huber_c)
                    if batch.get("alpha_masks") is not None:
                        mask = torch.nn.functional.interpolate(batch["alpha_masks"].unsqueeze(1).to(loss.device), size=loss.shape[-2:])
                        loss = loss * mask
                    loss = (loss.mean(dim=(1, 2, 3)) * batch["loss_weights"].to(loss.device)).mean()
                latent_dino_stats = {}
                if latent_dino_runtime is not None:
                    if batch.get("alpha_masks") is not None:
                        raise ValueError("Latent DINO loss does not support alpha masks.")
                    with accelerator.autocast():
                        dino_loss, latent_dino_stats = latent_dino_runtime(
                            noisy, prediction, latents, sigmas_returned, batch["loss_weights"],
                        )
                    latent_dino_stats["latent_dino/fm"] = loss.detach()
                    loss = loss + dino_loss
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite Jina/RF training loss")
                accelerator.backward(loss)
                if net is not None and accelerator.sync_gradients and accelerator.num_processes > 1:
                    for parameter in trainable:
                        if parameter.grad is not None:
                            parameter.grad = accelerator.reduce(parameter.grad, reduction="mean")
                if accelerator.sync_gradients and args.max_grad_norm:
                    accelerator.clip_grad_norm_(trainable, args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if accelerator.sync_gradients:
                progress.global_step += 1
                progress.batch_in_epoch = batch_index + 1
                bar.update(1)
                bar.set_postfix(loss=float(loss.detach()))
                if args.logging_dir:
                    logs = {"loss": float(loss.detach())}
                    logs.update({key: float(value) for key, value in latent_dino_stats.items()})
                    accelerator.log(logs, step=progress.global_step)
                if args.save_every_n_steps and progress.global_step % args.save_every_n_steps == 0:
                    save(f"step-{progress.global_step:07d}")
                sample_images(args, accelerator, unet, text, vae, None, progress.global_step, network=net)
                if progress.global_step >= args.max_train_steps:
                    break
        if progress.batch_in_epoch >= len(loader):
            progress.epoch += 1
            progress.batch_in_epoch = 0
            if args.save_every_n_epochs and progress.epoch % args.save_every_n_epochs == 0:
                save(f"epoch-{progress.epoch:06d}")
            sample_images(args, accelerator, unet, text, vae, progress.epoch, progress.global_step, network=net)
    save("final")
    bar.close()
    accelerator.end_training()


class ProgressState:
    def __init__(self, geometry=None):
        self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0
        self.geometry = geometry

    def state_dict(self):
        return dict(global_step=self.global_step, epoch=self.epoch, batch_in_epoch=self.batch_in_epoch,
                    geometry=self.geometry)

    def load_state_dict(self, state):
        if state.get("geometry") != self.geometry:
            raise ValueError("Resume requires the same dataset geometry, accumulation, process count, and base model/adapter references")
        for key in ("global_step", "epoch", "batch_in_epoch"):
            value = state[key]
            if type(value) is not int or value < 0:
                raise ValueError(f"Invalid training progress: {key}")
            setattr(self, key, value)
