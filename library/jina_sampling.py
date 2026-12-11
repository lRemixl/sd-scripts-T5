"""Euler/Heun RF previews using the live Jina adapter and network weights."""
import contextlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from library import train_util
from library.flow_training import flow_sigmas_to_timesteps
from llm_adapter_lib.jina.artist_conditioning import pack_artist_conditioning_batch


def integrate_velocity(velocity, initial, steps=30, sampler="flow_euler", shift=1.0):
    if steps < 1 or not math.isfinite(shift) or shift <= 0:
        raise ValueError("RF sampling requires positive steps and a finite positive shift")
    if sampler not in ("flow_euler", "flow_heun"):
        raise ValueError("Jina/RF previews require sample_sampler=flow_euler or flow_heun")
    sigmas = torch.linspace(1, 0, steps + 1, device=initial.device, dtype=torch.float32)
    sigmas = shift * sigmas / (1 + (shift - 1) * sigmas)
    latent = initial
    for index in range(steps):
        sigma, next_sigma = sigmas[index], sigmas[index + 1]
        delta = next_sigma - sigma
        estimate = velocity(latent, sigma)
        proposal = latent + delta * estimate
        if sampler == "flow_heun" and next_sigma > 0:
            estimate_next = velocity(proposal, next_sigma)
            latent = latent + delta * (estimate + estimate_next) * 0.5
        else:
            latent = proposal
    return latent


@contextlib.contextmanager
def preserve_sampling_state(modules, vae):
    modes = [(module, module.training) for root in modules for module in root.modules()]
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    device, dtype = next(vae.parameters()).device, next(vae.parameters()).dtype
    with torch.random.fork_rng():
        try:
            for root in modules:
                root.eval()
            yield
        finally:
            for module, training in modes:
                module.training = training
            random.setstate(python_rng)
            np.random.set_state(numpy_rng)
            vae.to(device=device, dtype=dtype)


def _encode_prompt(text, prompt):
    prompt = "" if prompt is None else str(prompt)
    library = getattr(text, "artist_conditioning_library", None)
    names = []
    if library is not None:
        from library.caption_processing import extract_artist_conditioning_from_rendered_text
        names = []
        for artist_tag_format in getattr(text, 'artist_tag_formats', ('@ {artist}',)):
            prompt, found = extract_artist_conditioning_from_rendered_text(prompt, artist_tag_format)
            names.extend(found)
    result = text([prompt])
    if library is not None:
        result["prompt_embeds"], result["attention_mask"], _ = pack_artist_conditioning_batch(
            result["prompt_embeds"], result["attention_mask"], [names], library
        )
    return result


def sample_images(args, accelerator, unet, text, vae, epoch, step, at_start=False, network=None):
    if not args.sample_prompts:
        return
    if at_start:
        if not args.sample_at_first:
            return
    elif args.sample_every_n_epochs:
        if epoch is None or epoch % args.sample_every_n_epochs:
            return
    elif not args.sample_every_n_steps or epoch is not None or step % args.sample_every_n_steps:
        return
    accelerator.wait_for_everyone()
    if not accelerator.is_main_process:
        accelerator.wait_for_everyone()
        return
    from library.jina_training import call_unet
    model = accelerator.unwrap_model(unet)
    path = Path(args.sample_prompts)
    if path.suffix == ".json":
        prompts = json.loads(path.read_text(encoding="utf-8"))
    elif path.suffix == ".toml":
        import toml
        config = toml.load(path)["prompt"]
        prompts = [{**config, **item} for item in config["subset"]]
    else:
        prompts = [train_util.line_to_prompt_dict(line.strip()) for line in path.read_text(encoding="utf-8").splitlines()
                   if line.strip() and not line.lstrip().startswith("#")]
    compute_dtype, _ = train_util.prepare_dtype(args)
    destination = Path(args.output_dir or "output") / "sample"
    destination.mkdir(parents=True, exist_ok=True)
    adapter = accelerator.unwrap_model(text.llm_adapter)
    # Sampling uses unwrapped modules to avoid DDP collectives on the main rank.
    wrapped_adapter = text.llm_adapter
    text.llm_adapter = adapter
    modules = [model, text, vae]
    if network is not None:
        modules.append(accelerator.unwrap_model(network))
    try:
        with preserve_sampling_state(modules, vae), torch.no_grad():
            vae.to(accelerator.device, dtype=torch.float32 if args.no_half_vae else compute_dtype)
            for index, specification in enumerate(prompts):
                item = train_util.line_to_prompt_dict(specification) if isinstance(specification, str) else specification
                width = max(64, int(item.get("width", 512)) // 8 * 8)
                height = max(64, int(item.get("height", 512)) // 8 * 8)
                sampler = item.get("sample_sampler", args.sample_sampler)
                sampler = "flow_euler" if sampler == "auto" else sampler
                seed_value = item.get("seed")
                seed = int(seed_value) if seed_value is not None else int(torch.randint(0, 2**31 - 1, ()).item())
                generator = torch.Generator(device=accelerator.device).manual_seed(seed)
                channels = model.input_blocks[0][0].in_channels
                latent = torch.randn((1, channels, height // 8, width // 8), generator=generator,
                                     device=accelerator.device, dtype=compute_dtype)
                batch = {"original_sizes_hw": torch.tensor([[height, width]]),
                         "target_sizes_hw": torch.tensor([[height, width]]), "crop_top_lefts": torch.zeros(1, 2)}
                with accelerator.autocast():
                    positive = _encode_prompt(text, item.get("prompt", ""))
                    negative = _encode_prompt(text, item.get("negative_prompt", ""))
                    scale = float(item.get("scale", 7.5))

                    def velocity(state, sigma):
                        timestep = flow_sigmas_to_timesteps(sigma.reshape(1), 1000)
                        if not args.flow_continuous_timesteps:
                            timestep = timestep.long().clamp(0, 999)
                        conditional = call_unet(args, model, state, timestep, positive, batch, compute_dtype)
                        if scale == 1:
                            return conditional
                        unconditional = call_unet(args, model, state, timestep, negative, batch, compute_dtype)
                        return unconditional + scale * (conditional - unconditional)

                    latent = integrate_velocity(velocity, latent, int(item.get("sample_steps", 30)), sampler, args.sample_flow_shift)
                raw = latent / args.vae_scale_factor + args.vae_shift_factor
                image = vae.decode(raw.to(vae.dtype)).sample.float().clamp(-1, 1)
                pixels = ((image[0].permute(1, 2, 0).cpu().numpy() + 1) * 127.5).round().astype(np.uint8)
                filename = destination / f"{args.output_name or 'model'}-s{step:07d}-e{epoch or 0:04d}-{index:03d}-{seed}.png"
                Image.fromarray(pixels).save(filename)
                if args.logging_dir:
                    try:
                        import wandb
                        accelerator.get_tracker("wandb").log({f"sample_{index}": wandb.Image(str(filename))}, step=step)
                    except (ImportError, KeyError, ValueError):
                        pass
    finally:
        text.llm_adapter = wrapped_adapter
    accelerator.wait_for_everyone()
