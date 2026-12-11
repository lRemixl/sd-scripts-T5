import argparse
import contextlib
import copy
import json
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from safetensors.torch import load_file, save_file

from library import jina_conditioning, latent_tar, train_util, config_util
from library.jina_tokenization import prepare_jina_text_inputs
from library.jina_sampling import integrate_velocity, preserve_sampling_state
from llm_adapter_lib.jina.jina_to_sdxl_adapter_v3 import JinaToSDXLAdapterV3


def args(network=False, extra=()):
    import sdxl_train, sdxl_train_network
    parser = sdxl_train_network.setup_parser() if network else sdxl_train.setup_parser()
    result = parser.parse_args(["--adapter_jina", "--flow_model", *extra])
    jina_conditioning.normalize_args(result)
    return result


@pytest.mark.parametrize("network", [False, True])
@pytest.mark.parametrize("length", [1, 76, 77, 78, 513, 1024])
def test_context_length_and_default_flags(network, length):
    config = args(network, ["--max_token_length", str(length)])
    assert config.jina_max_length == length
    assert config.use_llm_as_text_encoder and config.jina_adapter_cross_attn_mask
    assert config.adapter_already_mha and config.jina_adapter_version == "v3"
    assert config.flow_full_noise_ratio == 0
    assert not config.flow_continuous_timesteps


@pytest.mark.parametrize("network", [False, True])
def test_explicit_jina_length_overrides_shared_length(network):
    assert args(network).jina_max_length == 512
    config = args(network, ["--max_token_length", "78", "--jina_max_length", "513"])
    assert config.jina_max_length == 513


@pytest.mark.parametrize("backend", ["networks.lora", "lycoris.kohya"])
def test_adapter_lora_defaults_need_no_explicit_target_list(backend):
    if backend == "lycoris.kohya":
        pytest.importorskip(backend)
    from library.jina_training import build_network
    config = args(True, ["--network_module", backend, "--network_train_adapter_only",
                         "--network_dim", "2", "--network_alpha", "2", "--text_encoder_lr", "0.0002"])
    assert config.jina_adapter_lora_targets == ["*"]
    adapter = tiny_adapter().requires_grad_(False)
    network, groups = build_network(config, adapter, nn.Module(), None)
    assert network.text_encoder_loras
    assert not network.unet_loras
    assert all(group["lr"] == 0.0002 for group in groups if group.get("params"))
    assert config.resolved_adapter_lora_targets == jina_conditioning.resolve_adapter_targets(adapter)


@pytest.mark.parametrize("length", [0, -1, 1025])
def test_invalid_context_lengths(length):
    with pytest.raises(ValueError, match="1 through 1024"):
        args(extra=["--max_token_length", str(length)])


def test_shared_legacy_verification_rejects_non_clip_lengths():
    with pytest.raises(ValueError, match="CLIP mode"):
        train_util.verify_training_args(SimpleNamespace(max_token_length=513, adapter_jina=False))


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def __call__(self, texts, **kwargs):
        length = kwargs["max_length"]
        return {"input_ids": torch.ones(len(texts), length + 2, dtype=torch.long),
                "attention_mask": torch.ones(len(texts), length + 2, dtype=torch.long)}


@pytest.mark.parametrize("length", [1, 76, 77, 78, 513, 1024])
def test_truncate_before_padding(length):
    inputs = prepare_jina_text_inputs(Tokenizer(), ["one", "two"], length)
    assert inputs["input_ids"].shape == (2, ((length + 76) // 77) * 77)
    assert torch.equal(inputs["attention_mask"].sum(dim=1), torch.tensor([length, length]))
    assert not inputs["attention_mask"][:, length:].any()


def tiny_adapter():
    return JinaToSDXLAdapterV3(llm_dim=4, sdxl_seq_dim=8, sdxl_pooled_dim=6,
                             n_attention_blocks=1, num_heads=2)


class Encoder:
    def __init__(self):
        self.model = nn.Linear(4, 4)
        self.tokenizer = Tokenizer()

    def __call__(self, captions):
        batch = len(captions)
        device = self.model.weight.device
        return {"jina_hidden_states_selected_layers": self.model(torch.ones(batch, 3, 5, 4, device=device)),
                "jina_mean_pooled_state": self.model(torch.ones(batch, 4, device=device)),
                "attention_mask": torch.ones(batch, 5, dtype=torch.long, device=device)}


def test_frozen_encoder_trainable_adapter():
    encoder = Encoder()
    wrapper = jina_conditioning.JinaAndAdapter(encoder, tiny_adapter())
    wrapper.train()
    assert not encoder.model.training
    assert not any(parameter.requires_grad for parameter in encoder.model.parameters())
    output = wrapper(["one", "two"])
    (output["prompt_embeds"].square().mean() + output["pooled_prompt_embeds"].square().mean()).backward()
    assert all(parameter.grad is None for parameter in encoder.model.parameters())
    assert wrapper.llm_adapter.mean_pooled_projection[0].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("backend", ["kohya", "lycoris"])
def test_builtin_adapter_lora_save_reload_and_merge(tmp_path, backend):
    if backend == "kohya":
        from networks import lora
    else:
        lora = pytest.importorskip("lycoris.kohya")
    adapter = tiny_adapter().eval().requires_grad_(False)
    baseline = copy.deepcopy(adapter)
    targets = jina_conditioning.resolve_adapter_targets(adapter, ["seq_projection.*"])
    options = {"adapter_target_modules": targets}
    unet = nn.Module()
    if backend == "lycoris":
        from library.lycoris_sdxl import configure_jina_adapter_lycoris_preset
        configure_jina_adapter_lycoris_preset(lora, options, adapter, ["^seq_projection\\.(0|4)$"])
    network = lora.create_network(1, 2, 2, None, adapter, unet, **options)
    assert len(network.text_encoder_loras) == 2
    network.apply_to(adapter, unet, True, False)
    for layer in network.text_encoder_loras:
        nn.init.normal_(layer.lora_up.weight, std=0.01)
    states, pooled, mask = torch.randn(1, 3, 5, 4), torch.randn(1, 4), torch.ones(1, 5)
    expected = adapter(states, pooled, mask)
    sum(value.square().mean() for value in expected).backward()
    assert all(layer.lora_up.weight.grad is not None for layer in network.text_encoder_loras)
    path = str(tmp_path / "adapter-lora.safetensors")
    network.save_weights(path, None, {"ss_text_encoder": "jina-clip-v2"})
    restored, weights = lora.create_network_from_weights(1, path, None, baseline, unet, for_inference=True, **options)
    restored.merge_to(baseline, unet, weights, torch.float32, "cpu")
    actual = baseline(states, pooled, mask)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("sampler", ["flow_euler", "flow_heun"])
def test_rf_integration_sign_and_endpoints(sampler):
    initial = torch.full((1, 4, 2, 2), 3.0)
    result = integrate_velocity(lambda state, sigma: torch.full_like(state, 2.0), initial, 7, sampler, 2.5)
    torch.testing.assert_close(result, torch.ones_like(result))


def test_sampling_restores_modes_rng_and_vae_on_error():
    model = nn.Sequential(nn.Linear(2, 2), nn.Dropout()).train()
    model[0].eval()
    vae = nn.Linear(2, 2).double()
    before = torch.get_rng_state()
    with pytest.raises(RuntimeError):
        with preserve_sampling_state([model], vae):
            torch.rand(10)
            vae.float()
            raise RuntimeError("sampling failure")
    assert model.training and not model[0].training
    assert vae.weight.dtype == torch.float64
    assert torch.equal(torch.get_rng_state(), before)


def test_local_tar_round_trip_and_stale_metadata(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    original = torch.randn(32, 4, 8).bfloat16()
    np.savez(source / "one.npz", latents=original.view(torch.uint16).numpy(), latents_dtype="bfloat16",
             original_size=[64, 32], crop_ltrb=[0, 0, 64, 32])
    caption = "<<<ANIME_MULTI_CAPTIONS_V5>>>\nmultiline\ncaption"
    (source / "one_merged_captions.txt").write_text(caption, encoding="utf-8")
    archive, metadata = latent_tar.package_latents(source, tmp_path / "latents.tar")
    entries = latent_tar.dataset_entries(archive)
    assert entries[0][1:] == (caption, (64, 32))
    loaded = train_util.load_latents_from_disk(entries[0][0])
    np.testing.assert_array_equal(loaded[0], original.float().numpy())
    record = json.loads(metadata.read_text(encoding="utf-8"))
    record["offset_data"] += 512
    metadata.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="Stale"):
        latent_tar.dataset_entries(archive)


def test_cache_grouping_equal_area_and_augmentation():
    records = [SimpleNamespace(bucket_reso=shape) for shape in [(64, 32), (32, 64), (64, 32), (32, 64)]]
    subset = SimpleNamespace(flip_aug=False, alpha_mask=False, random_crop=False)
    ordered = sorted(records, key=lambda info: train_util.latent_cache_batch_sort_key(info, subset))
    assert [info.bucket_reso for info in ordered] == [(32, 64), (32, 64), (64, 32), (64, 32)]
    assert train_util.latent_cache_batch_sort_key(records[0], subset) != train_util.latent_cache_batch_sort_key(
        records[0], SimpleNamespace(flip_aug=True, alpha_mask=False, random_crop=False))


def test_original_noising_contract_and_continuous_opt_in():
    config = args(extra=["--mixed_precision", "bf16"])
    scheduler = SimpleNamespace(config=SimpleNamespace(num_train_timesteps=1000))
    latents = torch.randn(2, 4, 2, 2)
    sigma = torch.tensor([0.12345, 1.0])
    discrete = train_util.get_noise_noisy_latents_and_timesteps(config, scheduler, latents, pre_sampled_sigmas=sigma)
    assert len(discrete) == 4
    assert discrete[2].tolist() == [123, 999]
    config.flow_continuous_timesteps = True
    continuous = train_util.get_noise_noisy_latents_and_timesteps(config, scheduler, latents, pre_sampled_sigmas=sigma)
    torch.testing.assert_close(continuous[2], sigma * 1000)
    config.fp32_parameters_bf16_autocast = True
    assert train_util.prepare_model_parameter_dtype(config, torch.bfloat16) == torch.float32


def test_squared_euclidean_ot_keeps_endpoint_radii():
    first = torch.tensor([[1.0, 0.0], [2.0, 0.0]], dtype=torch.bfloat16)
    second = torch.tensor([[3.0, 0.0], [1.0, 0.0]], dtype=torch.bfloat16)
    cost, (rows, columns) = train_util.optimal_transport_assignment(first, second, "squared_euclidean", backend="scipy")
    assert cost.dtype == torch.float32
    torch.testing.assert_close(cost, torch.tensor([[2.0, 0.0], [0.5, 0.5]]))
    assert rows.tolist() == [0, 1] and columns.tolist() == [1, 0]


def test_dataset_nlp_and_local_tar_batch(tmp_path):
    from library.jina_training import build_dataset
    source = tmp_path / "source"
    source.mkdir()
    np.savez(source / "one.npz", latents=np.zeros((32, 8, 8), np.float16),
             original_size=[64, 64], crop_ltrb=[0, 0, 64, 64])
    (source / "one.txt").write_text("One sentence.\nA second sentence.", encoding="utf-8")
    archive, _ = latent_tar.package_latents(source, tmp_path / "dataset.tar")
    config_path = tmp_path / "dataset.toml"
    config_path.write_text(f'''[general]
caption_format = "nlp"
[[datasets]]
resolution = 64
batch_size = 1
natural_language_caption_loss_weight = 0.25
[[datasets.subsets]]
image_dir = '{archive.as_posix()}'
''', encoding="utf-8")
    config = args(extra=["--dataset_config", str(config_path), "--max_token_length", "513"])
    dataset = build_dataset(config)
    dataset.set_current_epoch(1)
    batch = dataset[0]
    assert batch["latents"].shape == (1, 32, 8, 8)
    assert "second sentence" in batch["captions"][0]
    assert batch["loss_weights"].tolist() == [0.25]


@pytest.mark.parametrize("loader_name", ["standard", "custom"])
def test_clip_free_loader_never_constructs_clip(tmp_path, monkeypatch, loader_name):
    from library import sdxl_model_util, custom_sdxl_utils
    module = sdxl_model_util if loader_name == "standard" else custom_sdxl_utils

    class TinyModel(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(2))

    def forbidden(*args, **kwargs):
        raise AssertionError("CLIP construction must be skipped")

    path = tmp_path / "clip-free.safetensors"
    save_file({"model.diffusion_model.weight": torch.ones(2), "first_stage_model.weight": torch.ones(2)}, str(path))
    monkeypatch.setattr(module, "init_empty_weights", contextlib.nullcontext)
    monkeypatch.setattr(module.sdxl_original_unet, "SdxlUNet2DConditionModel", TinyModel)
    monkeypatch.setattr(module, "CLIPTextConfig", forbidden)
    monkeypatch.setattr(module, "AutoencoderKL", TinyModel)
    monkeypatch.setattr(module.model_util, "create_vae_diffusers_config", lambda: {})
    monkeypatch.setattr(module.model_util, "convert_ldm_vae_checkpoint", lambda state, config: {"weight": torch.ones(2)})
    if loader_name == "standard":
        result = module.load_models_from_sdxl_checkpoint("sdxl", str(path), "cpu", skip_text_encoders=True)
    else:
        result = module.load_custom_sdxl_checkpoint(str(path), "cpu", skip_text_encoders=True)
    assert result[0] is None and result[1] is None and result[4] is None
    assert torch.equal(result[3].weight, torch.ones(2))
    # Save with absent encoders through the real saver, then reload both paths.
    monkeypatch.setattr(sdxl_model_util.model_util, "convert_vae_state_dict", lambda state: state)
    saved = tmp_path / "resaved.safetensors"
    sdxl_model_util.save_stable_diffusion_checkpoint(
        str(saved), None, None, result[3], 1, 2, None, result[2], None, {}, None
    )
    assert not any(key.startswith("conditioner.") for key in load_file(str(saved)))
    if loader_name == "standard":
        restored = module.load_models_from_sdxl_checkpoint("sdxl", str(saved), "cpu", skip_text_encoders=True)
    else:
        restored = module.load_custom_sdxl_checkpoint(str(saved), "cpu", skip_text_encoders=True)
    assert restored[0] is None and restored[1] is None


def test_diffusers_directory_omits_all_clip_components(tmp_path, monkeypatch):
    import diffusers
    from library import sdxl_train_util, sdxl_model_util

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(2))

    received = []

    class Pipeline:
        @staticmethod
        def from_pretrained(path, **kwargs):
            received.append(kwargs)
            assert kwargs["text_encoder"] is None and kwargs["text_encoder_2"] is None
            assert kwargs["tokenizer"] is None and kwargs["tokenizer_2"] is None
            return SimpleNamespace(text_encoder=None, text_encoder_2=None, vae=TinyModel(), unet=TinyModel())

    monkeypatch.setattr(diffusers, "StableDiffusionXLPipeline", Pipeline)
    monkeypatch.setattr(sdxl_model_util, "convert_diffusers_unet_state_dict_to_sdxl", lambda state: state)
    monkeypatch.setattr(sdxl_train_util, "init_empty_weights", contextlib.nullcontext)
    monkeypatch.setattr(sdxl_train_util.sdxl_original_unet, "SdxlUNet2DConditionModel", TinyModel)
    result = sdxl_train_util._load_target_model(str(tmp_path), None, "sdxl", torch.float32,
                                             model_dtype=torch.float32, skip_text_encoders=True)
    assert received and result[1] is None and result[2] is None


def test_custom_32_channel_loader_preserves_fp32_parameter_storage(tmp_path, monkeypatch):
    from library import custom_sdxl_utils

    class UNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_blocks = nn.ModuleList([nn.Sequential(nn.Conv2d(4, 2, 1))])
            self.out = nn.Sequential(nn.Identity(), nn.Identity(), nn.Conv2d(2, 4, 1))

    class VAE(nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(2))

    reference = UNet()
    custom_sdxl_utils.patch_unet_for_latent_channels(reference, 32)
    checkpoint = {"model.diffusion_model." + name: value.detach().bfloat16() for name, value in reference.state_dict().items()}
    path = tmp_path / "flux2-clip-free.safetensors"
    save_file(checkpoint, str(path))
    monkeypatch.setattr(custom_sdxl_utils.sdxl_original_unet, "SdxlUNet2DConditionModel", UNet)
    monkeypatch.setattr(custom_sdxl_utils, "init_empty_weights", contextlib.nullcontext)
    monkeypatch.setattr(custom_sdxl_utils, "AutoencoderKL", VAE)
    monkeypatch.setattr(custom_sdxl_utils.model_util, "create_vae_diffusers_config", lambda: {})
    monkeypatch.setattr(custom_sdxl_utils.model_util, "convert_ldm_vae_checkpoint", lambda *args: {"weight": torch.ones(2)})
    result = custom_sdxl_utils.load_custom_sdxl_checkpoint(str(path), "cpu", dtype=torch.bfloat16,
                                                        custom_vae_type="flux2", skip_text_encoders=True,
                                                        unet_dtype=torch.float32)
    assert result[0] is None and result[1] is None
    model = result[3]
    assert model.input_blocks[0][0].in_channels == 32 and model.out[2].out_channels == 32
    assert all(parameter.dtype == torch.float32 for parameter in model.parameters())
    for name, tensor in model.state_dict().items():
        torch.testing.assert_close(tensor, checkpoint["model.diffusion_model." + name].float())


@pytest.mark.parametrize("preset_name", ["full", "full-no-timestep", "full-no-timesteps",
                                       "full-no-shared-timestep", "full-no-shared-timesteps"])
@pytest.mark.parametrize("wrapped", [False, True])
def test_real_lycoris_preset_composition(preset_name, wrapped):
    backend = pytest.importorskip("lycoris.kohya")
    from library.lycoris_sdxl import configure_sdxl_lycoris_preset, configure_jina_adapter_lycoris_preset

    class ResnetBlock2D(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb_layers = nn.Sequential(nn.SiLU(), nn.Linear(4, 4))
            self.in_layers = nn.Sequential(nn.Conv2d(4, 4, 3, padding=1))

    model = nn.Module()
    model.input_blocks = nn.ModuleList([nn.Sequential(nn.Conv2d(4, 4, 3)), nn.Sequential(ResnetBlock2D())])
    model.out = nn.Sequential(nn.GroupNorm(1, 4), nn.SiLU(), nn.Conv2d(4, 4, 3))
    model.time_embed = nn.Sequential(nn.Linear(4, 4), nn.SiLU(), nn.Linear(4, 4))
    if wrapped:
        model = nn.Sequential(model)
    original = copy.deepcopy(backend.PRESET["full"])
    options = {"preset": preset_name, "algo": "locon", "conv_dim": "2", "conv_alpha": "2"}
    configure_sdxl_lycoris_preset(backend, options, model)
    adapter = tiny_adapter().requires_grad_(False)
    configure_jina_adapter_lycoris_preset(backend, options, adapter)
    network = backend.create_network(1, 2, 2, None, adapter, model, **options)
    names = [layer.lora_name for layer in network.unet_loras]
    assert any("input_blocks_0_0" in name for name in names)
    assert any("out_2" in name for name in names)
    assert any("in_layers" in name for name in names)
    if preset_name.startswith("full-no-shared-"):
        assert not any("time_embed" in name for name in names)
        assert any("emb_layers" in name for name in names)
    elif preset_name != "full":
        assert not any("time_embed" in name or "emb_layers" in name for name in names)
    else:
        assert any("time_embed" in name for name in names)
        assert any("emb_layers" in name for name in names)
    assert network.text_encoder_loras
    assert backend.PRESET["full"] == original

    # Compare the complete constructed module set, not only a few key names.
    # The new preset must differ from full by exactly its two shared MLP layers.
    if preset_name.startswith("full-no-shared-"):
        options = {"preset": "full", "algo": "locon", "conv_dim": "2", "conv_alpha": "2"}
        configure_sdxl_lycoris_preset(backend, options, model)
        configure_jina_adapter_lycoris_preset(backend, options, adapter)
        full_network = backend.create_network(1, 2, 2, None, adapter, model, **options)
        full_names = {layer.lora_name for layer in full_network.unet_loras}
        shared_names = {name for name in full_names if "time_embed" in name}
        assert len(shared_names) == 2
        assert set(names) == full_names - shared_names
        assert {layer.lora_name for layer in network.text_encoder_loras} == {
            layer.lora_name for layer in full_network.text_encoder_loras
        }


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_masked_attention_gradients_and_padding(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from library.sdxl_original_unet import BasicTransformerBlock
    block = BasicTransformerBlock(8, 2, 4, cross_attention_dim=8).to(device).train()
    block.gradient_checkpointing = True
    features = torch.randn(2, 3, 8, device=device, requires_grad=True)
    context = torch.randn(2, 5, 8, device=device, requires_grad=True)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], device=device, dtype=torch.bool)
    actual = block(features, context, cross_attention_mask=mask)
    altered = context.detach().clone()
    altered[0, 3:] = 1000
    expected = block(features, altered, cross_attention_mask=mask)
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    assert torch.isfinite(features.grad).all()
    assert not context.grad[0, 3:].any()


@pytest.mark.parametrize("network", [False, True])
@pytest.mark.parametrize("selection", ["unet", "adapter", "both"])
def test_two_step_training_matrix(tmp_path, monkeypatch, network, selection):
    """Exercise the real optimizer, dataset, loss, save and trainer dispatch path."""
    from library import jina_training
    from library.sdxl_original_unet import Transformer2DModel

    class TinyUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = Transformer2DModel(2, 16, in_channels=32, cross_attention_dim=8)

        def forward(self, latent, timesteps, context, vector, cross_attention_mask=None):
            return self.transformer(latent, context, cross_attention_mask=cross_attention_mask) + vector.mean(dim=1)[:, None, None, None]

    source = tmp_path / "latents"
    source.mkdir()
    for index in range(3):
        np.savez(source / f"{index}.npz", latents=np.random.default_rng(42 + index).normal(size=(32, 8, 8)).astype(np.float32),
                 original_size=[64, 64], crop_ltrb=[0, 0, 64, 64])
        (source / f"{index}.txt").write_text("A training caption.", encoding="utf-8")
    config_path = tmp_path / "dataset.toml"
    config_path.write_text(f'''[[datasets]]
resolution = 64
batch_size = 1
[[datasets.subsets]]
image_dir = '{source.as_posix()}'
latents_only = true
caption_extension = '.txt'
''', encoding="utf-8")
    extra = ["--dataset_config", str(config_path), "--output_dir", str(tmp_path / "output"),
             "--max_train_steps", "2", "--max_data_loader_n_workers", "0", "--save_every_n_steps", "1",
             "--optimizer_type", "AdamW", "--learning_rate", "0.001", "--seed", "42"]
    if network:
        extra += ["--network_module", "networks.lora", "--network_dim", "2", "--network_alpha", "2"]
        if selection == "unet":
            extra += ["--network_train_unet_only"]
        elif selection == "adapter":
            extra += ["--network_train_adapter_only"]
    else:
        extra += ["--adapter_learning_rate", "0" if selection == "unet" else "0.001"]
        if selection == "adapter":
            extra += ["--learning_rate", "0"]
    if selection == "both":
        extra += ["--save_state"]
    config = args(network, extra)
    retained = {}

    def models(config, accelerator, dtype):
        unet = TinyUNet().to(accelerator.device)
        config.vae_scale_factor, config.vae_shift_factor = 1.0, 0.0
        retained["unet"] = unet
        retained["initial_unet"] = {name: value.clone() for name, value in unet.state_dict().items()}
        return unet, nn.Linear(1, 1), None

    def encoder(config, device, train_adapter=False):
        state = Encoder()
        state.model.to(device)
        wrapper = jina_conditioning.JinaAndAdapter(state, tiny_adapter().to(device))
        retained["wrapper"] = wrapper
        retained["initial_adapter"] = {name: value.clone() for name, value in wrapper.llm_adapter.state_dict().items()}
        return wrapper

    def checkpoint(file, encoder1, encoder2, unet, epoch, step, info, vae, scale, metadata, dtype):
        assert encoder1 is None and encoder2 is None
        save_file({name: value.detach().cpu().contiguous() for name, value in unet.state_dict().items()}, file, metadata)

    monkeypatch.setattr(jina_training, "load_models", models)
    monkeypatch.setattr(jina_conditioning, "load_conditioning", encoder)
    monkeypatch.setattr(jina_training.sdxl_model_util, "save_stable_diffusion_checkpoint", checkpoint)
    jina_training.train(config, network=network)
    files = list((tmp_path / "output").glob("*.safetensors"))
    assert files and any("final" in path.name for path in files)
    assert any("step-0000001" in path.name for path in files)
    wrapper = retained["wrapper"]
    assert not any(parameter.requires_grad or parameter.grad is not None for parameter in wrapper.encoder.model.parameters())
    if selection == "both":
        first_progress = torch.load(tmp_path / "output" / "model-final-state" / "custom_checkpoint_0.pkl", weights_only=False)
        assert first_progress["epoch"] == 0 and first_progress["batch_in_epoch"] == 2
        config.resume = str(tmp_path / "output" / "model-step-0000001-state")
        config.max_train_steps = 3
        jina_training.train(config, network=network)
        assert (tmp_path / "output" / "model-step-0000003.safetensors").exists()
        restored_progress = torch.load(tmp_path / "output" / "model-final-state" / "custom_checkpoint_0.pkl", weights_only=False)
        assert restored_progress["global_step"] == 3
    if not network:
        final = wrapper.llm_adapter.module if hasattr(wrapper.llm_adapter, "module") else wrapper.llm_adapter
        adapter_changed = any(not torch.equal(value, retained["initial_adapter"][name]) for name, value in final.state_dict().items())
        unet_changed = any(not torch.equal(value, retained["initial_unet"][name]) for name, value in retained["unet"].state_dict().items())
        assert adapter_changed == (selection != "unet")
        assert unet_changed == (selection != "adapter")


@pytest.mark.parametrize("selection", ["unet", "adapter", "both"])
def test_two_step_lycoris_training(tmp_path, monkeypatch, selection):
    pytest.importorskip("lycoris.kohya")
    import sys
    original = args

    def lycoris_args(network=False, extra=()):
        config = original(network, extra)
        if network:
            config.network_module = "lycoris.kohya"
            config.network_args = ["preset=full-no-timestep", "algo=locon", "conv_dim=2", "conv_alpha=2"]
        return config

    monkeypatch.setattr(sys.modules[__name__], "args", lycoris_args)
    test_two_step_training_matrix(tmp_path, monkeypatch, True, selection)


def test_adapter_healing_training(tmp_path, monkeypatch):
    import sys
    original = args

    def healing_args(network=False, extra=()):
        config = original(network, extra)
        config.jina_adapter_lr_healing_scheduler = True
        config.lr_scheduler = "linear"
        config.lr_decay_steps = 2
        return config

    monkeypatch.setattr(sys.modules[__name__], "args", healing_args)
    test_two_step_training_matrix(tmp_path, monkeypatch, False, "adapter")


def test_compiled_fp32_adapter_preserves_keys_and_gradients():
    config = args(extra=["--torch_compile_jina_adapter", "--jina_adapter_fp32", "--dynamo_backend", "eager"])
    adapter = tiny_adapter()
    adapter.fp32_compute = True
    keys, identities = list(adapter.state_dict()), [id(parameter) for parameter in adapter.parameters()]
    jina_conditioning.compile_jina_adapter_if_requested(config, adapter)
    assert list(adapter.state_dict()) == keys
    assert [id(parameter) for parameter in adapter.parameters()] == identities
    with torch.autocast("cpu", dtype=torch.bfloat16):
        sequence, pooled = adapter(torch.randn(1, 3, 5, 4), torch.randn(1, 4), torch.ones(1, 5))
    assert sequence.dtype == torch.float32 and pooled.dtype == torch.float32
    (sequence.square().mean() + pooled.square().mean()).backward()
    assert torch.isfinite(adapter.mean_pooled_projection[0].weight.grad).all()


def test_metadata_fallback_keeps_tensors_and_loading_fields(tmp_path):
    import logging
    from library.safetensors_metadata import save_weights_with_metadata_fallback
    weights = {"lora_te_seq_projection_0.lora_up.weight": torch.randn(4, 2)}
    minimum = {"ss_network_module": "networks.lora", "ss_jina_adapter_version": "v3"}
    metadata = {**minimum, "ss_tag_frequency": json.dumps({"quote\" and art 🎨": 1}) * 1000}
    path = tmp_path / "network.safetensors"

    def save(file, dtype, meta):
        save_file(weights, file, meta)

    reduction = save_weights_with_metadata_fallback(save, str(path), None, metadata, minimum,
                                                   logging.getLogger(__name__), max_metadata_bytes=1024)
    assert reduction == "caption_frequency"
    torch.testing.assert_close(load_file(str(path))[next(iter(weights))], next(iter(weights.values())))
    from safetensors import safe_open
    with safe_open(path, framework="pt") as handle:
        assert handle.metadata()["ss_jina_adapter_version"] == "v3"
        assert "ss_tag_frequency" not in handle.metadata()


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_image_preview_writes_png_and_preserves_training_state(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from library.jina_sampling import sample_images
    from networks.lora import LoRAModule
    observed_training = []

    class PreviewUNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.input_blocks = nn.ModuleList([nn.Sequential(nn.Conv2d(4, 4, 1))])

        def forward(self, latent, timestep, context, vector, **kwargs):
            observed_training.append(network[0].training)
            return self.input_blocks[0](latent) + context.mean() * 0.01 + vector.mean() * 0.01

    class VAE(nn.Module):
        def __init__(self):
            super().__init__()
            self.anchor = nn.Parameter(torch.ones(1), requires_grad=False)

        @property
        def dtype(self):
            return self.anchor.dtype

        def decode(self, latent):
            return SimpleNamespace(sample=torch.nn.functional.interpolate(latent[:, :3], scale_factor=8))

    prompts = tmp_path / "prompts.json"
    prompts.write_text(json.dumps([dict(prompt="A lake", negative_prompt="", width=64, height=64,
                                       sample_steps=2, scale=3, seed=12)]), encoding="utf-8")
    config = args(extra=["--sample_prompts", str(prompts), "--sample_every_n_steps", "1",
                         "--output_dir", str(tmp_path)])
    config.vae_scale_factor, config.vae_shift_factor = 0.6043, 0.0760
    unet = PreviewUNet().to(device).train()
    network = nn.ModuleList([LoRAModule("stem", unet.input_blocks[0][0], lora_dim=2, dropout=0.5)]).to(device).train()
    network[0].apply_to()
    nn.init.normal_(network[0].lora_up.weight, std=0.01)
    encoder = Encoder()
    encoder.model.to(device)
    wrapper = jina_conditioning.JinaAndAdapter(encoder, tiny_adapter().to(device)).train()
    vae = VAE().double()
    accelerator = SimpleNamespace(device=torch.device(device), is_main_process=True,
                                  unwrap_model=lambda model: model, autocast=contextlib.nullcontext,
                                  wait_for_everyone=lambda: None)
    before = torch.get_rng_state()
    sample_images(config, accelerator, unet, wrapper, vae, None, 1, network=network)
    assert torch.equal(torch.get_rng_state(), before)
    assert unet.training and wrapper.training and wrapper.llm_adapter.training
    assert network.training and network[0].training and observed_training and not any(observed_training)
    assert vae.dtype == torch.float64 and vae.anchor.device.type == "cpu"
    first = next((tmp_path / "sample").glob("*.png")).read_bytes()
    sample_images(config, accelerator, unet, wrapper, vae, None, 2, network=network)
    images = sorted((tmp_path / "sample").glob("*.png"))
    assert len(images) == 2 and images[1].read_bytes() == first


def test_caption_preview_cli_preserves_explicit_multiline_nlp(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    from PIL import Image
    source = tmp_path / "images"
    source.mkdir()
    Image.new("RGB", (64, 64)).save(source / "ordinary-name.png")
    (source / "ordinary-name.txt").write_text("One sentence.\nA second sentence.", encoding="utf-8")
    dataset = tmp_path / "dataset.toml"
    dataset.write_text(f'''[general]
caption_extension = '.txt'
caption_format = 'nlp'
[[datasets]]
resolution = 64
[[datasets.subsets]]
image_dir = '{source.as_posix()}'
''', encoding="utf-8")
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / "preview"
    result = subprocess.run([sys.executable, str(root / "tools/preview_dataset_captions.py"),
                             "--dataset-config", str(dataset), "--output-dir", str(output),
                             "--samples-per-image", "1"], cwd=root, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    previews = list(output.rglob("*.txt"))
    assert previews and "second sentence" in previews[0].read_text(encoding="utf-8")
