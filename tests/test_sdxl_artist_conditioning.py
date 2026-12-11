import json
from types import SimpleNamespace

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from safetensors.torch import save_file

from llm_adapter_lib.jina.artist_conditioning import (
    SDXLArtistConditioningLibrary,
    apply_artist_conditioning_to_text_conds,
    build_manifest,
    configure_artist_conditioning_training,
    format_artist_prompts,
    load_artist_conditioning_library,
    pack_artist_conditioning_batch,
    read_artist_names,
    save_artist_conditioning_library,
)
from llm_adapter_lib.jina.export_sdxl_artist_conditioning import (
    CLIP_G_PREFIX,
    CLIP_L_PREFIX,
    convert_sdxl_clip_g_checkpoint,
    encode_artist_batch,
    extract_sdxl_clip_state_dicts,
    filter_names_missing_from_library,
    finalize_text_encoder,
    merge_artist_conditioning_library,
    validate_extension_compatibility,
)


def _valid_library_parts(dtype=torch.float16):
    embeddings = torch.arange(5 * 2048, dtype=torch.float32).reshape(5, 2048).to(dtype)
    offsets = torch.tensor([0, 2, 5], dtype=torch.int64)
    lengths_l = torch.tensor([2, 2], dtype=torch.int32)
    lengths_g = torch.tensor([1, 3], dtype=torch.int32)
    names = ["Artist One", "Artist Two"]
    prompts = list(names)
    manifest = build_manifest(
        names,
        prompts,
        offsets,
        lengths_l,
        lengths_g,
        dtype,
        {"path": "model.safetensors"},
        "{name}",
    )
    return embeddings, offsets, lengths_l, lengths_g, manifest


def test_artist_list_treats_hash_prefixed_lines_as_names_and_ignores_normalized_duplicates(tmp_path, caplog):
    path = tmp_path / "artists.txt"
    path.write_text("# heading\nArtist One\n\n artist   one \nArtist Two\n", encoding="utf-8")
    assert read_artist_names(str(path)) == ["# heading", "Artist One", "Artist Two"]
    assert "Ignoring duplicate artist" in caplog.text


def test_extension_filters_existing_names_and_merges_rows():
    existing = _valid_library_parts()
    additions, skipped = filter_names_missing_from_library(
        [" artist   one ", "#b7282e", "New Artist"], existing[4]
    )
    assert additions == ["#b7282e", "New Artist"]
    assert skipped == [" artist   one "]

    new_sequences = [
        torch.full((1, 2048), 10.0, dtype=torch.float16),
        torch.full((2, 2048), 20.0, dtype=torch.float16),
    ]
    merged = merge_artist_conditioning_library(
        {
            "embeddings": existing[0],
            "offsets": existing[1],
            "clip_l_lengths": existing[2],
            "clip_g_lengths": existing[3],
        },
        existing[4],
        additions,
        additions,
        new_sequences,
        [1, 2],
        [1, 1],
        output_dtype=torch.float16,
        source={"path": "model.safetensors"},
        artist_format="{name}",
    )
    embeddings, offsets, lengths_l, lengths_g, manifest = merged
    assert embeddings.shape == (8, 2048)
    assert offsets.tolist() == [0, 2, 5, 6, 8]
    assert lengths_l.tolist() == [2, 2, 1, 2]
    assert lengths_g.tolist() == [1, 3, 1, 1]
    assert [entry["name"] for entry in manifest["artists"]] == [
        "Artist One",
        "Artist Two",
        "#b7282e",
        "New Artist",
    ]
    torch.testing.assert_close(embeddings[5:6], new_sequences[0])
    torch.testing.assert_close(embeddings[6:8], new_sequences[1])


def test_extension_rejects_incompatible_format_dtype_and_checkpoint():
    parts = _valid_library_parts()
    tensors = {
        "embeddings": parts[0],
        "offsets": parts[1],
        "clip_l_lengths": parts[2],
        "clip_g_lengths": parts[3],
    }
    source = {"size_bytes": 123, "clip_l_prefix": CLIP_L_PREFIX, "clip_g_prefix": CLIP_G_PREFIX}
    manifest = dict(parts[4])
    manifest["source"] = dict(source)

    validate_extension_compatibility(
        tensors, manifest, artist_format="{name}", output_dtype=torch.float16, source=source
    )
    with pytest.raises(ValueError, match="artist_format"):
        validate_extension_compatibility(
            tensors, manifest, artist_format="by {name}", output_dtype=torch.float16, source=source
        )
    with pytest.raises(ValueError, match="output_dtype"):
        validate_extension_compatibility(
            tensors, manifest, artist_format="{name}", output_dtype=torch.bfloat16, source=source
        )
    with pytest.raises(ValueError, match="different or incompatible"):
        validate_extension_compatibility(
            tensors,
            manifest,
            artist_format="{name}",
            output_dtype=torch.float16,
            source={**source, "size_bytes": 456},
        )


def test_artist_format_requires_exactly_one_name_field():
    assert format_artist_prompts(["Alice"], "by {name}") == ["by Alice"]
    with pytest.raises(ValueError, match="exactly one"):
        format_artist_prompts(["Alice"], "artist")
    with pytest.raises(ValueError, match="exactly one"):
        format_artist_prompts(["Alice"], "{name} by {name}")
    with pytest.raises(ValueError, match="exactly one"):
        format_artist_prompts(["Alice"], "{unknown}")


def test_artist_conditioning_library_round_trip_and_overwrite_guard(tmp_path):
    parts = _valid_library_parts()
    output = tmp_path / "artists.safetensors"
    tensor_path, manifest_path = save_artist_conditioning_library(str(output), *parts, overwrite=False)
    assert tensor_path == output
    assert manifest_path == output.with_suffix(".json")

    tensors, manifest = load_artist_conditioning_library(str(output))
    torch.testing.assert_close(tensors["embeddings"], parts[0])
    torch.testing.assert_close(tensors["offsets"], parts[1])
    assert [entry["name"] for entry in manifest["artists"]] == ["Artist One", "Artist Two"]

    with pytest.raises(FileExistsError, match="--overwrite"):
        save_artist_conditioning_library(str(output), *parts, overwrite=False)
    save_artist_conditioning_library(str(output), *parts, overwrite=True)


def test_artist_conditioning_library_rejects_nonfinite_and_bad_manifest(tmp_path):
    embeddings, offsets, lengths_l, lengths_g, manifest = _valid_library_parts()
    embeddings[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        save_artist_conditioning_library(
            str(tmp_path / "nan.safetensors"),
            embeddings,
            offsets,
            lengths_l,
            lengths_g,
            manifest,
        )

    checkpoint = tmp_path / "bad.safetensors"
    save_file(
        {
            "embeddings": torch.zeros(2, 2048),
            "offsets": torch.tensor([0, 2]),
            "clip_l_lengths": torch.tensor([2]),
            "clip_g_lengths": torch.tensor([2]),
        },
        str(checkpoint),
    )
    checkpoint.with_suffix(".json").write_text(
        json.dumps({"format": "wrong", "version": 1, "embedding_dim": 2048, "artists": [{}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="format or version"):
        load_artist_conditioning_library(str(checkpoint))


def test_training_lookup_and_pack_reuses_jina_padding_before_adding_a_chunk(tmp_path):
    output = tmp_path / "artists.safetensors"
    save_artist_conditioning_library(str(output), *_valid_library_parts(), overwrite=False)
    library = SDXLArtistConditioningLibrary(str(output))

    prompt = torch.arange(2 * 77 * 2048, dtype=torch.float32).reshape(2, 77, 2048)
    prompt.requires_grad_(True)
    mask = torch.zeros(2, 77, dtype=torch.bool)
    mask[0, :5] = True
    mask[1, :75] = True
    packed, packed_mask, details = pack_artist_conditioning_batch(
        prompt,
        mask,
        [[" artist   one "], ["Artist Two"]],
        library,
    )

    # 5+2 fits in the existing chunk, while 75+3 needs a second chunk.
    assert packed.shape == (2, 154, 2048)
    assert packed_mask.sum(dim=1).tolist() == [7, 78]
    torch.testing.assert_close(packed[0, :5], prompt[0, :5])
    torch.testing.assert_close(packed[0, 5:7], library.embeddings[:2].float())
    torch.testing.assert_close(packed[1, 75:78], library.embeddings[2:5].float())
    assert torch.count_nonzero(packed[0, 7:]) == 0
    assert details["resolved_names"] == (("Artist One",), ("Artist Two",))

    packed.sum().backward()
    assert torch.count_nonzero(prompt.grad[0, :5]) == 5 * 2048
    assert torch.count_nonzero(prompt.grad[0, 5:]) == 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_batched_artist_packing_preserves_holes_empty_rows_and_gradients(tmp_path, device, dtype):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    path = tmp_path / "artists.safetensors"
    save_artist_conditioning_library(str(path), *_valid_library_parts(), overwrite=False)
    library = SDXLArtistConditioningLibrary(str(path))
    source = torch.randn(3, 2048, 7, device=device, dtype=dtype, requires_grad=True)
    prompt = source.transpose(1, 2)
    mask = torch.tensor([[1, 0, 1, 0, 1, 0, 0], [0] * 7, [0, 1, 0, 1, 0, 0, 0]],
                        device=device, dtype=torch.bool)
    with torch.no_grad():
        prompt.masked_fill_(~mask.unsqueeze(-1), float("nan"))
    dynamic_cuda_indices = []

    class ObserveIndexing(TorchDispatchMode):
        def __torch_dispatch__(self, function, types, args=(), kwargs=None):
            if function == torch.ops.aten.index.Tensor:
                if any(index is not None and index.is_cuda and index.dtype == torch.bool for index in args[1]):
                    dynamic_cuda_indices.append(function)
            if function == torch.ops.aten.nonzero.default and args[0].is_cuda:
                dynamic_cuda_indices.append(function)
            return function(*args, **(kwargs or {}))

    with ObserveIndexing():
        packed, packed_mask, details = pack_artist_conditioning_batch(
            prompt, mask, [["Artist One"], ["Artist Two"], []], library, pad_multiple=4
        )
    assert dynamic_cuda_indices == []
    assert packed.shape == (3, 8, 2048)
    assert details["combined_lengths"] == (5, 3, 2)
    assert torch.isfinite(packed).all()
    torch.testing.assert_close(packed[0, :3], prompt[0].index_select(0, torch.tensor([0, 2, 4], device=device)))
    torch.testing.assert_close(packed[0, 3:5], library.embeddings[:2].to(device=device, dtype=dtype))
    torch.testing.assert_close(packed[1, :3], library.embeddings[2:5].to(device=device, dtype=dtype))
    torch.testing.assert_close(packed[2, :2], prompt[2].index_select(0, torch.tensor([1, 3], device=device)))
    assert packed_mask.sum(1).tolist() == [5, 3, 2]
    assert torch.count_nonzero(packed[~packed_mask]) == 0
    packed.sum().backward()
    expected_gradient = mask.unsqueeze(1).expand_as(source).to(dtype)
    torch.testing.assert_close(source.grad, expected_gradient, rtol=0, atol=0)


def test_training_pack_preserves_mixed_enabled_disabled_samples_and_errors_on_missing(tmp_path):
    output = tmp_path / "artists.safetensors"
    save_artist_conditioning_library(str(output), *_valid_library_parts(), overwrite=False)
    library = SDXLArtistConditioningLibrary(str(output))
    prompt = torch.ones(2, 77, 2048)
    mask = torch.zeros(2, 77, dtype=torch.bool)
    mask[:, :4] = True

    packed, packed_mask, _details = pack_artist_conditioning_batch(
        prompt, mask, [[], ["Artist Two", "Artist One"]], library
    )
    assert packed.shape == (2, 77, 2048)
    assert packed_mask.sum(dim=1).tolist() == [4, 9]

    with pytest.raises(KeyError, match="Not Present"):
        pack_artist_conditioning_batch(prompt, mask, [[], ["Not Present"]], library)


def test_training_pack_can_warn_and_skip_missing_artists_once(tmp_path, caplog):
    output = tmp_path / "artists.safetensors"
    save_artist_conditioning_library(str(output), *_valid_library_parts(), overwrite=False)
    library = SDXLArtistConditioningLibrary(str(output), allow_missing=True)
    prompt = torch.ones(2, 77, 2048)
    mask = torch.zeros(2, 77, dtype=torch.bool)
    mask[:, :4] = True

    packed, packed_mask, details = pack_artist_conditioning_batch(
        prompt,
        mask,
        [["Not Present", "Artist One"], [" not   present "]],
        library,
    )

    assert packed.shape == (2, 77, 2048)
    assert packed_mask.sum(dim=1).tolist() == [6, 4]
    assert details["resolved_names"] == (("Artist One",), ())
    assert details["artist_token_lengths"] == (2, 0)
    assert caplog.text.count("Skipping artist-conditioning entries missing") == 1
    assert caplog.text.count("'Not Present'") == 1

    # Normalized variants of the same missing name must not flood the log on
    # every batch/epoch.
    pack_artist_conditioning_batch(prompt, mask, [["NOT PRESENT"], []], library)
    assert caplog.text.count("Skipping artist-conditioning entries missing") == 1


def test_training_configuration_is_subset_scoped_and_requires_mask(tmp_path):
    output = tmp_path / "artists.safetensors"
    save_artist_conditioning_library(str(output), *_valid_library_parts(), overwrite=False)
    disabled_group = SimpleNamespace(
        datasets=[SimpleNamespace(subsets=[SimpleNamespace(enable_artist_conditioning_library=False)])]
    )
    encoder = SimpleNamespace()
    args = SimpleNamespace(
        artist_conditioning_library_path=str(output),
        use_llm_as_text_encoder=True,
        adapter_jina=True,
        jina_adapter_cross_attn_mask=True,
    )
    assert configure_artist_conditioning_training(args, disabled_group, encoder) is None
    assert not hasattr(encoder, "artist_conditioning_library")

    enabled_group = SimpleNamespace(
        datasets=[SimpleNamespace(subsets=[SimpleNamespace(enable_artist_conditioning_library=True)])]
    )
    args.jina_adapter_cross_attn_mask = False
    with pytest.raises(ValueError, match="cross_attn_mask"):
        configure_artist_conditioning_training(args, enabled_group, encoder)
    args.jina_adapter_cross_attn_mask = True
    args.artist_conditioning_allow_missing = True
    library = configure_artist_conditioning_training(args, enabled_group, encoder)
    assert encoder.artist_conditioning_library is library
    assert library.allow_missing is True


def test_apply_training_artist_conditioning_updates_sequence_not_pool(tmp_path):
    output = tmp_path / "artists.safetensors"
    save_artist_conditioning_library(str(output), *_valid_library_parts(), overwrite=False)
    encoder = SimpleNamespace(artist_conditioning_library=SDXLArtistConditioningLibrary(str(output)))
    prompt = torch.zeros(1, 77, 2048)
    pooled = torch.randn(1, 1280)
    mask = torch.zeros(1, 77, dtype=torch.bool)
    mask[:, :6] = True
    original = {
        "prompt_embeds": prompt,
        "pooled_prompt_embeds": pooled,
        "attention_mask": mask,
    }
    result = apply_artist_conditioning_to_text_conds(
        original,
        {"artist_conditioning_names": [["Artist One"]]},
        encoder,
    )
    assert result["attention_mask"].sum().item() == 8
    assert result["pooled_prompt_embeds"] is pooled
    assert original["prompt_embeds"].shape[1] == 77


def test_selective_checkpoint_extraction_ignores_unet_and_vae(tmp_path):
    checkpoint = tmp_path / "model.safetensors"
    save_file(
        {
            CLIP_L_PREFIX + "text_model.test": torch.tensor([1.0]),
            CLIP_G_PREFIX + "transformer.test": torch.tensor([2.0]),
            "model.diffusion_model.large_unused_tensor": torch.tensor([3.0]),
            "first_stage_model.large_unused_tensor": torch.tensor([4.0]),
        },
        str(checkpoint),
    )
    clip_l, clip_g = extract_sdxl_clip_state_dicts(str(checkpoint))
    assert set(clip_l) == {"text_model.test"}
    assert set(clip_g) == {CLIP_G_PREFIX + "transformer.test"}


def test_selective_checkpoint_extraction_rejects_missing_tower(tmp_path):
    checkpoint = tmp_path / "model.safetensors"
    save_file({CLIP_L_PREFIX + "text_model.test": torch.tensor([1.0])}, str(checkpoint))
    with pytest.raises(ValueError, match="No CLIP-G"):
        extract_sdxl_clip_state_dicts(str(checkpoint))


def test_clip_g_openclip_conversion_splits_qkv_and_maps_penultimate_stack_keys():
    prefix = CLIP_G_PREFIX + "transformer.resblocks.0."
    in_projection = torch.arange(18, dtype=torch.float32).reshape(6, 3)
    converted = convert_sdxl_clip_g_checkpoint(
        {
            prefix + "attn.in_proj_weight": in_projection,
            prefix + "attn.out_proj.weight": torch.ones(2, 2),
            prefix + "ln_1.weight": torch.ones(2),
            CLIP_G_PREFIX + "token_embedding.weight": torch.ones(4, 2),
            CLIP_G_PREFIX + "positional_embedding": torch.ones(77, 2),
            CLIP_G_PREFIX + "ln_final.weight": torch.ones(2),
            CLIP_G_PREFIX + "text_projection": torch.ones(2, 2),
        }
    )
    q, k, v = in_projection.chunk(3)
    torch.testing.assert_close(converted["text_model.encoder.layers.0.self_attn.q_proj.weight"], q)
    torch.testing.assert_close(converted["text_model.encoder.layers.0.self_attn.k_proj.weight"], k)
    torch.testing.assert_close(converted["text_model.encoder.layers.0.self_attn.v_proj.weight"], v)
    assert "text_model.encoder.layers.0.self_attn.out_proj.weight" in converted
    assert "text_model.encoder.layers.0.layer_norm1.weight" in converted
    assert "text_model.embeddings.token_embedding.weight" in converted
    assert "text_model.embeddings.position_embedding.weight" in converted
    assert "text_model.final_layer_norm.weight" in converted
    assert "text_projection.weight" in converted


def test_finalize_text_encoder_moves_nonpersistent_buffers_and_freezes_module():
    module = torch.nn.Linear(2, 2, bias=False, dtype=torch.float64)
    module.register_buffer("position_ids", torch.arange(2, dtype=torch.float64), persistent=False)
    module.train()

    returned = finalize_text_encoder(module, torch.device("cpu"), torch.float32)

    assert returned is module
    assert module.weight.dtype == torch.float32
    assert module.position_ids.dtype == torch.float32
    assert module.training is False
    assert all(not parameter.requires_grad for parameter in module.parameters())


class _FakeTokenizer:
    def __init__(self, lengths, pad_token_id):
        self.lengths = lengths
        self.pad_token_id = pad_token_id

    def __call__(
        self,
        text,
        add_special_tokens=True,
        truncation=False,
        padding=None,
        max_length=None,
        return_tensors=None,
    ):
        if isinstance(text, str):
            content = list(range(10, 10 + self.lengths[text]))
            return SimpleNamespace(input_ids=([49406] + content + [49407]) if add_special_tokens else content)
        rows = []
        for prompt in text:
            content = list(range(10, 10 + self.lengths[prompt]))
            row = [49406] + content + [49407]
            row += [self.pad_token_id] * (77 - len(row))
            rows.append(row)
        return SimpleNamespace(input_ids=torch.tensor(rows, dtype=torch.long))


class _FakeTextEncoder:
    def __init__(self, dim, target_index, hidden_count, base):
        self.dim = dim
        self.target_index = target_index
        self.hidden_count = hidden_count
        self.base = base

    def __call__(self, input_ids, output_hidden_states, return_dict):
        batch, sequence = input_ids.shape
        hidden_states = [torch.full((batch, sequence, self.dim), -999.0) for _ in range(self.hidden_count)]
        positions = torch.arange(sequence, dtype=torch.float32).view(1, sequence, 1).expand(batch, -1, self.dim)
        hidden_states[self.target_index] = positions + self.base
        return SimpleNamespace(hidden_states=hidden_states)


def test_encode_artist_batch_uses_penultimate_layers_and_union_of_content_positions():
    prompts = ["one", "two"]
    tokenizer_l = _FakeTokenizer({"one": 2, "two": 4}, pad_token_id=49407)
    tokenizer_g = _FakeTokenizer({"one": 4, "two": 1}, pad_token_id=0)
    encoder_l = _FakeTextEncoder(dim=768, target_index=11, hidden_count=13, base=100)
    encoder_g = _FakeTextEncoder(dim=1280, target_index=3, hidden_count=5, base=200)

    sequences, lengths_l, lengths_g = encode_artist_batch(
        prompts,
        tokenizer_l,
        tokenizer_g,
        encoder_l,
        encoder_g,
        torch.device("cpu"),
        torch.float16,
    )

    assert lengths_l == [2, 4]
    assert lengths_g == [4, 1]
    assert [sequence.shape for sequence in sequences] == [torch.Size([4, 2048]), torch.Size([4, 2048])]
    # BOS at position 0 is absent; positions 1..4 come from each tower unchanged.
    torch.testing.assert_close(sequences[0][:, 0], torch.tensor([101, 102, 103, 104], dtype=torch.float16))
    torch.testing.assert_close(sequences[0][:, 768], torch.tensor([201, 202, 203, 204], dtype=torch.float16))


def test_encode_artist_batch_rejects_more_than_one_clip_chunk():
    tokenizer = _FakeTokenizer({"long": 76}, pad_token_id=49407)
    encoder_l = _FakeTextEncoder(dim=768, target_index=11, hidden_count=13, base=100)
    encoder_g = _FakeTextEncoder(dim=1280, target_index=3, hidden_count=5, base=200)
    with pytest.raises(ValueError, match="at most 75"):
        encode_artist_batch(
            ["long"],
            tokenizer,
            tokenizer,
            encoder_l,
            encoder_g,
            torch.device("cpu"),
            torch.float16,
        )
