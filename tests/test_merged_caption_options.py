import json
import random
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from library import merged_caption_options as policy
from tests.test_merged_nlp_captions import nlp_caption
from tests.test_merged_caption_v2 import _load_merged_caption_functions
from tools.preview_dataset_captions import load_caption_runtime, subset_defaults, build_parser, export_previews


@pytest.fixture(scope="module")
def runtime():
    return load_caption_runtime()


def subset(runtime, **overrides):
    return SimpleNamespace(**dict(subset_defaults(runtime), **overrides))


def render(runtime, caption, modes, **kwargs):
    settings = subset(runtime, merged_caption_mode_weights=modes, **kwargs)
    return runtime.render_merged_caption_text(caption, modes, settings.merged_caption_section_dropout,
                                              settings.shuffle_caption, 0,
                                              runtime.get_nlp_caption_filter_pattern(settings),
                                              options=runtime.get_merged_caption_options(settings))


def test_defaults_and_diagnostics_do_not_change_legacy_output_or_rng(runtime):
    settings = subset(runtime)
    assert runtime.get_merged_caption_options(settings) is None
    caption = nlp_caption(("tags", "solo, blue eyes"), ("short", "Belle stands. She smiles."),
                          ("trigger", "@ Artist"), ("quality_tags", "masterpiece"))
    random.seed(117)
    first = runtime.render_merged_caption_text(caption, "tags+short=1", "default=0.1", True, 0)
    after = random.getstate()
    random.seed(117)
    diagnostics = {}
    second = runtime.render_merged_caption_text(caption, "tags+short=1", "default=0.1", True, 0, diagnostics=diagnostics)
    assert first == second
    assert random.getstate() == after


def test_visual_cleanup_nested_json_and_markdown(runtime):
    options = policy.options_for(SimpleNamespace(merged_caption_field_preset="visual"))
    json_text = "character_1:\n  name: Belle\n  bounding_box: 1, 2, 3, 4\ntexts: None. There is no text.\nbackground: Room.\nWatermark: Present."
    text = policy.clean(json_text, "json_names", options)
    assert "name: Belle" in text and "background: Room." in text
    assert "character_1:\n  name: Belle" in text
    assert "bounding_box" not in text and "texts:" not in text and "Watermark:" not in text
    md = "# Character\nBelle stands.\n## Face bounding box\n1,2,3,4\n# Watermark\nSignature."
    text = policy.clean(md, "min_individual_md", options)
    assert text == "# Character\nBelle stands."
    assert policy.clean("texts: None of the writing is legible.", "json_names", options).startswith("texts:")
    assert policy.clean("watermark: yes", "scene_json", options) == "watermark: yes"


def test_clean_empty_modes_and_field_weights(runtime):
    caption = nlp_caption(("json_names", "Watermark: Present."), ("tags", "solo"))
    assert render(runtime, caption, "tags+json_names_one_field=1,tags=0.1", merged_caption_field_preset="visual") == "solo"
    options = policy.options_for(SimpleNamespace(merged_caption_field_weights="background=0,character_*=9"))
    sections = {"json_names": "background: Room.\ncharacter_1: Belle."}
    assert runtime.merged_caption_mode_text_options(sections, "json_names_one_field", options) == ["character_1: Belle."]
    assert "background:" in runtime.merged_caption_mode_text_options(sections, "json_names", options)[0]
    caption = nlp_caption(("json_names", "background: Room.\ncharacter_1: Belle."))
    random.seed(177)
    counts = Counter(render(runtime, caption, "json_names_one_field=1", merged_caption_field_weights="background=1,character_*=9") for _ in range(1000))
    assert 820 < counts["character_1: Belle."] < 970


def test_sparse_protects_names_counts_and_explicit_tags(runtime):
    caption = nlp_caption(("tags", "1girl, solo, hatsune_miku, sitting, blue eyes, hat"),
                          ("chars", "Hatsune Miku"), ("trigger", "@ Artist"), ("quality_tags", "masterpiece"))
    result = render(runtime, caption, "tags_sparse=1", merged_caption_sparse_tag_min=1,
                    merged_caption_sparse_tag_max=1, merged_caption_sparse_protected_tags="sitting",
                    merged_caption_section_dropout="tags_sparse=1,trigger=0,quality_tags=0")
    assert all(tag in result for tag in ("1girl", "solo", "hatsune_miku", "sitting", "@ Artist", "masterpiece"))
    assert "blue eyes" not in result and "hat," not in result


def test_brief_precedence_limits_filter_and_abbreviations(runtime):
    caption = nlp_caption(("few_words", "Belle reading."), ("short", "Monkey D. Luffy stands. He smiles."))
    assert render(runtime, caption, "nlp_brief=1") == "Belle reading."
    assert runtime.render_merged_caption_text(caption, "nlp_brief=1", "", False, 0) == "Belle reading."
    assert render(runtime, caption, "nlp_brief=1", enable_nlp_caption_filter=True,
                  nlp_caption_filter_terms="reading") == "Monkey D. Luffy stands. He smiles."
    options = policy.options_for(SimpleNamespace(merged_caption_brief_max_words=1))
    prepared = policy.prepare(runtime.parse_merged_caption_sections(caption), options, vars(runtime))
    assert not runtime.merged_caption_mode_is_available(prepared, "nlp_brief", options)
    long_opening = nlp_caption(("short", "An extremely long opening sentence here. Brief later."), ("tags", "solo"))
    assert render(runtime, long_opening, "nlp_brief=1,tags=0.01", merged_caption_brief_max_words=2) == "solo"


def test_blocks_preserve_sentences_and_nested_content(runtime):
    options = policy.options_for(SimpleNamespace(merged_caption_nlp_shuffle="blocks", merged_caption_nlp_dropout_unit="block"))
    text = "character_1: Belle stands. She holds a book.\nbackground: A room. It is dark."
    for _ in range(20):
        result = policy.render_body(text, "json_names", True, 0, options, vars(runtime))
        assert "Belle stands. She holds a book." in result
        assert "A room. It is dark." in result
    assert policy.render_body(text, "json_names", True, 1, options, vars(runtime)) == ""


@pytest.mark.parametrize("minimum,maximum", [(1, 5), (1, 160), (20, 25)])
def test_sparse_candidates_preparation_preserves_all_texts_probabilities_and_rng(runtime, monkeypatch, minimum, maximum):
    sections = {
        "tags": "1girl, solo, hatsune_miku, sitting, blue eyes, hat, masterpiece, @ Artist",
        "chars": "Hatsune Miku", "quality_tags": "masterpiece", "trigger": "@ Artist",
    }
    options = policy.options_for(SimpleNamespace(
        merged_caption_sparse_tag_min=minimum, merged_caption_sparse_tag_max=maximum,
        merged_caption_sparse_protected_tags="sitting",
    ))
    state = random.getstate()
    actual = policy.sparse_candidates(sections, options, runtime.__dict__)
    original = policy.sparse

    def without_preparation(*args, **kwargs):
        kwargs.pop("_prepared", None)
        return original(*args, **kwargs)

    monkeypatch.setattr(policy, "sparse", without_preparation)
    expected = policy.sparse_candidates(sections, options, runtime.__dict__)
    assert actual == expected
    assert random.getstate() == state


def test_length_estimates_are_weighted_bounded_and_do_not_consume_rng(runtime):
    functions = _load_merged_caption_functions()
    caption = nlp_caption(("tags", "1girl, solo, blue eyes, hat, skirt, standing"),
                          ("json_names", "background: Room.\ncharacter_1: Belle."), ("short", "Belle stands."))
    settings = subset(runtime, merged_caption_mode_weights="tags_sparse=0.3,json_names_one_field=0.4,nlp_brief=0.3",
                      merged_caption_field_weights="background=1,character_1=3", merged_caption_sparse_tag_min=2,
                      merged_caption_sparse_tag_max=4)
    state = random.getstate()
    candidates = functions["_caption_candidates_for_length_bucketing"](SimpleNamespace(caption=caption), settings)
    assert random.getstate() == state
    assert sum(w for _, w in candidates) == pytest.approx(1)
    assert dict(candidates)["character_1: Belle."] == pytest.approx(.3)
    assert len(candidates) <= 131


@pytest.mark.parametrize("kwargs", [dict(merged_caption_field_preset="bad"), dict(merged_caption_sparse_tag_min=25),
    dict(merged_caption_brief_max_words=0), dict(merged_caption_field_weights="background=nan"),
    dict(merged_caption_field_weights="background=-1"), dict(merged_caption_mode_weights="tags+tags_sparse=1")])
def test_invalid_options_fail(kwargs):
    with pytest.raises(ValueError):
        policy.options_for(SimpleNamespace(**kwargs))


def test_subset_constructors_and_schema_inherit_options():
    from library.config_util import (DreamBoothSubsetParams, FineTuningSubsetParams, ControlNetSubsetParams,
                                     BlueprintGenerator, ConfigSanitizer)
    from library.train_util import DreamBoothSubset, FineTuningSubset, ControlNetSubset
    for params, cls, extra in ((DreamBoothSubsetParams, DreamBoothSubset, {}),
                              (FineTuningSubsetParams, FineTuningSubset, {"metadata_file": "data.json"}),
                              (ControlNetSubsetParams, ControlNetSubset, {"conditioning_data_dir": "conditions"})):
        item = cls(**asdict(params(image_dir="images", merged_caption_field_preset="visual",
                                  merged_caption_nlp_shuffle="blocks", **extra)))
        assert item._merged_caption_options["merged_caption_field_preset"] == "visual"
    config = {"general": {"merged_caption_field_preset": "visual"}, "datasets": [{"subsets": [{"image_dir": "images"}]}]}
    blueprint = BlueprintGenerator(ConfigSanitizer(True, True, True, True)).generate(config, SimpleNamespace()).dataset_group
    assert blueprint.datasets[0].subsets[0].params.merged_caption_field_preset == "visual"


def test_preview_analysis_is_observational_and_honors_artist_library(tmp_path):
    image = tmp_path / "1.webp"
    image.write_bytes(b"not decoded")
    (tmp_path / "1_merged_captions.txt").write_text(nlp_caption(("tags", "solo, hat"), ("short", "Belle stands."),
        ("json_names", "watermark: None\nbackground: Room."), ("trigger", "@ Artist")), encoding="utf-8")
    config = tmp_path / "dataset.toml"
    config.write_text('[[datasets]]\n[[datasets.subsets]]\nimage_dir="."\nuse_merged_captions=true\nenable_artist_conditioning_library=true\nmerged_caption_field_preset="visual"\nmerged_caption_mode_weights="tags_sparse+nlp_brief=1"\n', encoding="utf-8")
    results = []
    for analyze in (False, True):
        args = build_parser().parse_args(["--dataset-config", str(config), "--output-dir", str(tmp_path / str(analyze)),
                                          "--honor-artist-library", "--samples-per-image", "2"] + (["--analyze"] if analyze else []))
        report = export_previews(args)
        records = [json.loads(line) for line in (args.output_dir / "manifest.jsonl").read_text().splitlines()]
        results.append([(row["caption"], row["artist_conditioning_names"]) for row in records])
    assert results[0] == results[1]
    assert results[0][0][1] == ["Artist"]
    assert report["subsets"][0]["analysis"]["removed_fields"] == {"watermark": 2}


def test_opt_in_policies_round_trip_through_real_latent_tar_batch(tmp_path):
    from library.config_util import DreamBoothSubsetParams
    from library.train_util import DreamBoothDataset, DreamBoothSubset
    from tests.test_downloaded_latent_tar_dataset import FakeTokenizer, write_latent_tar_pair
    caption = nlp_caption(("tags", "1girl, Belle, hat, standing"), ("chars", "Belle"),
                          ("json_names", "Watermark: None\ncharacter_1: Belle stands. She smiles."),
                          ("short", "Belle stands. She smiles."), ("trigger", "@ Artist"))
    tar_path, _ = write_latent_tar_pair(tmp_path, "policy", "one.npz", 1.0, caption=caption)
    item = DreamBoothSubset(**asdict(DreamBoothSubsetParams(
        image_dir=str(tar_path), use_merged_captions=True,
        merged_caption_mode_weights="tags_sparse+json_names_one_field+nlp_brief=1",
        merged_caption_field_preset="visual", merged_caption_nlp_shuffle="blocks",
        merged_caption_nlp_dropout_unit="block", enable_artist_conditioning_library=True,
        merged_caption_sparse_tag_min=2, merged_caption_sparse_tag_max=2,
    )))
    dataset = DreamBoothDataset(subsets=[item], batch_size=1, tokenizer=FakeTokenizer(),
                               max_token_length=None, resolution=(64, 64), network_multiplier=1,
                               enable_bucket=False, min_bucket_reso=64, max_bucket_reso=64,
                               bucket_reso_steps=32, bucket_no_upscale=False, prior_loss_weight=1,
                               debug_dataset=False)
    dataset.make_buckets()
    dataset.set_current_epoch(1)
    dataset.set_current_step(0)
    batch = dataset[0]
    text = batch["captions"][0]
    assert "Watermark" not in text and "@ Artist" not in text
    assert "Belle stands. She smiles." in text and "1girl" in text
    assert batch["artist_conditioning_names"] == [["Artist"]]


def test_new_settings_change_cache_fingerprint(runtime):
    from library.caption_length_cache import CaptionLengthCache
    image = SimpleNamespace(caption="caption")
    first = CaptionLengthCache.fingerprint(image, subset(runtime))
    for key, value in dict(merged_caption_field_preset="visual", merged_caption_field_weights="texts=0",
                           merged_caption_sparse_tag_max=12, merged_caption_brief_max_words=20).items():
        assert CaptionLengthCache.fingerprint(image, subset(runtime, **{key: value})) != first


def test_booru_raw_scene_is_opaque_with_opt_in_policies(runtime):
    from tests.test_merged_caption_v2 import _v2
    raw = '{"characters": [{"name": "Belle"}], "watermark": "None"}'
    caption = _v2(("scene_json", raw), ("tags", "1girl, hat"))
    assert render(runtime, caption, "scene_json=1", merged_caption_field_preset="visual") == raw
    settings = subset(runtime, merged_caption_mode_weights="tags_sparse=0.5,scene_json=0.5",
                      merged_caption_field_preset="visual")
    functions = _load_merged_caption_functions()
    candidates = functions["_caption_candidates_for_length_bucketing"](SimpleNamespace(caption=caption), settings)
    assert dict(candidates) == {"1girl, hat": pytest.approx(.5), raw: pytest.approx(.5)}
