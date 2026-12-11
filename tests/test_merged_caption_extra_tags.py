from dataclasses import asdict
from types import SimpleNamespace

import pytest

from tools.preview_dataset_captions import load_caption_runtime, subset_defaults
from tests.test_merged_nlp_captions import nlp_caption
from tests.test_merged_caption_v2 import _v2, _load_merged_caption_functions


@pytest.fixture(scope="module")
def runtime():
    return load_caption_runtime()


def settings(runtime, **kwargs):
    return SimpleNamespace(**dict(subset_defaults(runtime), merged_caption_extra_tags="custom tag, extra label", **kwargs))


@pytest.mark.parametrize("mode", ["tags", "json_names", "json_names_one_field", "tags+json_names_one_field", "character_thoughts_select_n_fields", "tags_sparse+nlp_brief"])
@pytest.mark.parametrize("shuffle", [False, True])
def test_extra_tags_added_once_and_dropped_in_every_mode(runtime, mode, shuffle):
    caption = nlp_caption(("tags", "solo, indoors"), ("json_names", "background: A room."),
                          ("short", "Belle stands."), ("character_thoughts", "# Details\nBelle stands."),
                          ("quality_tags", "masterpiece"), ("date_tags", "newest"))
    subset = settings(runtime)
    for rate in (0, 1):
        rendered = runtime.render_merged_caption_text(caption, mode+"=1",
            f"default=0,extra_tags={rate}", shuffle, 0, options=runtime.get_merged_caption_options(subset))
        assert rendered.count("custom tag") == 1-rate
        assert rendered.count("extra label") == 1-rate
        assert "masterpiece" in rendered and "newest" in rendered
        assert ", ," not in rendered
        for line in rendered.splitlines(keepends=True):
            if line.endswith("\n") and line.strip():
                assert line.endswith(" \n")


def test_booru_and_comma_joining(runtime):
    subset = settings(runtime)
    for caption in (_v2(("tags", "solo")), nlp_caption(("tags", "solo"))):
        text = runtime.render_merged_caption_text(caption, "tags=1", "extra_tags=0", False, 0,
                                                 options=runtime.get_merged_caption_options(subset))
        assert set(text.split(", ")) == {"solo", "custom tag", "extra label"}
        assert "\n" not in text


def test_extra_tags_use_default_dropout_and_do_not_duplicate_source_tags(runtime):
    subset = settings(runtime)
    caption = nlp_caption(("tags", "custom tag, solo"))
    text = runtime.render_merged_caption_text(caption, "tags=1", "default=1,tags=0", False, 0,
                                             options=runtime.get_merged_caption_options(subset))
    assert text == "solo"


def test_full_caption_dropout_and_artist_extraction(runtime):
    subset = SimpleNamespace(**dict(subset_defaults(runtime), merged_caption_extra_tags="custom tag, @ Artist",
                                    enable_artist_conditioning_library=True, merged_caption_mode_weights="tags=1"))
    state = SimpleNamespace(current_epoch=1, current_step=0, max_train_steps=1000,
                            log_caption_dropout=False, log_caption_tag_dropout=False, replacements={})
    caption = nlp_caption(("tags", "solo"))
    text, names = runtime.process_caption(state, subset, caption, "1.webp", return_artist_conditioning=True)
    assert "custom tag" in text and "@ Artist" not in text and names == ["Artist"]
    subset.caption_dropout_rate = 1
    assert runtime.process_caption(state, subset, caption, "1.webp", return_artist_conditioning=True) == ("", [])


def test_length_estimation_and_cache_include_additions(runtime):
    from library.caption_length_cache import CaptionLengthCache
    subset = settings(runtime, merged_caption_mode_weights="tags=1")
    image = SimpleNamespace(caption=nlp_caption(("tags", "solo")))
    fn = _load_merged_caption_functions()["_caption_candidates_for_length_bucketing"]
    text, weight = fn(image, subset)[0]
    assert weight == 1 and set(text.split(", ")) == {"solo", "custom tag", "extra label"}
    assert CaptionLengthCache.fingerprint(image, subset) != CaptionLengthCache.fingerprint(image, SimpleNamespace())


def test_config_inheritance_and_all_subset_constructors():
    from library.config_util import BlueprintGenerator, ConfigSanitizer, DreamBoothSubsetParams, FineTuningSubsetParams, ControlNetSubsetParams
    from library.train_util import DreamBoothSubset, FineTuningSubset, ControlNetSubset
    config = {"general": {"merged_caption_extra_tags": "test tag"}, "datasets": [{"subsets": [{"image_dir": "images"}]}]}
    blueprint = BlueprintGenerator(ConfigSanitizer(True, True, True, True)).generate(config, SimpleNamespace()).dataset_group
    assert blueprint.datasets[0].subsets[0].params.merged_caption_extra_tags == "test tag"
    for params, cls, extra in ((DreamBoothSubsetParams, DreamBoothSubset, {}),
                              (FineTuningSubsetParams, FineTuningSubset, {"metadata_file": "data.json"}),
                              (ControlNetSubsetParams, ControlNetSubset, {"conditioning_data_dir": "conditions"})):
        item = cls(**asdict(params(image_dir="images", merged_caption_extra_tags="test tag", **extra)))
        assert item.merged_caption_extra_tags == "test tag"
