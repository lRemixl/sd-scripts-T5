from dataclasses import asdict
import random
from types import SimpleNamespace

import pytest

from library import merged_caption_options as policy
from tests.test_merged_nlp_captions import nlp_caption
from tools.preview_dataset_captions import load_caption_runtime, subset_defaults


@pytest.fixture(scope="module")
def runtime():
    return load_caption_runtime()


def settings(runtime, **overrides):
    values = dict(subset_defaults(runtime), use_merged_captions=True)
    values.update(overrides)
    return SimpleNamespace(**values)


def render(runtime, caption, item, diagnostics=None):
    return runtime.render_merged_caption_text(caption, item.merged_caption_mode_weights,
        item.merged_caption_section_dropout, item.shuffle_caption, 0,
        options=runtime.get_merged_caption_options(item), diagnostics=diagnostics)


@pytest.mark.parametrize("mode,value,body", [
    ("json_names", "background: A quiet room.", "A quiet room."),
    ("json_no_names_one_field", "background: A quiet room.", "A quiet room."),
    ("min_individual_json_one_field", "character_1:\n  name: Belle\n  pose: She is kneeling.",
     "name: Belle \n  pose: She is kneeling."),
    ("min_individual_md", "# 4. Individual Parts\n## Clothing\n1. A coat.\n2. A hat.",
     "## Clothing \n1. A coat. \n2. A hat."),
    ("character_thoughts_one_field", "# 1. Key details\nThe girl is kneeling.", "The girl is kneeling."),
    ("long_thoughts_select_n_fields", "# 4. Individual Parts\n1. A coat.\n2. A hat.", "1. A coat. \n2. A hat."),
])
@pytest.mark.parametrize("shuffle", [False, True])
def test_header_dropout_keeps_content_nested_labels_lists_and_metadata(runtime, mode, value, body, shuffle):
    source_mode = runtime.NLP_MERGED_CAPTION_ONE_FIELD_MODES.get(mode,
        runtime.NLP_MERGED_CAPTION_SELECT_N_FIELDS_MODES.get(mode, mode))
    caption = nlp_caption(("tags", "solo, hat"), (source_mode, value),
                          ("quality_tags", "masterpiece"), ("trigger", "@ Artist"), ("date_tags", "newest"))
    item = settings(runtime, merged_caption_mode_weights="tags+"+mode+"=1", shuffle_caption=shuffle,
                    merged_caption_nlp_shuffle="blocks", merged_caption_nlp_header_dropout=1.0)
    text = render(runtime, caption, item)
    assert body in text
    header = value.splitlines()[0].split(":", 1)[0]
    assert header not in text
    assert all(text.count(token) == 1 for token in ("solo", "masterpiece", "@ Artist", "newest"))
    assert all(not line or line.endswith(" ") for line in text.splitlines()[:-1])


def test_dropout_is_after_shuffle_and_preserves_global_rng(runtime, monkeypatch):
    caption = nlp_caption(("tags", "solo, blue eyes"),
        ("json_names", "background: A room.\natmosphere: Calm."))
    base = settings(runtime, merged_caption_mode_weights="tags+json_names=1", shuffle_caption=True)
    treatment = settings(runtime, **dict(vars(base), merged_caption_nlp_header_dropout=1.0))
    random.seed(45)
    before = render(runtime, caption, base)
    continuation = random.getstate()
    observed = []
    original = policy.drop_nlp_headers

    def inspect(text, *args, **kwargs):
        observed.append(text)
        return original(text, *args, **kwargs)

    monkeypatch.setattr(policy, "drop_nlp_headers", inspect)
    random.seed(45)
    after = render(runtime, caption, treatment)
    assert observed == [before]
    assert random.getstate() == continuation
    assert after == before.replace("background: ", "").replace("atmosphere: ", "")


def test_each_block_has_its_own_reproducible_probability(runtime):
    caption = nlp_caption(("tags", "solo"), ("json_names", "background: A room.\natmosphere: Calm."))
    item = settings(runtime, merged_caption_mode_weights="tags+json_names=1", shuffle_caption=True,
                    merged_caption_nlp_header_dropout=.5)
    outcomes = set()
    dropped = 0
    for seed in range(200):
        random.seed(seed)
        diagnostics = {}
        text = render(runtime, caption, item, diagnostics)
        outcomes.add(("background:" in text, "atmosphere:" in text))
        dropped += len(diagnostics["nlp_headers_dropped"])
        random.seed(seed)
        assert render(runtime, caption, item) == text
    assert outcomes == {(False, False), (True, True), (True, False), (False, True)}
    assert 160 < dropped < 240


def test_standalone_base_nlp_and_prose_colons_are_unchanged(runtime):
    caption = nlp_caption(("json_names", "background: A room."))
    item = settings(runtime, merged_caption_mode_weights="json_names=1", merged_caption_nlp_header_dropout=1.)
    assert render(runtime, caption, item) == "background: A room."
    caption = nlp_caption(("tags", "solo"), ("short", "The sign reads: OPEN."))
    item.merged_caption_mode_weights = "tags+short=1"
    assert "The sign reads: OPEN." in render(runtime, caption, item)


def test_header_looking_tags_are_preserved_on_ambiguous_text_matches(runtime):
    caption = nlp_caption(("tags", "background: A room."), ("json_names", "background: A room."))
    item = settings(runtime, merged_caption_mode_weights="tags+json_names=1", shuffle_caption=True,
                    merged_caption_nlp_header_dropout=1.)
    assert render(runtime, caption, item).count("background: A room.") == 2




def test_header_dropout_updates_length_candidates_without_consuming_rng(runtime):
    from tests.test_merged_caption_v2 import _load_merged_caption_functions
    functions = _load_merged_caption_functions()
    caption = nlp_caption(("tags", "solo"), ("json_names", "background: A room."))
    item = settings(runtime, merged_caption_mode_weights="tags+json_names=1", merged_caption_nlp_header_dropout=1.)
    rng = random.getstate()
    candidates = functions["_caption_candidates_for_length_bucketing"](SimpleNamespace(caption=caption), item)
    assert candidates == [("solo \nA room.", 1.)]
    assert random.getstate() == rng


@pytest.mark.parametrize("value", [-1, 1.1, True, "0.5", float("nan"), float("inf")])
def test_invalid_rates(value):
    with pytest.raises(ValueError, match="nlp_header_dropout"):
        policy.options_for(SimpleNamespace(merged_caption_nlp_header_dropout=value))


def test_setting_inherits_and_forwards_all_subset_types():
    from library.config_util import BlueprintGenerator, ConfigSanitizer, DreamBoothSubsetParams, FineTuningSubsetParams, ControlNetSubsetParams
    from library.train_util import DreamBoothSubset, FineTuningSubset, ControlNetSubset
    plan = BlueprintGenerator(ConfigSanitizer(True, True, True, True)).generate(dict(
        general=dict(merged_caption_nlp_header_dropout=.5), datasets=[dict(subsets=[dict(image_dir="a"),
            dict(image_dir="b", merged_caption_nlp_header_dropout=0)])]), SimpleNamespace()).dataset_group
    assert [entry.params.merged_caption_nlp_header_dropout for entry in plan.datasets[0].subsets] == [.5, 0]
    for params, cls, extra in ((DreamBoothSubsetParams, DreamBoothSubset, {}),
        (FineTuningSubsetParams, FineTuningSubset, dict(metadata_file="captions.json")),
        (ControlNetSubsetParams, ControlNetSubset, dict(conditioning_data_dir="conditions"))):
        item = cls(**asdict(params(image_dir="images", merged_caption_nlp_header_dropout=.3, **extra)))
        assert item.merged_caption_nlp_header_dropout == .3
