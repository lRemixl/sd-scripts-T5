import ast
import math
import random
import re
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, NamedTuple, Sequence, Tuple

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _load_bucketing_functions():
    path = ROOT / "library" / "train_util.py"
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    function_names = {
        "_caption_candidates_for_length_bucketing",
        "get_merged_caption_options",
        "_representative_caption_for_length_bucketing",
        "is_aux_unit",
        "join_units_with_aux_groups",
        "caption_with_newline_spaces",
        "sortish_caption_length_order",
        "configure_caption_length_bucketing",
    }
    functions = [
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in function_names
    ]
    source_class = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "BaseDataset"
    )
    shuffle_method = next(
        node for node in source_class.body if isinstance(node, ast.FunctionDef) and node.name == "shuffle_buckets"
    )
    test_class = ast.ClassDef(
        name="BaseDatasetUnderTest",
        bases=[],
        keywords=[],
        body=[shuffle_method],
        decorator_list=[],
    )
    module = ast.Module(body=[*functions, test_class], type_ignores=[])
    ast.fix_missing_locations(module)
    logger = SimpleNamespace(info=lambda *args, **kwargs: None)
    namespace = {
        "Dict": Dict,
        "List": List,
        "Sequence": Sequence,
        "Tuple": Tuple,
        "math": math,
        "random": random,
        "re": re,
        "time": time,
        "logger": logger,
        "is_merged_caption_text": lambda caption: str(caption).startswith("MERGED\n"),
        "parse_merged_caption_sections": lambda caption: {
            line.split("::", 1)[0]: line.split("::", 1)[1]
            for line in str(caption).splitlines()[1:]
            if "::" in line
        },
        "parse_merged_caption_mode_weights": lambda weights: [
            (item.rsplit("=", 1)[0].strip(), float(item.rsplit("=", 1)[1]))
            for item in str(weights or "tags=1").split(",")
            if item.strip()
        ],
        "merged_aux_units": lambda sections: [
            sections[name] for name in ("trigger", "quality_tags", "date_tags") if sections.get(name)
        ],
        "MERGED_CAPTION_SCENE_JSON_ONE_FIELD_MODE": "scene_json_one_field",
        "NLP_MERGED_CAPTION_BEGIN": "<<<ANIME_MULTI_CAPTIONS_V5>>>",
        "NLP_MERGED_CAPTION_MODES": ("short", "json_names", "min_individual_md", "few_words", "vibes", "chars"),
        "NLP_MERGED_CAPTION_ONE_FIELD_MODES": {"json_names_one_field": "json_names"},
        "NLP_MERGED_CAPTION_SELECT_N_FIELDS_MODES": {},
        "merged_caption_mode_text_options": lambda sections, mode, options=None: (
            ["perspective: low view", "objects: window, chair"]
            if mode == "scene_json_one_field" and sections.get("scene_json")
            else ([sections[mode]] if sections.get(mode) else [])
        ),
        "remove_merged_aux_from_text": lambda text, units: text,
        "get_nlp_caption_filter_pattern": lambda subset: None,
        "filter_merged_caption_mode_options": lambda sections, mode, options, pattern, is_nlp: options,
    }
    from library import caption_processing
    namespace = {**vars(caption_processing), **namespace}
    exec(compile(module, str(path), "exec"), namespace)
    return (
        namespace["BaseDatasetUnderTest"],
        namespace["_caption_candidates_for_length_bucketing"],
        namespace["configure_caption_length_bucketing"],
        namespace["sortish_caption_length_order"],
    )


(
    BaseDataset,
    caption_candidates_for_length_bucketing,
    configure_caption_length_bucketing,
    sortish_caption_length_order,
) = _load_bucketing_functions()


class BucketBatchIndex(NamedTuple):
    bucket_index: int
    bucket_batch_size: int
    batch_index: int


class FakeTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(
        self,
        texts,
        *,
        add_special_tokens,
        padding,
        truncation,
        max_length,
    ):
        self.calls.append((tuple(texts), add_special_tokens, padding, truncation, max_length))
        rows = []
        for text in texts:
            length = len(str(text).split()) + (2 if add_special_tokens else 0)
            rows.append(list(range(min(length, max_length))))
        return {"input_ids": rows}


class FakeBucketManager:
    def __init__(self, buckets):
        self.buckets = [list(bucket) for bucket in buckets]

    def shuffle(self):
        for bucket in self.buckets:
            random.shuffle(bucket)


class FakeDataset:
    shuffle_buckets = BaseDataset.shuffle_buckets

    def __init__(self):
        captions = {
            "short_a": "one",
            "short_b": "two words",
            "medium_a": " ".join(["word"] * 90),
            "medium_b": " ".join(["word"] * 100),
            "long_a": " ".join(["word"] * 180),
            "long_b": " ".join(["word"] * 200),
        }
        self.image_data = {
            key: SimpleNamespace(caption=caption) for key, caption in captions.items()
        }
        subset = SimpleNamespace(
            caption_prefix=None,
            caption_suffix=None,
            merged_caption_mode_weights=None,
        )
        self.image_to_subset = {key: subset for key in captions}
        # Repeat short_a and keep a second resolution bucket to prove neither
        # repeats nor resolution membership are changed.
        self.bucket_manager = FakeBucketManager(
            [["short_a", "medium_a", "long_a", "short_a"], ["short_b", "medium_b", "long_b"]]
        )
        self.batch_size = 2
        self.buckets_indices = [
            BucketBatchIndex(0, 2, 0),
            BucketBatchIndex(0, 2, 1),
            BucketBatchIndex(1, 2, 0),
            BucketBatchIndex(1, 2, 1),
        ]
        self.seed = 123
        self.current_epoch = 0
        self.caption_length_bucketing_enabled = False
        self.caption_length_bucket_window_batches = 8
        self.caption_length_chunks_by_key = {}


def _args(**overrides):
    values = {
        "enable_caption_length_bucketing": True,
        "caption_length_bucket_window_batches": 2,
        "use_llm_as_text_encoder": True,
        "adapter_jina": True,
        "jina_adapter_cross_attn_mask": True,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def _merged_caption(**sections):
    return "MERGED\n" + "\n".join(f"{name}::{text}" for name, text in sections.items())


def _fast_scan_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    backend = Tokenizer(models.WordLevel({"<unk>": 0, "word": 1}, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")


def test_parallel_scan_matches_serial_reference_weights_buckets_and_rng(monkeypatch):
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    tokenizer = _fast_scan_tokenizer()

    class ReferenceTokenizer:
        # Exercise the original HF call path instead of the lengths-only backend.
        def __call__(self, *args, **kwargs):
            return tokenizer(*args, **kwargs)

    def dataset():
        result = FakeDataset()
        subset = SimpleNamespace(
            caption_prefix="prefix", caption_suffix="suffix",
            merged_caption_mode_weights="tags=0.70,tags+brief_summary=0.25,long_caption=0.05",
        )
        result.image_data = {
            str(i): SimpleNamespace(caption=_merged_caption(
                tags=" ".join(["word"] * (i + 1)),
                brief_summary=" ".join(["word"] * (i + 50)),
                long_caption=" ".join(["word"] * (i + 200)),
            )) for i in range(65)
        }
        result.image_to_subset = {key: subset for key in result.image_data}
        result.bucket_manager = FakeBucketManager([list(result.image_data)])
        return result

    baseline, parallel = dataset(), dataset()
    rng = random.getstate()
    before = configure_caption_length_bucketing(_args(), baseline, ReferenceTokenizer(), 1024)[0]
    baseline_rng = random.getstate()
    random.setstate(rng)
    after = configure_caption_length_bucketing(
        _args(caption_length_scan_workers=4, caption_length_scan_batch_size=7), parallel, tokenizer, 1024,
    )[0]
    assert parallel.caption_length_chunks_by_key == baseline.caption_length_chunks_by_key
    assert parallel.bucket_manager.buckets == baseline.bucket_manager.buckets
    for key in ("format_candidates_tokenized", "estimated_padded_tokens", "chunk_distribution"):
        assert after[key] == before[key]
    assert random.getstate() == baseline_rng


def test_scan_worker_and_batch_settings_reuse_existing_cache(tmp_path, monkeypatch):
    from library.caption_length_scan import CaptionLengthTokenizerPool

    args = _args(caption_length_cache_dir=str(tmp_path), caption_length_scan_workers=1)
    baseline = FakeDataset()
    configure_caption_length_bucketing(args, baseline, _fast_scan_tokenizer(), 1024)

    def no_work(*args):
        raise AssertionError("A warm-cache scan must not submit tokenizer work")

    monkeypatch.setattr(CaptionLengthTokenizerPool, "submit", no_work)
    args.caption_length_scan_workers = 4
    args.caption_length_scan_batch_size = 3
    cached = FakeDataset()
    stats = configure_caption_length_bucketing(args, cached, _fast_scan_tokenizer(), 1024)[0]
    assert stats["caption_length_cache_hits"] == len(cached.image_data)
    assert stats["format_candidates_tokenized_this_run"] == 0
    assert cached.caption_length_chunks_by_key == baseline.caption_length_chunks_by_key


def test_parallel_failure_only_caches_samples_with_collected_complete_results(tmp_path, monkeypatch):
    from library.caption_length_scan import CaptionLengthTokenizerPool

    dataset = FakeDataset()
    subset = next(iter(dataset.image_to_subset.values()))
    dataset.image_data = {
        str(i): SimpleNamespace(caption="fail" if i == 3 else "sample " + str(i)) for i in range(20)
    }
    dataset.image_to_subset = {key: subset for key in dataset.image_data}
    dataset.bucket_manager = FakeBucketManager([list(dataset.image_data)])
    args = _args(caption_length_cache_dir=str(tmp_path), caption_length_scan_workers=4,
                 caption_length_scan_batch_size=2)
    original = CaptionLengthTokenizerPool._encode

    def encode(self, texts):
        if "fail" in texts:
            raise RuntimeError("tokenizer failed")
        return original(self, texts)

    with monkeypatch.context() as context:
        context.setattr(CaptionLengthTokenizerPool, "_encode", encode)
        with pytest.raises(RuntimeError, match="tokenizer failed"):
            configure_caption_length_bucketing(args, dataset, _fast_scan_tokenizer(), 1024)
    stats = configure_caption_length_bucketing(args, dataset, _fast_scan_tokenizer(), 1024)[0]
    assert stats["caption_length_cache_hits"] == 2
    assert stats["format_candidates_tokenized_this_run"] == 18


def test_parallel_cold_scan_deduplicates_in_flight_caption_fingerprints(tmp_path):
    dataset = FakeDataset()
    subset = next(iter(dataset.image_to_subset.values()))
    dataset.image_data = {str(i): SimpleNamespace(caption="word " * 180) for i in range(1000)}
    dataset.image_to_subset = {key: subset for key in dataset.image_data}
    dataset.bucket_manager = FakeBucketManager([list(dataset.image_data)])
    stats = configure_caption_length_bucketing(
        _args(caption_length_cache_dir=str(tmp_path), caption_length_scan_workers=4),
        dataset, _fast_scan_tokenizer(), 1024,
    )[0]
    assert stats["caption_length_cache_hits"] == 999
    assert stats["format_candidates_tokenized_this_run"] == 1
    assert stats["format_candidates_tokenized"] == 1000
    assert set(dataset.caption_length_chunks_by_key.values()) == {3}


def test_sortish_order_is_local_stable_and_lossless():
    keys = ["b", "a", "d", "c", "f", "e"]
    chunks = {"a": 1, "b": 2, "c": 1, "d": 3, "e": 1, "f": 2}

    result = sortish_caption_length_order(keys, chunks, batch_size=2, window_batches=2)

    assert result == ["a", "c", "b", "d", "e", "f"]
    assert Counter(result) == Counter(keys)


def test_configuration_preserves_resolution_membership_repeats_and_epoch_length():
    dataset = FakeDataset()
    group = SimpleNamespace(datasets=[dataset])
    tokenizer = FakeTokenizer()
    original_buckets = [Counter(bucket) for bucket in dataset.bucket_manager.buckets]
    original_indices = Counter(dataset.buckets_indices)

    stats = configure_caption_length_bucketing(_args(), group, tokenizer, max_length=1024)

    assert dataset.caption_length_bucketing_enabled is True
    assert dataset.caption_length_bucket_window_batches == 2
    assert [Counter(bucket) for bucket in dataset.bucket_manager.buckets] == original_buckets
    assert Counter(dataset.buckets_indices) == original_indices
    assert stats[0]["samples_with_repeats"] == 7
    assert sum(stats[0]["chunk_distribution"].values()) == 7
    assert stats[0]["estimated_padded_tokens"] <= stats[0]["baseline_estimated_padded_tokens"]
    assert tokenizer.calls[0][1:] == (True, False, True, 1024)
    for bucket in dataset.bucket_manager.buckets:
        for start in range(0, len(bucket), dataset.batch_size * 2):
            window = bucket[start : start + dataset.batch_size * 2]
            chunk_order = [dataset.caption_length_chunks_by_key[key] for key in window]
            assert chunk_order == sorted(chunk_order)


def test_merged_candidates_follow_normalized_weights_and_keep_composites_together():
    image_info = SimpleNamespace(
        caption=_merged_caption(
            tags="tag one tag two",
            brief_summary="A concise prose summary",
            trigger="artist trigger",
        )
    )
    subset = SimpleNamespace(
        caption_prefix="prefix",
        caption_suffix="suffix",
        merged_caption_mode_weights=(
            "tags=0.70,brief_summary=0.20,tags+brief_summary=0.05,missing=0.05"
        ),
    )

    candidates = caption_candidates_for_length_bucketing(image_info, subset)

    # The unavailable mode is filtered before probabilities are normalized,
    # matching random.choices in choose_merged_caption_modes.
    assert [weight for _, weight in candidates] == pytest.approx([0.70 / 0.95, 0.20 / 0.95, 0.05 / 0.95])
    composite_text = candidates[2][0].replace(" \n", "\n")
    assert "tag one tag two\nA concise prose summary" in composite_text
    assert composite_text.count("artist trigger") == 1
    assert composite_text.startswith("prefix ")
    assert composite_text.endswith(" suffix")


def test_probability_weighted_chunk_estimate_includes_rare_composite_mode():
    tags = " ".join(["tag"] * 70)  # 72 tokens with fake BOS/EOS -> one chunk
    summary = " ".join(["word"] * 90)
    caption = _merged_caption(tags=tags, brief_summary=summary)
    dataset = FakeDataset()
    dataset.image_data = {"merged": SimpleNamespace(caption=caption)}
    dataset.image_to_subset = {
        "merged": SimpleNamespace(
            caption_prefix=None,
            caption_suffix=None,
            merged_caption_mode_weights="tags=0.95,tags+brief_summary=0.05",
        )
    }
    dataset.bucket_manager = FakeBucketManager([["merged"]])
    dataset.batch_size = 1
    dataset.buckets_indices = [BucketBatchIndex(0, 1, 0)]
    tokenizer = FakeTokenizer()

    stats = configure_caption_length_bucketing(
        _args(), SimpleNamespace(datasets=[dataset]), tokenizer, max_length=1024
    )

    # E[chunks] = 0.95*1 + 0.05*3 = 1.10, conservatively rounded to 2.
    assert dataset.caption_length_chunks_by_key["merged"] == 2
    assert stats[0]["multi_format_samples"] == 1
    assert stats[0]["format_candidates_tokenized"] == 2
    tokenized_texts = [text for call in tokenizer.calls for text in call[0]]
    assert len(tokenized_texts) == 2
    assert any("tag \nword" in text for text in tokenized_texts)


def test_scene_json_one_field_expands_length_candidates_without_changing_mode_weight():
    image_info = SimpleNamespace(
        caption=_merged_caption(
            tags="1girl indoors",
            scene_json="structured source",
            trigger="artist trigger",
        )
    )
    subset = SimpleNamespace(
        caption_prefix=None,
        caption_suffix=None,
        merged_caption_mode_weights="tags=0.90,tags+scene_json_one_field=0.10",
    )

    candidates = caption_candidates_for_length_bucketing(image_info, subset)

    assert [weight for _, weight in candidates] == pytest.approx([0.90, 0.05, 0.05])
    composite_texts = [text for text, _ in candidates[1:]]
    assert any("perspective: low view" in text for text in composite_texts)
    assert any("objects: window, chair" in text for text in composite_texts)
    assert all(text.count("artist trigger") == 1 for text in composite_texts)


def test_disabled_mode_does_not_require_a_tokenizer_or_touch_dataset():
    dataset = FakeDataset()
    before = [list(bucket) for bucket in dataset.bucket_manager.buckets]

    result = configure_caption_length_bucketing(
        _args(enable_caption_length_bucketing=False),
        SimpleNamespace(datasets=[dataset]),
        None,
        max_length=1024,
    )

    assert result == []
    assert dataset.bucket_manager.buckets == before


@pytest.mark.parametrize(
    "override,match",
    [
        ({"adapter_jina": False}, "adapter_jina"),
        ({"jina_adapter_cross_attn_mask": False}, "cross_attn_mask"),
        ({"caption_length_bucket_window_batches": 0}, "window_batches"),
        ({"caption_length_scan_workers": -1}, "scan_workers"),
        ({"caption_length_scan_batch_size": 0}, "scan_batch_size"),
    ],
)
def test_configuration_rejects_unsafe_or_invalid_modes(override, match):
    with pytest.raises(ValueError, match=match):
        configure_caption_length_bucketing(
            _args(**override),
            SimpleNamespace(datasets=[FakeDataset()]),
            FakeTokenizer(),
            max_length=1024,
        )


class CacheableFakeTokenizer(FakeTokenizer):
    special_tokens_map = {"bos_token": "<s>", "eos_token": "</s>"}
    truncation_side = "right"

    def __init__(self, vocabulary="original"):
        super().__init__()
        self.backend_tokenizer = SimpleNamespace(to_str=lambda: '{"vocabulary": "' + vocabulary + '"}')


def test_disk_cache_reuses_estimates_and_invalidates_changed_inputs(tmp_path, monkeypatch):
    from library import caption_length_cache

    monkeypatch.setattr(caption_length_cache, "version", lambda name: "test")
    args = _args(caption_length_cache_dir=str(tmp_path))
    first = FakeDataset()
    first_tokenizer = CacheableFakeTokenizer()
    baseline = configure_caption_length_bucketing(args, first, first_tokenizer, 1024)
    second = FakeDataset()
    second_tokenizer = CacheableFakeTokenizer()
    cached = configure_caption_length_bucketing(args, second, second_tokenizer, 1024)
    assert second_tokenizer.calls == []
    assert cached[0]["caption_length_cache_hits"] == len(second.image_data)
    assert first.caption_length_chunks_by_key == second.caption_length_chunks_by_key
    assert baseline[0]["estimated_padded_tokens"] == cached[0]["estimated_padded_tokens"]
    assert first.bucket_manager.buckets == second.bucket_manager.buckets

    second.image_data["short_a"].caption = "changed caption"
    configure_caption_length_bucketing(args, second, second_tokenizer, 1024)
    assert second_tokenizer.calls[-1][0] == ("changed caption",)

    # Each affects tokenization or the deterministic candidate probabilities.
    for name, value in (("caption_prefix", "prefix"), ("caption_suffix", "suffix"),
                        ("merged_caption_mode_weights", "tags=0.5,long_caption=0.5"),
                        ("enable_nlp_caption_filter", True), ("nlp_caption_filter_terms", "clean,high resolution")):
        tokenizer = CacheableFakeTokenizer()
        setattr(second.image_to_subset["short_a"], name, value)
        changed = configure_caption_length_bucketing(args, second, tokenizer, 1024)
        assert changed[0]["caption_length_cache_hits"] == 0

    for tokenizer, length in ((CacheableFakeTokenizer(), 512), (CacheableFakeTokenizer("new"), 1024)):
        result = configure_caption_length_bucketing(args, second, tokenizer, length)
        assert result[0]["caption_length_cache_hits"] == 0


def test_interrupted_scan_only_caches_fully_tokenized_samples(tmp_path, monkeypatch):
    from library import caption_length_cache

    monkeypatch.setattr(caption_length_cache, "version", lambda name: "test")
    args = _args(caption_length_cache_dir=str(tmp_path))
    dataset = FakeDataset()
    subset = next(iter(dataset.image_to_subset.values()))
    dataset.image_data = {str(i): SimpleNamespace(caption="sample " + str(i)) for i in range(600)}
    dataset.image_to_subset = {key: subset for key in dataset.image_data}
    dataset.bucket_manager = FakeBucketManager([list(dataset.image_data)])
    tokenizer = CacheableFakeTokenizer()
    original_call = CacheableFakeTokenizer.__call__

    def interrupt_second_batch(self, *values, **kwargs):
        if len(self.calls) == 1:
            raise KeyboardInterrupt
        return original_call(self, *values, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(CacheableFakeTokenizer, "__call__", interrupt_second_batch)
        with pytest.raises(KeyboardInterrupt):
            configure_caption_length_bucketing(args, dataset, tokenizer, 1024)

    resumed_tokenizer = CacheableFakeTokenizer()
    result = configure_caption_length_bucketing(args, dataset, resumed_tokenizer, 1024)
    assert result[0]["caption_length_cache_hits"] == 512
    assert result[0]["format_candidates_tokenized_this_run"] == 88
    assert len(resumed_tokenizer.calls[0][0]) == 88


def test_progress_is_logged_before_and_during_scan(monkeypatch):
    events = []
    namespace = configure_caption_length_bucketing.__globals__
    monkeypatch.setitem(namespace, "logger", SimpleNamespace(info=lambda *args: events.append(args)))
    ticks = iter(range(0, 1000, 6))
    monkeypatch.setitem(namespace, "time", SimpleNamespace(monotonic=lambda: next(ticks)))
    configure_caption_length_bucketing(_args(), FakeDataset(), FakeTokenizer(), 1024)
    assert events[0][0].startswith("Estimating Jina caption lengths")
    assert sum(event[0].startswith("Jina caption lengths:") for event in events) > 1


def test_interrupted_sample_with_multiple_batches_is_not_cached(tmp_path, monkeypatch):
    from library import caption_length_cache

    monkeypatch.setattr(caption_length_cache, "version", lambda name: "test")
    namespace = configure_caption_length_bucketing.__globals__
    candidates = [("variant " + str(i), 1 / 513) for i in range(513)]
    monkeypatch.setitem(namespace, "_caption_candidates_for_length_bucketing", lambda image, subset: candidates)
    dataset = FakeDataset()
    dataset.image_data = {"one": SimpleNamespace(caption="merged source")}
    dataset.image_to_subset = {"one": next(iter(dataset.image_to_subset.values()))}
    dataset.bucket_manager = FakeBucketManager([["one"]])
    args = _args(caption_length_cache_dir=str(tmp_path))
    tokenizer = CacheableFakeTokenizer()
    original_call = CacheableFakeTokenizer.__call__

    def interrupt_second_batch(self, *values, **kwargs):
        if len(self.calls) == 1:
            raise KeyboardInterrupt
        return original_call(self, *values, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(CacheableFakeTokenizer, "__call__", interrupt_second_batch)
        with pytest.raises(KeyboardInterrupt):
            configure_caption_length_bucketing(args, dataset, tokenizer, 1024)
    result = configure_caption_length_bucketing(args, dataset, CacheableFakeTokenizer(), 1024)
    assert result[0]["caption_length_cache_hits"] == 0
    assert result[0]["format_candidates_tokenized_this_run"] == 513
