import json
import os
import random
import threading

import pytest
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from library.caption_length_scan import CaptionLengthTokenizerPool, default_scan_workers


def make_tokenizer():
    backend = Tokenizer(models.WordLevel(
        {"<unk>": 0, "<s>": 1, "</s>": 2, "<pad>": 3, "word": 4, "seal": 5, "background": 6},
        unk_token="<unk>",
    ))
    backend.normalizer = normalizers.NFKC()
    backend.pre_tokenizer = pre_tokenizers.Whitespace()
    backend.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>", special_tokens=[("<s>", 1), ("</s>", 2)],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend, bos_token="<s>", eos_token="</s>", unk_token="<unk>", pad_token="<pad>",
    )


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("split_special_tokens", [False, True])
def test_fast_lengths_match_huggingface_and_preserve_tokenizer_and_rng(workers, side, split_special_tokens):
    tokenizer = make_tokenizer()
    tokenizer.truncation_side = side
    tokenizer.split_special_tokens = split_special_tokens
    texts = ["", "seal in the background", "海豹 café 👀\nbackground", "<s> word </s>"]
    texts += [" ".join(["word"] * length) for length in (1, 75, 76, 77, 152, 153, 600)]
    expected = [len(row) for row in tokenizer(
        texts, add_special_tokens=True, padding=False, truncation=True, max_length=155,
    )["input_ids"]]
    tokenizer_state = json.loads(tokenizer.backend_tokenizer.to_str())
    rng_state = random.getstate()
    with CaptionLengthTokenizerPool(tokenizer, 155, workers) as pool:
        futures = [pool.submit(texts[start:start + 2]) for start in range(0, len(texts), 2)]
        actual = [length for future in futures for length in future.result()]
    assert actual == expected
    assert json.loads(tokenizer.backend_tokenizer.to_str()) == tokenizer_state
    assert random.getstate() == rng_state


@pytest.mark.parametrize("original", [None, "false", "true"])
def test_worker_failure_restores_parallelism_and_joins_threads(monkeypatch, original):
    if original is None:
        monkeypatch.delenv("TOKENIZERS_PARALLELISM", raising=False)
    else:
        monkeypatch.setenv("TOKENIZERS_PARALLELISM", original)
    pool = CaptionLengthTokenizerPool(make_tokenizer(), 1024, 3)

    def fail(texts):
        raise RuntimeError("worker failed")

    monkeypatch.setattr(pool, "_encode", fail)
    with pytest.raises(RuntimeError, match="worker failed"):
        with pool:
            future = pool.submit(["word"])
            assert os.environ["TOKENIZERS_PARALLELISM"] == "false"
            future.result()
    assert os.environ.get("TOKENIZERS_PARALLELISM") == original
    assert not any(thread.name.startswith("caption-length") for thread in threading.enumerate())


def test_fully_cached_scan_pool_does_not_start_threads_or_change_environment(monkeypatch):
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "true")
    with CaptionLengthTokenizerPool(make_tokenizer(), 1024, 4) as pool:
        assert pool._executor is None
        assert pool._backend_json is None
        assert os.environ["TOKENIZERS_PARALLELISM"] == "true"
    assert os.environ["TOKENIZERS_PARALLELISM"] == "true"


def test_auto_workers_respect_cpu_affinity_and_local_ranks(monkeypatch):
    monkeypatch.setattr(os, "sched_getaffinity", lambda _: set(range(20)), raising=False)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    assert default_scan_workers() == 5
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "1")
    assert default_scan_workers() == 8
