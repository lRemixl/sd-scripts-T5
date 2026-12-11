"""Bounded CPU tokenization for deterministic caption-length preprocessing."""

from concurrent.futures import Future, ThreadPoolExecutor
import os


def default_scan_workers():
    try:
        cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpus = os.cpu_count() or 1
    try:
        processes = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
    except ValueError:
        processes = 1
    return max(1, min(8, cpus // processes))


class CaptionLengthTokenizerPool:
    """Use Rust tokenizers on Python threads, without Rayon's global pool.

    Workers share one backend clone configured before any threads start; the
    encode calls only borrow it immutably. Rust releases the GIL while encoding;
    Encoding.__len__ avoids materializing millions of Python token-ID lists.
    Workers start lazily so a fully cached scan creates no threads or clones.
    The caller applies results/cache writes in submission order.
    """

    def __init__(self, tokenizer, max_length, workers=0):
        from tokenizers import Tokenizer

        if workers < 0:
            raise ValueError("--caption_length_scan_workers must be nonnegative (0 selects automatically).")
        self.tokenizer = tokenizer
        self.max_length = max_length
        self._tokenizer_type = Tokenizer
        backend = getattr(tokenizer, "backend_tokenizer", None)
        self.fast = isinstance(backend, Tokenizer)
        self.workers = (workers or default_scan_workers()) if self.fast else 1
        self.max_pending = max(1, 2 * self.workers) if self.workers > 1 else 1
        self._backend = None
        self._backend_json = None
        self._executor = None
        self._started = False
        self._previous_parallelism = None

    def _start(self):
        if self._started:
            return
        if self.fast:
            self._backend_json = self.tokenizer.backend_tokenizer.to_str()
            self._backend = self._tokenizer_type.from_str(self._backend_json)
            self._backend.no_padding()
            self._backend.enable_truncation(
                self.max_length, direction=getattr(self.tokenizer, "truncation_side", "right"),
            )
            self._backend.encode_special_tokens = getattr(self.tokenizer, "split_special_tokens", False)
            # This is scoped to the scan and restored before training. Keeping
            # Rayon off prevents nested pools and adds no global fork hazard.
            self._previous_parallelism = os.environ.get("TOKENIZERS_PARALLELISM")
            os.environ["TOKENIZERS_PARALLELISM"] = "false"
        self._started = True
        if self.workers > 1:
            self._executor = ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="caption-length")

    def _encode(self, texts):
        if not self.fast:
            encoded = self.tokenizer(
                texts, add_special_tokens=True, padding=False, truncation=True, max_length=self.max_length,
            )
            rows = encoded["input_ids"] if isinstance(encoded, dict) else encoded.input_ids
            return [max(1, min(len(row), self.max_length)) for row in rows]
        return [max(1, min(len(row), self.max_length))
                for row in self._backend.encode_batch(texts, add_special_tokens=True)]

    def submit(self, texts):
        self._start()
        if self._executor is not None:
            return self._executor.submit(self._encode, texts)
        result = Future()
        result.set_result(self._encode(texts))
        return result

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        try:
            if self._executor is not None:
                self._executor.shutdown(wait=True, cancel_futures=True)
        finally:
            if self._started and self.fast:
                if self._previous_parallelism is None:
                    os.environ.pop("TOKENIZERS_PARALLELISM", None)
                else:
                    os.environ["TOKENIZERS_PARALLELISM"] = self._previous_parallelism
            self._executor = None
            self._started = False
            self._backend = None
