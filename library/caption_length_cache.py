"""Resumable CPU caption-length estimates; never cache training captions or RNG."""

import hashlib
import json
import logging
import sqlite3
from importlib.metadata import version
from pathlib import Path

logger = logging.getLogger(__name__)


class CaptionLengthCache:
    # Increment when caption rendering or the probability/chunk calculation changes.
    ALGORITHM_VERSION = 12

    def __init__(self, directory, tokenizer, max_length):
        self.connection = None
        self.pending_writes = 0
        backend = getattr(tokenizer, "backend_tokenizer", None)
        if backend is None:
            raise ValueError("Persistent caption-length caching requires a fast tokenizer.")
        backend_config = json.loads(backend.to_str())
        # The caller sets these explicitly on every estimation call. They can
        # otherwise reflect a previous tokenizer invocation and cause false misses.
        backend_config.pop("truncation", None)
        backend_config.pop("padding", None)
        signature = {
            "algorithm": self.ALGORITHM_VERSION,
            "max_length": int(max_length),
            "tokenizer_class": type(tokenizer).__module__ + "." + type(tokenizer).__name__,
            "backend": backend_config,
            "special_tokens": tokenizer.special_tokens_map,
            "truncation_side": tokenizer.truncation_side,
            "transformers": version("transformers"),
            "tokenizers": version("tokenizers"),
        }
        digest = hashlib.sha256(json.dumps(signature, sort_keys=True, default=str).encode()).hexdigest()
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / (digest + ".sqlite3")
        self.connection = sqlite3.connect(self.path, timeout=30)
        self.connection.execute(
            "CREATE TABLE IF NOT EXISTS estimates "
            "(fingerprint TEXT PRIMARY KEY, expected_chunks REAL NOT NULL, candidate_count INTEGER NOT NULL)"
        )
        self.connection.commit()

    @staticmethod
    def fingerprint(image_info, subset):
        # These are exactly the inputs used to render deterministic candidates.
        # Runtime dropout and shuffling remain stochastic and are not estimated.
        inputs = [
            str(getattr(image_info, "caption", "") or ""),
            getattr(subset, "caption_format", "auto"),
            getattr(subset, "artist_tag_format", "@ {artist}"),
            bool(getattr(subset, "enable_artist_conditioning_library", False)),
            getattr(subset, "caption_prefix", None),
            getattr(subset, "caption_suffix", None),
            getattr(subset, "merged_caption_mode_weights", None),
            bool(getattr(subset, "enable_nlp_caption_filter", False)),
            getattr(subset, "nlp_caption_filter_terms", ""),
        ]
        from library.merged_caption_options import DEFAULTS
        inputs.extend(getattr(subset, key, value) for key, value in DEFAULTS.items())
        return hashlib.sha256(json.dumps(inputs, ensure_ascii=False).encode()).hexdigest()

    def get(self, fingerprint):
        return self.connection.execute(
            "SELECT expected_chunks, candidate_count FROM estimates WHERE fingerprint = ?", (fingerprint,)
        ).fetchone()

    def put(self, fingerprint, expected_chunks, candidate_count):
        self.connection.execute(
            "INSERT OR REPLACE INTO estimates VALUES (?, ?, ?)",
            (fingerprint, expected_chunks, candidate_count),
        )
        self.pending_writes += 1
        if self.pending_writes >= 512:
            self.connection.commit()
            self.pending_writes = 0

    def close(self):
        if self.connection is not None:
            try:
                self.connection.commit()
            finally:
                self.connection.close()
                self.connection = None


def open_caption_length_cache(args, tokenizer, max_length):
    directory = getattr(args, "caption_length_cache_dir", None)
    if directory is None:
        dataset_config = getattr(args, "dataset_config", None)
        if dataset_config:
            directory = Path(dataset_config).resolve().parent / ".caption-length-cache"
    if not directory or getattr(tokenizer, "backend_tokenizer", None) is None:
        return None
    try:
        cache = CaptionLengthCache(directory, tokenizer, max_length)
    except (OSError, ValueError, sqlite3.Error) as error:
        logger.warning("Caption-length cache unavailable (%s); estimating without a disk cache.", error)
        return None
    logger.info("Caption-length cache: %s", cache.path)
    return cache
