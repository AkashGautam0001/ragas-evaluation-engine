"""
────────────────────────────────────────────────────────────────
Production-grade OpenAI embedding client.

Features
  • Automatic batching  (≤ 2 048 texts AND ≤ ~250k tokens per API call)
  • Bounded in-memory LRU cache keyed by (model, text)
  • Retries transient errors only (429 / timeouts / 5xx); fails fast otherwise
  • Clear errors for empty or over-long inputs before any API call
  • L2-normalised vectors (cosine sim becomes a dot product → faster)
  • Usage tracking (tokens consumed)

Model notes (2025)
  text-embedding-3-small  — 1 536 dims, $0.02 / M tokens  ← default
  text-embedding-3-large  — 3 072 dims, $0.13 / M tokens  (higher quality)
  text-embedding-ada-002  — 1 536 dims, $0.10 / M tokens  (legacy)
"""

from __future__ import annotations

import hashlib
import logging
from collections import OrderedDict
from collections.abc import Sequence

import numpy as np

from src.chunkers._tokenizer import get_tokenizer
from src.configs.settings import settings
from src.openai_client import make_openai_client, transient_retry

logger = logging.getLogger(__name__)

# ── API limits ────────────────────────────────────────────────────
_MAX_BATCH = 2048                # max inputs per request
_MAX_BATCH_TOKENS = 250_000      # API limit is 300k tokens/request; keep headroom
_MAX_INPUT_TOKENS = 8191         # per-input limit of text-embedding-3 models

_DIMENSIONS = {
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
    "text-embedding-ada-002": 1536,
}


class OpenAIEmbedder:
    """
    Thin wrapper around OpenAI's Embeddings API.

    Usage
    -----
    embedder = OpenAIEmbedder()
    vectors  = embedder.embed(["hello world", "foo bar"])
    # → list[list[float]], shape (2, 1536)

    Parameters
    ----------
    model      : Embedding model (default: settings.embedding_model)
    normalize  : L2-normalise vectors
    cache_size : Max cached vectors (default: settings.embedding_cache_size;
                 0 disables caching)
    """

    def __init__(
        self,
        model: str | None = None,
        normalize: bool = True,
        cache_size: int | None = None,
    ):
        self.model = model or settings.embedding_model
        self.normalize = normalize
        self.cache_size = settings.embedding_cache_size if cache_size is None else cache_size
        if self.cache_size < 0:
            raise ValueError(f"cache_size must be >= 0 (got {self.cache_size})")

        self._client = make_openai_client()  # raises ConfigurationError if no key
        self._tokenizer = get_tokenizer(self.model)
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self.total_tokens_used: int = 0
        self.cache_hits: int = 0

    # ── cache ─────────────────────────────────────────────────

    def _cache_key(self, text: str) -> str:
        # Model is part of the key: vectors from different models differ.
        return hashlib.sha256(f"{self.model}\x1f{text}".encode()).hexdigest()

    def _cache_get(self, key: str) -> list[float] | None:
        vec = self._cache.get(key)
        if vec is not None:
            self._cache.move_to_end(key)
            self.cache_hits += 1
        return vec

    def _cache_put(self, key: str, vec: list[float]) -> None:
        if self.cache_size == 0:
            return
        self._cache[key] = vec
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)  # evict least recently used

    # ── API ───────────────────────────────────────────────────

    @transient_retry(logger)
    def _call_api(self, texts: list[str]) -> list[list[float]]:
        """One batched API call; transient errors are retried."""
        response = self._client.embeddings.create(model=self.model, input=texts)
        if response.usage is not None:
            self.total_tokens_used += response.usage.total_tokens
        if len(response.data) != len(texts):
            raise RuntimeError(
                f"Embedding API returned {len(response.data)} vectors for {len(texts)} inputs"
            )
        # Always sort by index — never rely on response order
        return [e.embedding for e in sorted(response.data, key=lambda e: e.index)]

    def _normalize(self, vectors: list[list[float]]) -> list[list[float]]:
        """L2-normalise so cosine sim == dot product."""
        result = []
        for v in vectors:
            arr = np.asarray(v, dtype=np.float32)
            norm = np.linalg.norm(arr)
            result.append((arr / norm if norm > 0 else arr).tolist())
        return result

    def _batches(self, texts: list[str], token_counts: list[int]):
        """Yield (start, end) ranges within both the count and token limits."""
        start, tokens = 0, 0
        for i, n in enumerate(token_counts):
            if i > start and (i - start >= _MAX_BATCH or tokens + n > _MAX_BATCH_TOKENS):
                yield start, i
                start, tokens = i, 0
            tokens += n
        if start < len(texts):
            yield start, len(texts)

    # ── public ────────────────────────────────────────────────

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """
        Embed a list of strings, in order. Cached texts are not re-sent.

        Raises
        ------
        ValueError : an input is empty or longer than the model accepts
        openai.APIError : after retries are exhausted (transient) or
                          immediately (permanent, e.g. invalid key)
        """
        texts = list(texts)
        if not texts:
            return []

        results: list[list[float] | None] = [None] * len(texts)
        misses: dict[str, list[int]] = {}  # cache key → positions needing it
        miss_texts: list[str] = []

        for i, t in enumerate(texts):
            if not isinstance(t, str) or not t.strip():
                raise ValueError(f"Cannot embed empty text (input #{i})")
            key = self._cache_key(t)
            cached = self._cache_get(key)
            if cached is not None:
                results[i] = cached
            elif key in misses:
                misses[key].append(i)  # duplicate within this call: embed once
            else:
                misses[key] = [i]
                miss_texts.append(t)

        if miss_texts:
            token_counts = [self._tokenizer.count(t) for t in miss_texts]
            for i, n in enumerate(token_counts):
                if n > _MAX_INPUT_TOKENS:
                    raise ValueError(
                        f"Input of {n} tokens exceeds the {_MAX_INPUT_TOKENS}-token limit "
                        f"of {self.model}; chunk the text smaller (text starts: {miss_texts[i][:60]!r})"
                    )

            miss_keys = list(misses)
            for start, end in self._batches(miss_texts, token_counts):
                vecs = self._call_api(miss_texts[start:end])
                if self.normalize:
                    vecs = self._normalize(vecs)
                for key, vec in zip(miss_keys[start:end], vecs, strict=True):
                    self._cache_put(key, vec)
                    for pos in misses[key]:
                        results[pos] = vec

        return results  # type: ignore[return-value]  # every slot is filled

    def embed_one(self, text: str) -> list[float]:
        """Convenience method for a single string."""
        return self.embed([text])[0]

    def clear_cache(self) -> None:
        self._cache.clear()

    @property
    def dimensions(self) -> int:
        """Embedding dimensionality for the current model."""
        return _DIMENSIONS.get(self.model, 1536)
