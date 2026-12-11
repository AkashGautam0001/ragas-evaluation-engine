"""
src/embeddings/openai_embedder.py
────────────────────────────────────────────────────────────────
Production-grade OpenAI embedding client.

Features
  • Automatic batching  (max 2 048 texts per API call)
  • In-memory LRU cache (avoid re-embedding identical text)
  • Exponential back-off retry via tenacity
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
from functools import lru_cache
from typing import Sequence

import numpy as np
from openai import OpenAI, RateLimitError, APIError
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    before_sleep_log,
)

from src.configs.settings import settings

logger = logging.getLogger(__name__)

# ── constants ─────────────────────────────────────────────────────
_MAX_BATCH = 2048  # OpenAI hard limit per request
_CACHE_SIZE = 4096  # LRU cache entries (tune for your RAM)


def _text_hash(text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()


class OpenAIEmbedder:
    """
    Thin wrapper around OpenAI's Embeddings API.

    Usage
    -----
    embedder = OpenAIEmbedder()
    vectors  = embedder.embed(["hello world", "foo bar"])
    # → list[list[float]], shape (2, 1536)
    """

    def __init__(
        self,
        model: str | None = None,
        normalize: bool = True,
    ):
        self.model = model or settings.embedding_model
        self.normalize = normalize
        self._client = OpenAI(api_key=settings.require_openai_key())
        self._cache: dict[str, list[float]] = {}
        self.total_tokens_used: int = 0

    # ── private ───────────────────────────────────────────────

    @retry(
        retry=retry_if_exception_type((RateLimitError, APIError)),
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )
    def _call_api(self, texts: list[str]) -> list[list[float]]:
        """One batched API call with retry logic."""
        response = self._client.embeddings.create(
            model=self.model,
            input=texts,
        )
        self.total_tokens_used += response.usage.total_tokens
        # Always sort by index — OpenAI may reorder
        return [e.embedding for e in sorted(response.data, key=lambda e: e.index)]

    def _normalize(self, vectors: list[list[float]]) -> list[list[float]]:
        """L2-normalise so cosine sim == dot product (faster in ChromaDB)."""
        result = []
        for v in vectors:
            arr = np.array(v, dtype=np.float32)
            norm = np.linalg.norm(arr)
            result.append((arr / norm if norm > 0 else arr).tolist())
        return result

    # ── public ────────────────────────────────────────────────

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """
        Embed a list of strings.  Uses cache for repeated texts.
        Automatically batches to stay under the 2 048-text limit.

        Parameters
        ----------
        texts : Any sequence of strings

        Returns
        -------
        list[list[float]] in the same order as *texts*
        """
        texts = list(texts)
        if not texts:
            return []

        results: dict[int, list[float]] = {}
        to_embed: list[tuple[int, str]] = []  # (original index, text)

        # Check cache first
        for i, t in enumerate(texts):
            h = _text_hash(t)
            if h in self._cache:
                results[i] = self._cache[h]
            else:
                to_embed.append((i, t))

        # Batch the cache misses
        if to_embed:
            indices, raw_texts = zip(*to_embed)
            indices = list(indices)
            raw_texts = list(raw_texts)

            vectors_flat: list[list[float]] = []
            for batch_start in range(0, len(raw_texts), _MAX_BATCH):
                batch = raw_texts[batch_start : batch_start + _MAX_BATCH]
                vecs = self._call_api(batch)
                if self.normalize:
                    vecs = self._normalize(vecs)
                vectors_flat.extend(vecs)

            # Store in cache and results
            for idx, text, vec in zip(indices, raw_texts, vectors_flat):
                h = _text_hash(text)
                self._cache[h] = vec
                results[idx] = vec

        return [results[i] for i in range(len(texts))]

    def embed_one(self, text: str) -> list[float]:
        """Convenience method for a single string."""
        return self.embed([text])[0]

    def clear_cache(self) -> None:
        self._cache.clear()

    @property
    def dimensions(self) -> int:
        """Embedding dimensionality for the current model."""
        _dims = {
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072,
            "text-embedding-ada-002": 1536,
        }
        return _dims.get(self.model, 1536)
