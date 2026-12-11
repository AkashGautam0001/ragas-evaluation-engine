"""
────────────────────────────────────────────────────────────────
STRATEGY 3 — Semantic chunking (embedding-based)
═════════════════════════════════════════════════
What it does
  1. Split text into sentences
  2. Embed a small window of sentences around every sentence
  3. Compute cosine similarity between adjacent windows
  4. When similarity drops below a threshold → start a new chunk

Why this is powerful
  Each chunk is a *topically coherent unit*.  The LLM reads context
  that all belongs to the same semantic neighbourhood.

Cost / Speed tradeoff
  Every sentence window costs embedding tokens at ingestion time.
  Embedding goes through OpenAIEmbedder, so requests are batched,
  retried on transient errors, and cached.

When to use it
  • Mixed-topic documents (whitepapers, books, reports)
  • When retrieval precision matters more than ingestion speed

Implementation notes
  • Chunk text is sliced from the original document, so paragraph
    breaks and formatting are preserved.
  • Groups smaller than `min_chunk_sentences` are merged into a
    neighbour, and no chunk exceeds `max_chunk_tokens` (an
    unbroken topic would otherwise become one huge chunk that the
    embedding API rejects).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from src.chunkers._tokenizer import get_tokenizer
from src.chunkers.base import BaseChunker, Chunk
from src.chunkers.recursive import RecursiveChunker
from src.configs.settings import settings

# Sentence boundary: ., ! or ? followed by whitespace and an uppercase letter,
# digit or opening quote/bracket. Requiring a capital after the gap avoids
# splitting most abbreviations such as "e.g. this".
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")

# Text-embedding-3 models accept at most 8191 tokens per input.
_MAX_EMBED_INPUT_TOKENS = 8000


class _Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass
class _Group:
    start: int                        # first sentence index (inclusive)
    end: int                          # last sentence index (exclusive)
    boundary_similarity: float | None  # similarity across the boundary before `start`


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    """Return (start, end) character spans of the sentences in *text*."""
    spans: list[tuple[int, int]] = []
    pos = 0
    for m in _SENTENCE_BOUNDARY.finditer(text):
        if text[pos:m.start()].strip():
            spans.append((pos, m.start()))
        pos = m.end()
    if text[pos:].strip():
        spans.append((pos, len(text)))
    return spans


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    va, vb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    return float(np.dot(va, vb) / denom) if denom else 0.0


class SemanticChunker(BaseChunker):
    """
    Groups sentences into variable-length chunks by detecting
    semantic topic shifts via embedding cosine similarity.

    Parameters
    ----------
    breakpoint_threshold : Similarity below this → start new chunk
                           (0.0 = never split, 1.0 = split almost everywhere).
                           Default: settings.semantic_breakpoint_threshold
    window_size          : Sentences per embedding window (smooths noisy splits)
    min_chunk_sentences  : Groups smaller than this are merged into a neighbour
    max_chunk_tokens     : Hard upper bound per chunk (default: 2 × default_chunk_size)
    embedder             : Anything with `embed(texts) -> vectors`. Defaults to
                           OpenAIEmbedder (requires OPENAI_API_KEY).
    embedding_model      : Model for the default embedder and token counting
    """

    name = "semantic"

    def __init__(
        self,
        breakpoint_threshold: float | None = None,
        window_size: int = 3,
        min_chunk_sentences: int = 2,
        max_chunk_tokens: int | None = None,
        embedder: _Embedder | None = None,
        embedding_model: str | None = None,
    ):
        self.threshold = (
            settings.semantic_breakpoint_threshold
            if breakpoint_threshold is None
            else breakpoint_threshold
        )
        self.window_size = window_size
        self.min_chunk_sentences = min_chunk_sentences
        self.max_chunk_tokens = (
            2 * settings.default_chunk_size if max_chunk_tokens is None else max_chunk_tokens
        )
        self.embedding_model = embedding_model or settings.embedding_model

        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError(f"breakpoint_threshold must be in [0, 1] (got {self.threshold})")
        if self.window_size < 1:
            raise ValueError(f"window_size must be >= 1 (got {self.window_size})")
        if self.min_chunk_sentences < 1:
            raise ValueError(f"min_chunk_sentences must be >= 1 (got {self.min_chunk_sentences})")
        if self.max_chunk_tokens < 16:
            raise ValueError(f"max_chunk_tokens must be >= 16 (got {self.max_chunk_tokens})")

        self._tokenizer = get_tokenizer(self.embedding_model)

        if embedder is None:
            # Imported lazily so the chunkers package does not pull in the
            # OpenAI client unless semantic chunking is actually used.
            from src.embeddings.openai_embedder import OpenAIEmbedder

            embedder = OpenAIEmbedder(model=self.embedding_model)  # raises if no API key
        self._embedder = embedder

    def __repr__(self) -> str:
        return (
            f"SemanticChunker(breakpoint_threshold={self.threshold}, "
            f"window_size={self.window_size}, max_chunk_tokens={self.max_chunk_tokens})"
        )

    # ── embedding ─────────────────────────────────────────────

    def _window_texts(self, sentences: list[str]) -> list[str]:
        """One text per sentence: the sentence plus its neighbours."""
        half = self.window_size // 2
        windows: list[str] = []
        for i in range(len(sentences)):
            window = " ".join(sentences[max(0, i - half): i + half + 1])
            tokens = self._tokenizer.encode(window)
            if len(tokens) > _MAX_EMBED_INPUT_TOKENS:
                window = self._tokenizer.decode(tokens[:_MAX_EMBED_INPUT_TOKENS])
            windows.append(window)
        return windows

    # ── grouping ──────────────────────────────────────────────

    def _group_sentences(self, similarities: list[float], n: int) -> list[_Group]:
        groups: list[_Group] = []
        start = 0
        for i, sim in enumerate(similarities):
            if sim < self.threshold:
                groups.append(_Group(start, i + 1, similarities[start - 1] if start else None))
                start = i + 1
        groups.append(_Group(start, n, similarities[start - 1] if start else None))

        # Merge undersized groups into the previous one (or, for the first
        # group, into the next) so we never emit tiny fragments.
        merged: list[_Group] = []
        for g in groups:
            if merged and (
                g.end - g.start < self.min_chunk_sentences
                or merged[-1].end - merged[-1].start < self.min_chunk_sentences
            ):
                merged[-1].end = g.end
            else:
                merged.append(g)
        return merged

    def _enforce_max_tokens(self, group: _Group, spans: list[tuple[int, int]], text: str):
        """Yield (text, sentence_count, boundary_similarity) pieces ≤ max_chunk_tokens."""
        whole = text[spans[group.start][0]: spans[group.end - 1][1]]
        if self._tokenizer.count(whole) <= self.max_chunk_tokens:
            yield whole, group.end - group.start, group.boundary_similarity
            return

        # Too big: pack whole sentences greedily; hard-split any single
        # sentence that is itself over the limit.
        splitter = RecursiveChunker(
            chunk_size=self.max_chunk_tokens, chunk_overlap=0, model=self.embedding_model
        )
        first = True
        i = group.start
        while i < group.end:
            j = i + 1
            while (
                j < group.end
                and self._tokenizer.count(text[spans[i][0]: spans[j][1]]) <= self.max_chunk_tokens
            ):
                j += 1
            piece = text[spans[i][0]: spans[j - 1][1]]
            if self._tokenizer.count(piece) <= self.max_chunk_tokens:
                yield piece, j - i, group.boundary_similarity if first else None
            else:
                for k, sub in enumerate(splitter.chunk(piece)):
                    yield sub.text, 1, group.boundary_similarity if first and k == 0 else None
            first = False
            i = j

    # ── public ────────────────────────────────────────────────

    def chunk(self, text: str, source: str = "unknown", **kwargs) -> list[Chunk]:
        if not text.strip():
            return []

        spans = _sentence_spans(text)
        sentences = [text[s:e].strip() for s, e in spans]

        if len(sentences) <= self.min_chunk_sentences:
            # Too small to split: one group covering everything.
            groups = [_Group(0, len(sentences), None)]
        else:
            embeddings = self._embedder.embed(self._window_texts(sentences))
            similarities = [
                _cosine_similarity(embeddings[i], embeddings[i + 1])
                for i in range(len(embeddings) - 1)
            ]
            groups = self._group_sentences(similarities, len(sentences))

        chunks: list[Chunk] = []
        for group in groups:
            for piece, sentence_count, boundary_sim in self._enforce_max_tokens(group, spans, text):
                piece = piece.strip()
                if not piece:
                    continue
                metadata: dict[str, Any] = {
                    "source": source,
                    "strategy": self.name,
                    "breakpoint_threshold": self.threshold,
                    "sentence_count": sentence_count,
                }
                # Vector stores reject None metadata values: only set when known.
                if boundary_sim is not None:
                    metadata["boundary_similarity"] = round(boundary_sim, 4)
                chunks.append(
                    Chunk(
                        text=piece,
                        metadata=metadata,
                        chunk_index=len(chunks),
                        token_count=self._tokenizer.count(piece),
                    )
                )
        return chunks
