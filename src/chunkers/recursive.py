"""
────────────────────────────────────────────────────────────────
STRATEGY 2 — Recursive / Hierarchical chunking

What it does:
  Tries to split on natural language boundaries in priority order:
    paragraphs (\n\n) → sentences (. ! ?) → clauses (, ;) → words
  Recurses until every piece is ≤ chunk_size tokens.

Why this beats fixed-size:
  Preserves complete sentences/paragraphs wherever possible.
  Backed by 2025-2026 benchmarks (Vectra 2026: 69% vs 54% accuracy).

When to use:
  • Default choice for mixed/unknown corpora
  • News articles, technical docs, books
"""

from __future__ import annotations
from src.chunkers.base import BaseChunker, Chunk
from src.configs.settings import settings

_DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]


def _word_count(text: str) -> int:
    return len(text.split())


class RecursiveChunker(BaseChunker):
    """
    Recursively splits text on natural boundaries until every
    chunk is within the token budget.
    """

    name = "recursive"

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        separators: list[str] | None = None,
        model: str = "text-embedding-3-small",
    ):
        self.chunk_size = chunk_size or settings.default_chunk_size
        self.chunk_overlap = chunk_overlap or settings.default_chunk_overlap
        self.separators = separators or _DEFAULT_SEPARATORS

        # Try tiktoken, fall back to word count
        try:
            import tiktoken

            enc = tiktoken.encoding_for_model(model)
            self._token_len = lambda t: len(enc.encode(t))
        except Exception:
            self._token_len = _word_count

    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        if not text.strip():
            return []
        if self._token_len(text) <= self.chunk_size:
            return [text.strip()]

        for i, sep in enumerate(separators):
            if sep == "":
                parts = list(text)
            elif sep in text:
                parts = text.split(sep)
                parts = [
                    (p + sep if j < len(parts) - 1 else p) for j, p in enumerate(parts)
                ]
            else:
                continue

            remaining = separators[i + 1 :] if i + 1 < len(separators) else [""]
            return self._merge_and_recurse(parts, remaining)

        return [
            text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)
        ]

    def _merge_and_recurse(self, parts: list[str], remaining: list[str]) -> list[str]:
        results: list[str] = []
        current = ""

        for part in parts:
            part = part.strip()
            if not part:
                continue

            tentative = (current + " " + part).strip() if current else part

            if self._token_len(tentative) <= self.chunk_size:
                current = tentative
            else:
                if current:
                    results.append(current)
                    # Carry overlap
                    words = current.split()
                    current = " ".join(words[-self.chunk_overlap :]) if words else ""

                if self._token_len(part) > self.chunk_size:
                    results.extend(self._split_text(part, remaining))
                    current = ""
                else:
                    current = (current + " " + part).strip() if current else part

        if current.strip():
            results.append(current.strip())

        return [r for r in results if r.strip()]

    def chunk(self, text: str, source: str = "unknown", **kwargs) -> list[Chunk]:
        raw_chunks = self._split_text(text, self.separators)
        return [
            Chunk(
                text=c,
                metadata={
                    "source": source,
                    "strategy": self.name,
                    "chunk_size": self.chunk_size,
                    "chunk_overlap": self.chunk_overlap,
                },
                chunk_index=i,
                token_count=self._token_len(c),
            )
            for i, c in enumerate(raw_chunks)
            if c.strip()
        ]
