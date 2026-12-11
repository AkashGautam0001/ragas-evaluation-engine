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

from src.chunkers._tokenizer import get_tokenizer
from src.chunkers.base import BaseChunker, Chunk, resolve_chunk_sizes
from src.configs.settings import settings

# Highest-priority boundary first. "" means "split on raw tokens" (last resort).
_DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]


class RecursiveChunker(BaseChunker):
    """
    Recursively splits text on natural boundaries until every
    chunk is within the token budget, then merges neighbouring
    pieces back up to ``chunk_size`` with up to ``chunk_overlap``
    tokens of overlap.

    Separators are kept attached to the text before them, so
    paragraph breaks and sentence punctuation survive chunking.
    """

    name = "recursive"

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        separators: list[str] | None = None,
        model: str | None = None,
    ):
        self.chunk_size, self.chunk_overlap = resolve_chunk_sizes(
            chunk_size,
            chunk_overlap,
            settings.default_chunk_size,
            settings.default_chunk_overlap,
        )
        self.separators = list(separators) if separators is not None else list(_DEFAULT_SEPARATORS)
        self._tokenizer = get_tokenizer(model or settings.embedding_model)

    def __repr__(self) -> str:
        return f"RecursiveChunker(chunk_size={self.chunk_size}, chunk_overlap={self.chunk_overlap})"

    def _token_len(self, text: str) -> int:
        return self._tokenizer.count(text)

    # ── splitting ─────────────────────────────────────────────

    def _split_text(self, text: str, separators: list[str]) -> list[str]:
        """Return pieces of *text*, each at most ``chunk_size`` tokens."""
        if not text.strip():
            return []
        if self._token_len(text) <= self.chunk_size:
            return [text]

        for i, sep in enumerate(separators):
            if sep == "":
                return self._split_by_tokens(text)
            if sep not in text:
                continue

            # Keep the separator on the end of each piece so that joining
            # pieces back together with "" reproduces the original text.
            parts = text.split(sep)
            pieces = [p + sep for p in parts[:-1]] + [parts[-1]]
            finer = separators[i + 1:]

            results: list[str] = []
            fitting: list[str] = []
            for piece in pieces:
                if not piece.strip():
                    continue
                if self._token_len(piece) <= self.chunk_size:
                    fitting.append(piece)
                else:
                    results.extend(self._merge(fitting))
                    fitting = []
                    results.extend(self._split_text(piece, finer))
            results.extend(self._merge(fitting))
            return results

        # Custom separator list without "" and none matched: hard split.
        return self._split_by_tokens(text)

    def _split_by_tokens(self, text: str) -> list[str]:
        """Last resort for unbroken text (URLs, hashes): cut on token windows."""
        tokens = self._tokenizer.encode(text)
        step = self.chunk_size - self.chunk_overlap
        out: list[str] = []
        for start in range(0, len(tokens), step):
            out.append(self._tokenizer.decode(tokens[start:start + self.chunk_size]))
            if start + self.chunk_size >= len(tokens):
                break
        return out

    def _merge(self, pieces: list[str]) -> list[str]:
        """
        Greedily pack small pieces into chunks of at most ``chunk_size``
        tokens. When a chunk is emitted, trailing pieces totalling at most
        ``chunk_overlap`` tokens are carried into the next chunk.
        """
        chunks: list[str] = []
        window: list[str] = []
        sizes: list[int] = []

        for piece in pieces:
            n = self._token_len(piece)
            if window and sum(sizes) + n > self.chunk_size:
                chunks.append("".join(window))
                # Drop pieces from the front until what remains fits the
                # overlap budget AND leaves room for the incoming piece.
                while window and (
                    sum(sizes) > self.chunk_overlap or sum(sizes) + n > self.chunk_size
                ):
                    window.pop(0)
                    sizes.pop(0)
            window.append(piece)
            sizes.append(n)

        if window:
            chunks.append("".join(window))
        return chunks

    # ── public ────────────────────────────────────────────────

    def chunk(self, text: str, source: str = "unknown", **kwargs) -> list[Chunk]:
        raw_chunks = [c.strip() for c in self._split_text(text, self.separators)]
        raw_chunks = [c for c in raw_chunks if c]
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
        ]
