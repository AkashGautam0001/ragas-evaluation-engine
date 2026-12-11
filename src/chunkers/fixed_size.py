"""
────────────────────────────────────────────────────────────────
STRATEGY 1 — Fixed-size (token-aware) chunking

What it does:
  Splits the document every N tokens with an M-token overlap.
  Uses tiktoken when available (exact token counts for OpenAI).
  Falls back to word-based splitting if tiktoken vocab can't download.

When to use:
  • Prototyping / baseline benchmarking
  • Homogeneous corpora (logs, records, Q&A datasets)
  • When ingestion speed matters most

Tradeoffs:
  ✅ Deterministic, lightning-fast, zero LLM calls
  ❌ Ignores sentence/paragraph boundaries — can bisect a thought
"""

from __future__ import annotations

from src.chunkers._tokenizer import get_tokenizer
from src.chunkers.base import BaseChunker, Chunk, resolve_chunk_sizes
from src.configs.settings import settings


class FixedSizeChunker(BaseChunker):
    """
    Token-exact fixed-size chunker with configurable overlap.

    Parameters
    ----------
    chunk_size    : Target tokens per chunk (default: settings.default_chunk_size)
    chunk_overlap : Token overlap between adjacent chunks; 0 is allowed
                    (default: settings.default_chunk_overlap)
    model         : Model name used to pick the tiktoken encoding
                    (default: settings.embedding_model)
    """

    name = "fixed_size"

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        model: str | None = None,
    ):
        self.chunk_size, self.chunk_overlap = resolve_chunk_sizes(
            chunk_size,
            chunk_overlap,
            settings.default_chunk_size,
            settings.default_chunk_overlap,
        )
        self._tokenizer = get_tokenizer(model or settings.embedding_model)

    def __repr__(self) -> str:
        return f"FixedSizeChunker(chunk_size={self.chunk_size}, chunk_overlap={self.chunk_overlap})"

    def chunk(self, text: str, source: str = "unknown", **kwargs) -> list[Chunk]:
        tokens = self._tokenizer.encode(text)
        if not tokens:
            return []

        chunks: list[Chunk] = []
        step = self.chunk_size - self.chunk_overlap

        for start in range(0, len(tokens), step):
            end = min(start + self.chunk_size, len(tokens))
            window = tokens[start:end]

            chunk_text = self._tokenizer.decode(window).strip()
            if chunk_text:
                chunks.append(Chunk(
                    text=chunk_text,
                    metadata={
                        "source": source,
                        "strategy": self.name,
                        "chunk_size": self.chunk_size,
                        "chunk_overlap": self.chunk_overlap,
                        "token_start": start,
                        "token_end": end,
                    },
                    chunk_index=len(chunks),  # stays sequential if a window is skipped
                    token_count=len(window),
                ))

            # This window reached the end of the document. Without this break
            # the next window would be a pure duplicate of the overlap tail.
            if end >= len(tokens):
                break

        return chunks
