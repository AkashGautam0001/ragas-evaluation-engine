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
from src.chunkers.base import BaseChunker, Chunk
from src.configs.settings import settings


def _make_encoder(model: str):
    """Return a (encode, decode) pair. Falls back to word splitting."""
    try:
        import tiktoken
        enc = tiktoken.encoding_for_model(model)
        return enc.encode, enc.decode
    except Exception:
        # Offline / network-blocked fallback: treat each word as one token
        def word_encode(text: str) -> list[str]:
            return text.split()
        def word_decode(tokens: list[str]) -> str:
            return " ".join(tokens)
        return word_encode, word_decode


class FixedSizeChunker(BaseChunker):
    """
    Token-exact fixed-size chunker with configurable overlap.

    Parameters
    ----------
    chunk_size    : Target tokens per chunk
    chunk_overlap : Token overlap between adjacent chunks
    model         : tiktoken model name (for exact token counting)
    """

    name = "fixed_size"

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        model: str = "text-embedding-3-small",
    ):
        self.chunk_size = chunk_size or settings.default_chunk_size
        self.chunk_overlap = chunk_overlap or settings.default_chunk_overlap

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be < chunk_size")

        self._encode, self._decode = _make_encoder(model)

    def chunk(self, text: str, source: str = "unknown", **kwargs) -> list[Chunk]:
        tokens = self._encode(text)
        if not tokens:
            return []

        chunks: list[Chunk] = []
        step = self.chunk_size - self.chunk_overlap

        for chunk_num, start in enumerate(range(0, len(tokens), step)):
            end = start + self.chunk_size
            window = tokens[start:end]
            if not window:
                break

            chunk_text = self._decode(window).strip()
            if not chunk_text:
                continue

            chunks.append(Chunk(
                text=chunk_text,
                metadata={
                    "source": source,
                    "strategy": self.name,
                    "chunk_size": self.chunk_size,
                    "chunk_overlap": self.chunk_overlap,
                    "token_start": start,
                    "token_end": min(end, len(tokens)),
                },
                chunk_index=chunk_num,
                token_count=len(window),
            ))

        return chunks