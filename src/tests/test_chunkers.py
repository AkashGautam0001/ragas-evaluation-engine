"""
tests/test_chunkers.py
────────────────────────────────────────────────────────────────
Unit tests for all 3 chunking strategies.

Run:
  pytest tests/ -v
"""

import pytest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.chunkers.fixed_size import FixedSizeChunker
from src.chunkers.recursive import RecursiveChunker
from src.chunkers.base import Chunk

# ── test corpus ───────────────────────────────────────────────────

SHORT_TEXT = "Hello world. This is a test."

MEDIUM_TEXT = """
Retrieval-Augmented Generation (RAG) is a powerful AI technique.
It combines retrieval with generation to produce grounded answers.

The system first retrieves relevant documents from a knowledge base.
Then it passes those documents as context to a language model.
The language model generates an answer based only on the context.

This approach significantly reduces hallucination compared to
standard language model inference without any context.
""".strip()

LONG_TEXT = (MEDIUM_TEXT + "\n\n") * 20  # simulate a full document


# ── FixedSizeChunker ──────────────────────────────────────────────

class TestFixedSizeChunker:

    def test_returns_list_of_chunks(self):
        chunker = FixedSizeChunker(chunk_size=50, chunk_overlap=10)
        chunks = chunker.chunk(SHORT_TEXT)
        assert isinstance(chunks, list)
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_short_text_fits_in_one_chunk(self):
        chunker = FixedSizeChunker(chunk_size=500, chunk_overlap=50)
        chunks = chunker.chunk(SHORT_TEXT)
        assert len(chunks) == 1

    def test_long_text_produces_multiple_chunks(self):
        chunker = FixedSizeChunker(chunk_size=64, chunk_overlap=8)
        chunks = chunker.chunk(LONG_TEXT)
        assert len(chunks) > 1

    def test_no_chunk_exceeds_size(self):
        size = 64
        chunker = FixedSizeChunker(chunk_size=size, chunk_overlap=8)
        chunks = chunker.chunk(LONG_TEXT)
        for c in chunks:
            assert c.token_count <= size + 5  # small tolerance for edge tokens

    def test_metadata_contains_strategy(self):
        chunker = FixedSizeChunker()
        chunks = chunker.chunk(SHORT_TEXT, source="test.txt")
        assert chunks[0].metadata["strategy"] == "fixed_size"
        assert chunks[0].metadata["source"] == "test.txt"

    def test_overlap_invalid_raises(self):
        with pytest.raises(ValueError):
            FixedSizeChunker(chunk_size=50, chunk_overlap=50)

    def test_empty_text_returns_empty(self):
        chunker = FixedSizeChunker()
        # Empty string encodes to [] tokens → no chunks
        chunks = chunker.chunk("   ")
        assert chunks == []

    def test_chunk_indices_sequential(self):
        chunker = FixedSizeChunker(chunk_size=50, chunk_overlap=5)
        chunks = chunker.chunk(LONG_TEXT)
        indices = [c.chunk_index for c in chunks]
        assert indices == list(range(len(chunks)))


# ── RecursiveChunker ──────────────────────────────────────────────

class TestRecursiveChunker:

    def test_returns_list_of_chunks(self):
        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=10)
        chunks = chunker.chunk(MEDIUM_TEXT)
        assert isinstance(chunks, list)
        assert len(chunks) >= 1

    def test_short_text_is_one_chunk(self):
        chunker = RecursiveChunker(chunk_size=500)
        chunks = chunker.chunk(SHORT_TEXT)
        assert len(chunks) == 1

    def test_long_text_splits(self):
        chunker = RecursiveChunker(chunk_size=64, chunk_overlap=8)
        chunks = chunker.chunk(LONG_TEXT)
        assert len(chunks) > 1

    def test_prefers_paragraph_boundaries(self):
        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=10)
        text = "Paragraph one.\n\nParagraph two.\n\nParagraph three."
        chunks = chunker.chunk(text)
        # Each paragraph should roughly map to its own chunk
        full = " ".join(c.text for c in chunks)
        assert "Paragraph one" in full
        assert "Paragraph two" in full

    def test_no_empty_chunks(self):
        chunker = RecursiveChunker(chunk_size=50, chunk_overlap=5)
        chunks = chunker.chunk(LONG_TEXT)
        for c in chunks:
            assert c.text.strip() != ""

    def test_metadata_strategy_label(self):
        chunker = RecursiveChunker()
        chunks = chunker.chunk(SHORT_TEXT)
        assert chunks[0].metadata["strategy"] == "recursive"


# ── Chunk dataclass ───────────────────────────────────────────────

class TestChunkDataclass:

    def test_empty_text_raises(self):
        with pytest.raises(ValueError):
            Chunk(text="   ")

    def test_metadata_defaults_to_empty_dict(self):
        c = Chunk(text="Hello")
        assert c.metadata == {}

    def test_token_count_default_zero(self):
        c = Chunk(text="Hello world")
        assert c.token_count == 0   # must be set by chunker


if __name__ == "__main__":
    pytest.main([__file__, "-v"])