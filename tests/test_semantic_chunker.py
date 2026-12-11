"""
Unit tests for SemanticChunker.

A deterministic fake embedder stands in for OpenAI, so these tests
run offline and without an API key.
"""

import pytest

from src.chunkers.semantic import SemanticChunker, _sentence_spans
from src.configs.settings import ConfigurationError, settings


class TopicEmbedder:
    """Maps text to a 2-D vector by topic keyword; records every call."""

    def __init__(self):
        self.calls: list[list[str]] = []

    def embed(self, texts):
        self.calls.append(list(texts))
        return [[t.count("cat"), t.count("car")] for t in texts]


CATS = [f"The cat number {i} sleeps all day." for i in range(4)]
CARS = [f"The car number {i} drives on the road." for i in range(4)]
TWO_TOPICS = " ".join(CATS + CARS)


def make(**kwargs) -> tuple[SemanticChunker, TopicEmbedder]:
    emb = TopicEmbedder()
    kwargs.setdefault("window_size", 1)
    kwargs.setdefault("breakpoint_threshold", 0.5)
    return SemanticChunker(embedder=emb, **kwargs), emb


class TestSemanticChunker:

    def test_splits_on_topic_shift(self):
        chunker, _ = make()
        chunks = chunker.chunk(TWO_TOPICS)
        assert [c.text for c in chunks] == [" ".join(CATS), " ".join(CARS)]

    def test_single_batched_embedding_call(self):
        chunker, emb = make()
        chunker.chunk(TWO_TOPICS)
        assert len(emb.calls) == 1
        assert len(emb.calls[0]) == len(CATS + CARS)

    def test_zero_threshold_is_respected(self):
        # Previously `0.0 or default` replaced 0.0 with 0.85.
        chunker, _ = make(breakpoint_threshold=0.0)
        assert chunker.threshold == 0.0
        assert len(chunker.chunk(TWO_TOPICS)) == 1

    def test_metadata_is_accurate_and_has_no_none(self):
        chunker, _ = make()
        chunks = chunker.chunk(TWO_TOPICS)
        assert sum(c.metadata["sentence_count"] for c in chunks) == len(CATS + CARS)
        assert "boundary_similarity" not in chunks[0].metadata
        assert chunks[1].metadata["boundary_similarity"] == pytest.approx(0.0)
        for c in chunks:
            assert all(v is not None for v in c.metadata.values())

    def test_small_groups_are_merged(self):
        # One stray "car" sentence among cats must not become its own chunk.
        text = " ".join(CATS[:2] + [CARS[0]] + CATS[2:])
        chunker, _ = make(min_chunk_sentences=2)
        for c in chunker.chunk(text):
            assert c.metadata["sentence_count"] >= 2

    def test_max_chunk_tokens_enforced(self):
        chunker, _ = make(max_chunk_tokens=20)
        chunks = chunker.chunk(" ".join(CATS * 5))  # one topic, ~200 tokens
        assert len(chunks) > 1
        assert all(c.token_count <= 20 for c in chunks)

    def test_oversized_single_sentence_is_split(self):
        chunker, _ = make(max_chunk_tokens=20)
        long_sentence = "The cat " + "very " * 200 + "sleeps."
        chunks = chunker.chunk(long_sentence)
        assert all(c.token_count <= 20 for c in chunks)

    def test_paragraph_breaks_preserved(self):
        chunker, _ = make()
        text = " ".join(CATS[:2]) + "\n\n" + " ".join(CATS[2:])
        assert chunker.chunk(text)[0].text == text

    def test_small_document_skips_embedding(self):
        chunker, emb = make()
        chunks = chunker.chunk("Just one sentence here.")
        assert len(chunks) == 1
        assert emb.calls == []

    def test_empty_text_returns_empty(self):
        chunker, _ = make()
        assert chunker.chunk("   \n ") == []

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"breakpoint_threshold": 1.5},
            {"breakpoint_threshold": -0.1},
            {"window_size": 0},
            {"min_chunk_sentences": 0},
            {"max_chunk_tokens": 1},
        ],
    )
    def test_invalid_params_raise(self, kwargs):
        with pytest.raises(ValueError):
            make(**kwargs)

    def test_missing_api_key_raises_configuration_error(self, monkeypatch):
        monkeypatch.setattr(settings, "openai_api_key", None)
        with pytest.raises(ConfigurationError):
            SemanticChunker()


class TestSentenceSpans:

    def test_basic_split(self):
        text = "One here. Two here! Three here?"
        assert [text[s:e] for s, e in _sentence_spans(text)] == [
            "One here.", "Two here!", "Three here?",
        ]

    def test_does_not_split_lowercase_abbreviation(self):
        text = "Use a cache, e.g. redis. Then measure."
        assert len(_sentence_spans(text)) == 2
