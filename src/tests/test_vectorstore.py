"""
Tests for ChromaVectorStore and the ingestion pipeline.

Uses a real on-disk Chroma database in a temporary directory and a
deterministic fake embedder, so no network or API key is needed.
"""

import hashlib

import pytest

from src.chunkers.base import Chunk
from src.retrieval.ingestion import ingest_all_strategies, ingest_document
from src.vectorstore.chroma_store import (
    ChromaVectorStore,
    chunk_id,
    make_collection_name,
)


class FakeEmbedder:
    """Hash-based 8-dim vectors: identical text → identical vector."""

    def __init__(self, model: str = "text-embedding-3-small"):
        self.model = model
        self.total_tokens_used = 0

    def embed(self, texts):
        out = []
        for t in texts:
            self.total_tokens_used += len(t.split())
            digest = hashlib.sha256(t.encode()).digest()
            out.append([b / 255 + 0.01 for b in digest[:8]])
        return out

    def embed_one(self, text):
        return self.embed([text])[0]


def chunks_for(source: str, texts: list[str], strategy: str = "recursive") -> list[Chunk]:
    return [
        Chunk(text=t, metadata={"source": source, "strategy": strategy}, chunk_index=i)
        for i, t in enumerate(texts)
    ]


@pytest.fixture
def store(tmp_path):
    return ChromaVectorStore(persist_dir=str(tmp_path / "db"), collection_name="test_store")


@pytest.fixture
def embedder():
    return FakeEmbedder()


class TestCollectionName:

    @pytest.mark.parametrize(
        "parts",
        [("bench", "recursive", "My Report (v2)"), ("x",), ("",), ("a" * 300,), ("..weird..",)],
    )
    def test_always_valid(self, parts):
        name = make_collection_name(*parts)
        assert 3 <= len(name) <= 63
        assert name[0].isalnum() and name[-1].isalnum()
        assert all(ch.isalnum() or ch in "._-" for ch in name)

    def test_long_names_stay_unique(self):
        assert make_collection_name("a" * 100 + "1") != make_collection_name("a" * 100 + "2")

    def test_store_accepts_file_name_with_spaces(self, tmp_path):
        s = ChromaVectorStore(persist_dir=str(tmp_path), collection_name="bench_recursive_My Report")
        assert s.count() == 0


class TestChunkIds:

    def test_deterministic(self):
        a = chunks_for("doc.txt", ["hello"])[0]
        b = chunks_for("doc.txt", ["hello"])[0]
        assert chunk_id(a) == chunk_id(b)

    def test_differs_by_source_strategy_and_text(self):
        base = chunk_id(chunks_for("a.txt", ["hello"])[0])
        assert base != chunk_id(chunks_for("b.txt", ["hello"])[0])
        assert base != chunk_id(chunks_for("a.txt", ["hello"], strategy="semantic")[0])
        assert base != chunk_id(chunks_for("a.txt", ["hello!"])[0])


class TestStore:

    def test_re_adding_same_chunks_does_not_duplicate(self, store, embedder):
        chunks = chunks_for("doc.txt", ["alpha text", "beta text", "gamma text"])
        store.add_chunks(chunks, embedder)
        store.add_chunks(chunks, embedder)
        assert store.count() == 3

    def test_replace_source_removes_stale_chunks(self, store, embedder):
        store.add_chunks(chunks_for("doc.txt", ["old one", "old two", "old three"]), embedder)
        store.replace_source(chunks_for("doc.txt", ["new one"]), embedder)
        assert store.count() == 1

    def test_replace_source_keeps_other_sources_and_strategies(self, store, embedder):
        store.add_chunks(chunks_for("other.txt", ["keep me"]), embedder)
        store.add_chunks(chunks_for("doc.txt", ["semantic chunk"], strategy="semantic"), embedder)
        store.add_chunks(chunks_for("doc.txt", ["old"]), embedder)
        store.replace_source(chunks_for("doc.txt", ["new"]), embedder)
        assert store.count() == 3

    def test_duplicate_chunks_in_one_call_are_deduplicated(self, store, embedder):
        c = chunks_for("doc.txt", ["same"])[0]
        assert store.add_chunks([c, c], embedder) == 1

    def test_metadata_is_sanitised(self, store, embedder):
        chunk = Chunk(
            text="hello", metadata={"source": "d.txt", "nested": {"a": 1}, "none": None}
        )
        empty_meta = Chunk(text="no metadata at all", metadata={})
        store.add_chunks([chunk, empty_meta], embedder)
        results = store.search("hello", embedder, k=5)
        meta = next(r.metadata for r in results if r.text == "hello")
        assert meta["nested"] == '{"a": 1}'
        assert "none" not in meta

    def test_search_returns_exact_match_first(self, store, embedder):
        store.add_chunks(chunks_for("doc.txt", ["alpha", "beta", "gamma"]), embedder)
        results = store.search("beta", embedder, k=3)
        assert results[0].text == "beta"
        assert results[0].similarity == pytest.approx(1.0, abs=1e-5)

    def test_search_empty_store_skips_embedding(self, store, embedder):
        assert store.search("anything", embedder) == []
        assert embedder.total_tokens_used == 0

    def test_search_with_where_filter(self, store, embedder):
        store.add_chunks(chunks_for("a.txt", ["from a"]), embedder)
        store.add_chunks(chunks_for("b.txt", ["from b"]), embedder)
        results = store.search("from a", embedder, k=5, where={"source": "b.txt"})
        assert [r.text for r in results] == ["from b"]

    def test_invalid_k_raises(self, store, embedder):
        with pytest.raises(ValueError):
            store.search("q", embedder, k=0)

    def test_reset_empties_collection(self, store, embedder):
        store.add_chunks(chunks_for("doc.txt", ["x1", "x2"]), embedder)
        store.reset()
        assert store.count() == 0


class TestEmbeddingModelGuard:

    def test_reopening_with_other_model_raises(self, tmp_path):
        ChromaVectorStore(persist_dir=str(tmp_path), collection_name="guarded")
        with pytest.raises(ValueError, match="not comparable"):
            ChromaVectorStore(
                persist_dir=str(tmp_path),
                collection_name="guarded",
                embedding_model="text-embedding-3-large",
            )

    def test_mismatched_embedder_raises(self, store):
        with pytest.raises(ValueError, match="Embedder uses"):
            store.add_chunks(
                chunks_for("d.txt", ["x"]), FakeEmbedder(model="text-embedding-3-large")
            )


class TestIngestion:

    def test_reingesting_does_not_duplicate(self, tmp_path, store, embedder):
        doc = tmp_path / "doc.txt"
        doc.write_text("Para one is here.\n\nPara two is here.", encoding="utf-8")
        first = ingest_document(doc, strategy="recursive", store=store, embedder=embedder)
        ingest_document(doc, strategy="recursive", store=store, embedder=embedder)
        assert store.count() == first.num_chunks

    def test_reingesting_edited_doc_drops_stale_chunks(self, tmp_path, store, embedder):
        doc = tmp_path / "doc.txt"
        doc.write_text("word " * 2000, encoding="utf-8")
        ingest_document(doc, strategy="fixed_size", store=store, embedder=embedder,
                        chunk_kwargs={"chunk_size": 100, "chunk_overlap": 0})
        doc.write_text("Now a short document.", encoding="utf-8")
        stats = ingest_document(doc, strategy="fixed_size", store=store, embedder=embedder,
                                chunk_kwargs={"chunk_size": 100, "chunk_overlap": 0})
        assert stats.num_chunks == 1
        assert store.count() == 1

    def test_all_strategies_use_separate_collections(self, tmp_path, embedder):
        doc = tmp_path / "doc.txt"
        doc.write_text(" ".join(f"Sentence {i} is here." for i in range(40)), encoding="utf-8")
        db = str(tmp_path / "db")
        results = ingest_all_strategies(doc, embedder=embedder, collection_prefix="t", persist_dir=db)
        assert set(results) == {"fixed_size", "recursive", "semantic"}
        for strategy, stats in results.items():
            s = ChromaVectorStore(persist_dir=db, collection_name=f"t_{strategy}")
            assert s.count() == stats.num_chunks
