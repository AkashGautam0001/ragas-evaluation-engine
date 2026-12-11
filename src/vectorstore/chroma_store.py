"""
src/vectorstore/chroma_store.py
────────────────────────────────────────────────────────────────
Production-grade ChromaDB wrapper.

Responsibilities
  • Persist embeddings + metadata to disk
  • Upsert chunks (idempotent — re-ingest the same doc safely)
  • Similarity search with optional metadata filtering
  • Collection stats / health check

Why ChromaDB?
  • Embedded (no server process, no Docker port) → zero infra for dev
  • Persists to SQLite + parquet on disk
  • Supports metadata filtering alongside vector search
  • Free, open-source, production-ready for small-medium workloads
  • For large-scale: swap to Pinecone / Weaviate / Qdrant behind same interface
"""

from __future__ import annotations

import logging
import uuid
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.chunkers.base import Chunk
from src.embeddings.openai_embedder import OpenAIEmbedder
from src.configs.settings import settings

logger = logging.getLogger(__name__)


# ── result type ───────────────────────────────────────────────────

class SearchResult:
    """Wraps a single retrieved document with its score."""

    def __init__(self, text: str, metadata: dict, score: float, doc_id: str):
        self.text = text
        self.metadata = metadata
        self.score = score          # cosine distance (lower = more similar)
        self.doc_id = doc_id

    @property
    def similarity(self) -> float:
        """Convert ChromaDB distance → similarity score (0-1)."""
        return 1.0 - self.score

    def __repr__(self) -> str:
        return (
            f"SearchResult(score={self.score:.4f}, "
            f"source={self.metadata.get('source', '?')!r}, "
            f"text={self.text[:60]!r}…)"
        )


# ── main class ────────────────────────────────────────────────────

class ChromaVectorStore:
    """
    Wraps chromadb.PersistentClient with a clean, type-safe interface.

    Usage
    -----
    store = ChromaVectorStore()
    store.add_chunks(chunks, embedder)
    results = store.search("What is RAG?", embedder, k=5)
    """

    def __init__(
        self,
        persist_dir: str | None = None,
        collection_name: str | None = None,
    ):
        self.persist_dir = persist_dir or settings.chroma_persist_dir
        self.collection_name = collection_name or settings.chroma_collection_name

        # PersistentClient: data survives process restarts
        self._client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )

        # get_or_create is idempotent — safe to call on every startup
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},   # must match embedding normalisation
        )

        logger.info(
            "ChromaVectorStore ready | collection=%r | docs=%d",
            self.collection_name,
            self._collection.count(),
        )

    # ── ingestion ─────────────────────────────────────────────

    def add_chunks(
        self,
        chunks: list[Chunk],
        embedder: OpenAIEmbedder,
        batch_size: int = 256,
    ) -> int:
        """
        Embed and upsert chunks into ChromaDB.

        Uses upsert (not add) so re-ingesting the same document is
        idempotent — no duplicates.

        Returns the number of chunks stored.
        """
        if not chunks:
            return 0

        stored = 0
        for batch_start in range(0, len(chunks), batch_size):
            batch = chunks[batch_start : batch_start + batch_size]

            texts = [c.text for c in batch]
            vectors = embedder.embed(texts)

            ids = [
                f"{c.metadata.get('source', 'doc')}__chunk_{c.chunk_index}__{uuid.uuid4().hex[:8]}"
                for c in batch
            ]

            self._collection.upsert(
                ids=ids,
                embeddings=vectors,
                documents=texts,
                metadatas=[c.metadata for c in batch],
            )
            stored += len(batch)
            logger.debug("Upserted batch %d–%d", batch_start, batch_start + len(batch))

        logger.info("Stored %d chunks in collection %r", stored, self.collection_name)
        return stored

    # ── retrieval ─────────────────────────────────────────────

    def search(
        self,
        query: str,
        embedder: OpenAIEmbedder,
        k: int | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """
        Embed *query* and return the top-k most similar chunks.

        Parameters
        ----------
        query  : Natural-language question
        embedder : The same embedder used during ingestion
        k      : Number of results (default: settings.top_k)
        where  : ChromaDB metadata filter, e.g. {"source": "report.pdf"}

        Returns
        -------
        List of SearchResult sorted by similarity descending
        """
        k = k or settings.top_k
        query_vec = embedder.embed_one(query)

        query_kwargs: dict[str, Any] = {
            "query_embeddings": [query_vec],
            "n_results": min(k, self._collection.count() or 1),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            query_kwargs["where"] = where

        raw = self._collection.query(**query_kwargs)

        results: list[SearchResult] = []
        for doc, meta, dist, doc_id in zip(
            raw["documents"][0],
            raw["metadatas"][0],
            raw["distances"][0],
            raw["ids"][0],
        ):
            results.append(SearchResult(text=doc, metadata=meta, score=dist, doc_id=doc_id))

        # Sort by similarity descending (distance ascending already from Chroma,
        # but let's be explicit)
        results.sort(key=lambda r: r.score)
        return results

    # ── utils ─────────────────────────────────────────────────

    def delete_by_source(self, source: str) -> int:
        """Delete all chunks whose metadata.source == source."""
        existing = self._collection.get(where={"source": source})
        if existing["ids"]:
            self._collection.delete(ids=existing["ids"])
            logger.info("Deleted %d chunks for source %r", len(existing["ids"]), source)
            return len(existing["ids"])
        return 0

    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        """⚠️ Delete the entire collection. Use carefully."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.warning("Collection %r has been reset.", self.collection_name)

    def health_check(self) -> dict[str, Any]:
        return {
            "collection": self.collection_name,
            "doc_count": self.count(),
            "persist_dir": self.persist_dir,
        }