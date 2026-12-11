"""
────────────────────────────────────────────────────────────────
Production-grade ChromaDB wrapper.

Responsibilities
  • Persist embeddings + metadata to disk
  • Upsert chunks with deterministic IDs (re-ingesting a doc never duplicates)
  • Similarity search with optional metadata filtering
  • Collection stats / health check
  • Guard against mixing embedding models in one collection

Why ChromaDB?
  • Embedded (no server process, no Docker port) → zero infra for dev
  • Persists to SQLite + parquet on disk
  • Supports metadata filtering alongside vector search
  • Free, open-source, production-ready for small-medium workloads
  • For large-scale: swap to Pinecone / Weaviate / Qdrant behind same interface
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Sequence
from typing import Any, Protocol

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.chunkers.base import Chunk
from src.configs.settings import settings

logger = logging.getLogger(__name__)

_MODEL_KEY = "embedding_model"
_NAME_MAX = 63


class Embedder(Protocol):
    """What the store needs from an embedder (OpenAIEmbedder satisfies it)."""

    model: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_one(self, text: str) -> list[float]: ...


# ── helpers ───────────────────────────────────────────────────────

def make_collection_name(*parts: str) -> str:
    """
    Build a valid Chroma collection name from arbitrary parts.

    Chroma requires 3-512 chars from [a-zA-Z0-9._-], starting and ending
    with an alphanumeric. File names like "My Report (v2).pdf" break that,
    so invalid characters are replaced and long names are shortened with
    a hash suffix to stay unique.
    """
    raw = "_".join(p for p in parts if p)
    name = re.sub(r"[^a-zA-Z0-9._-]+", "_", raw).strip("._-").lower()
    name = re.sub(r"_+", "_", name)
    if len(name) > _NAME_MAX:
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
        name = f"{name[:_NAME_MAX - 9].rstrip('._-')}_{digest}"
    if len(name) < 3:
        name = f"col_{name or 'default'}"
    return name


def chunk_id(chunk: Chunk) -> str:
    """
    Deterministic ID: same source + strategy + position + text → same ID.

    Re-ingesting an unchanged document therefore overwrites its chunks
    instead of adding duplicates (the old uuid4-based IDs never matched).
    """
    source = str(chunk.metadata.get("source", "doc"))
    strategy = str(chunk.metadata.get("strategy", "unknown"))
    digest = hashlib.sha256(
        "\x1f".join([source, strategy, str(chunk.chunk_index), chunk.text]).encode("utf-8")
    ).hexdigest()[:24]
    return f"{strategy}-{chunk.chunk_index:06d}-{digest}"


def _sanitize_metadata(chunk: Chunk) -> dict[str, Any]:
    """
    Make metadata acceptable to Chroma: scalar values only (nested dicts
    are JSON-encoded), None dropped, and never an empty dict.
    """
    clean: dict[str, Any] = {}
    for key, value in chunk.metadata.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            clean[key] = value
        else:
            clean[key] = json.dumps(value, default=str)
    clean.setdefault("source", "unknown")
    clean["chunk_index"] = chunk.chunk_index
    clean["token_count"] = chunk.token_count
    return clean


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
        """Convert ChromaDB cosine distance → similarity score."""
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

    Parameters
    ----------
    persist_dir     : Directory for the on-disk database
    collection_name : Any string; it is sanitised into a valid Chroma name
    embedding_model : Model whose vectors this collection holds. Recorded on
                      creation; opening the collection with a different
                      model raises instead of failing later with a
                      dimension-mismatch error.
    """

    def __init__(
        self,
        persist_dir: str | None = None,
        collection_name: str | None = None,
        embedding_model: str | None = None,
    ):
        self.persist_dir = persist_dir or settings.chroma_persist_dir
        self.collection_name = make_collection_name(
            collection_name or settings.chroma_collection_name
        )
        self.embedding_model = embedding_model or settings.embedding_model

        # PersistentClient: data survives process restarts
        self._client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self._collection = self._open_collection()

        logger.info(
            "ChromaVectorStore ready | collection=%r | model=%s | docs=%d",
            self.collection_name,
            self.embedding_model,
            self._collection.count(),
        )

    def _open_collection(self):
        collection = self._client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine", _MODEL_KEY: self.embedding_model},
        )
        stored_model = (collection.metadata or {}).get(_MODEL_KEY)
        if stored_model and stored_model != self.embedding_model:
            raise ValueError(
                f"Collection {self.collection_name!r} holds vectors from "
                f"{stored_model!r} but {self.embedding_model!r} was requested. "
                "Vectors from different models are not comparable: use a new "
                "collection name or reset() this one and re-ingest."
            )
        return collection

    def _check_embedder(self, embedder: Embedder) -> None:
        model = getattr(embedder, "model", None)
        if model and model != self.embedding_model:
            raise ValueError(
                f"Embedder uses {model!r} but collection {self.collection_name!r} "
                f"stores {self.embedding_model!r} vectors."
            )

    # ── ingestion ─────────────────────────────────────────────

    def add_chunks(
        self,
        chunks: list[Chunk],
        embedder: Embedder,
        batch_size: int = 256,
    ) -> int:
        """
        Embed and upsert chunks into ChromaDB.

        IDs are deterministic (see `chunk_id`), so re-adding the same
        chunks overwrites them instead of creating duplicates.

        Returns the number of chunks stored.
        """
        if not chunks:
            return 0
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1 (got {batch_size})")
        self._check_embedder(embedder)

        # Same ID twice in one upsert is rejected by Chroma: keep the last.
        unique = list({chunk_id(c): c for c in chunks}.items())
        if len(unique) < len(chunks):
            logger.warning("Dropped %d duplicate chunk(s)", len(chunks) - len(unique))

        stored = 0
        for batch_start in range(0, len(unique), batch_size):
            batch = unique[batch_start: batch_start + batch_size]
            ids = [cid for cid, _ in batch]
            texts = [c.text for _, c in batch]

            self._collection.upsert(
                ids=ids,
                embeddings=embedder.embed(texts),
                documents=texts,
                metadatas=[_sanitize_metadata(c) for _, c in batch],
            )
            stored += len(batch)
            logger.debug("Upserted batch %d–%d", batch_start, batch_start + len(batch))

        logger.info("Stored %d chunks in collection %r", stored, self.collection_name)
        return stored

    def replace_source(self, chunks: list[Chunk], embedder: Embedder, batch_size: int = 256) -> int:
        """
        Make the store hold exactly *chunks* for their source(s): removes
        chunks left over from a previous, different version of the document,
        then upserts the new ones.
        """
        self._check_embedder(embedder)
        pairs = {
            (str(c.metadata.get("source", "unknown")), c.metadata.get("strategy"))
            for c in chunks
        }
        for source, strategy in pairs:
            self.delete_by_source(source, strategy=strategy)
        return self.add_chunks(chunks, embedder, batch_size=batch_size)

    # ── retrieval ─────────────────────────────────────────────

    def search(
        self,
        query: str,
        embedder: Embedder,
        k: int | None = None,
        where: dict[str, Any] | None = None,
    ) -> list[SearchResult]:
        """
        Embed *query* and return the top-k most similar chunks.

        Parameters
        ----------
        query    : Natural-language question
        embedder : The same embedder used during ingestion
        k        : Number of results (default: settings.top_k)
        where    : ChromaDB metadata filter, e.g. {"source": "report.pdf"}

        Returns
        -------
        List of SearchResult sorted by similarity descending
        """
        k = settings.top_k if k is None else k
        if k < 1:
            raise ValueError(f"k must be >= 1 (got {k})")
        self._check_embedder(embedder)

        total = self._collection.count()
        if total == 0:
            return []  # don't pay for a query embedding on an empty store

        query_kwargs: dict[str, Any] = {
            "query_embeddings": [embedder.embed_one(query)],
            "n_results": min(k, total),
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            query_kwargs["where"] = where

        raw = self._collection.query(**query_kwargs)

        results = [
            SearchResult(text=doc, metadata=meta or {}, score=dist, doc_id=doc_id)
            for doc, meta, dist, doc_id in zip(
                raw["documents"][0],
                raw["metadatas"][0],
                raw["distances"][0],
                raw["ids"][0],
                strict=True,
            )
        ]
        results.sort(key=lambda r: r.score)  # Chroma already does; be explicit
        return results

    # ── utils ─────────────────────────────────────────────────

    def delete_by_source(self, source: str, strategy: str | None = None) -> int:
        """Delete all chunks from *source* (optionally only for one strategy)."""
        where: dict[str, Any] = {"source": source}
        if strategy:
            where = {"$and": [{"source": source}, {"strategy": strategy}]}
        existing = self._collection.get(where=where, include=[])
        if existing["ids"]:
            self._collection.delete(ids=existing["ids"])
            logger.info("Deleted %d chunks for source %r", len(existing["ids"]), source)
        return len(existing["ids"])

    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        """⚠️ Delete every chunk in this collection. Use carefully."""
        self._client.delete_collection(self.collection_name)
        self._collection = self._open_collection()
        logger.warning("Collection %r has been reset.", self.collection_name)

    def health_check(self) -> dict[str, Any]:
        return {
            "collection": self.collection_name,
            "embedding_model": self.embedding_model,
            "doc_count": self.count(),
            "persist_dir": self.persist_dir,
        }
