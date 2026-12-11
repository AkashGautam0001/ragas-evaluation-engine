"""
────────────────────────────────────────────────────────────────
Ingestion orchestrator: load → chunk → embed → store.

Supports all three chunking strategies and any document format.

Usage
-----
  from src.retrieval.ingestion import ingest_document

  stats = ingest_document(
      path="docs/ai_paper.pdf",
      strategy="recursive",   # "fixed_size" | "recursive" | "semantic"
  )
  print(stats)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from tqdm import tqdm

from src.chunkers import FixedSizeChunker, RecursiveChunker, SemanticChunker, BaseChunker
from src.embeddings.openai_embedder import OpenAIEmbedder
from src.retrieval.document_loader import DocumentLoader
from src.vectorstore.chroma_store import ChromaVectorStore
from src.configs.settings import settings

logger = logging.getLogger(__name__)

ChunkStrategy = Literal["fixed_size", "recursive", "semantic"]


@dataclass
class IngestionStats:
    source: str
    strategy: str
    num_chunks: int
    tokens_embedded: int
    elapsed_seconds: float
    chunk_size_avg: float


def _get_chunker(strategy: ChunkStrategy, **kwargs) -> BaseChunker:
    if strategy == "fixed_size":
        return FixedSizeChunker(**kwargs)
    elif strategy == "recursive":
        return RecursiveChunker(**kwargs)
    elif strategy == "semantic":
        return SemanticChunker(**kwargs)
    else:
        raise ValueError(f"Unknown strategy: {strategy!r}")


def ingest_document(
    path: str | Path,
    strategy: ChunkStrategy = "recursive",
    store: ChromaVectorStore | None = None,
    embedder: OpenAIEmbedder | None = None,
    chunk_kwargs: dict | None = None,
) -> IngestionStats:
    """
    Full ingestion pipeline for a single document.

    Parameters
    ----------
    path          : Path to the document (PDF, TXT, DOCX, MD)
    strategy      : Chunking strategy to use
    store         : ChromaVectorStore (default collection if None)
    embedder      : OpenAIEmbedder (created fresh if None)
    chunk_kwargs  : Extra kwargs forwarded to the chunker constructor

    Re-ingesting the same file replaces its previous chunks for this
    strategy, so edited documents never leave stale chunks behind.

    Returns
    -------
    IngestionStats with timing, chunk count, token usage
    """
    path = Path(path)
    embedder = embedder or OpenAIEmbedder()
    store = store or ChromaVectorStore(embedding_model=embedder.model)
    chunk_kwargs = dict(chunk_kwargs or {})
    if strategy == "semantic":
        # Share the embedder: one cache, one token counter, one client.
        chunk_kwargs.setdefault("embedder", embedder)

    start = time.perf_counter()

    # 1. Load
    logger.info("Loading %s …", path.name)
    loader = DocumentLoader()
    text = loader.load(path)

    # 2. Chunk
    logger.info("Chunking with strategy=%r …", strategy)
    chunker = _get_chunker(strategy, **chunk_kwargs)
    chunks = chunker.chunk(text, source=path.name)
    logger.info("Produced %d chunks", len(chunks))

    if not chunks:
        raise RuntimeError(f"No chunks produced from {path.name}. Check the file contents.")

    # 3. Embed + store (with a progress bar for large docs)
    tokens_before = embedder.total_tokens_used
    batch_size = 64

    # Drop chunks from any previous ingestion of this file + strategy first,
    # then upsert batch by batch (deleting per batch would wipe earlier ones).
    removed = store.delete_by_source(path.name, strategy=chunker.name)
    if removed:
        logger.info("Replaced %d previously stored chunks for %s", removed, path.name)

    with tqdm(total=len(chunks), desc=f"Embedding [{strategy}]", unit="chunk") as pbar:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            store.add_chunks(batch, embedder, batch_size=len(batch))
            pbar.update(len(batch))

    elapsed = time.perf_counter() - start
    tokens_used = embedder.total_tokens_used - tokens_before
    avg_size = sum(c.token_count for c in chunks) / len(chunks)

    stats = IngestionStats(
        source=path.name,
        strategy=strategy,
        num_chunks=len(chunks),
        tokens_embedded=tokens_used,
        elapsed_seconds=round(elapsed, 2),
        chunk_size_avg=round(avg_size, 1),
    )
    logger.info("Ingestion complete: %s", stats)
    return stats


def ingest_all_strategies(
    path: str | Path,
    embedder: OpenAIEmbedder | None = None,
    collection_prefix: str | None = None,
    persist_dir: str | None = None,
) -> dict[ChunkStrategy, IngestionStats]:
    """
    Ingest the same document with all 3 strategies side-by-side.
    Useful for benchmarking with RAGAS.

    Each strategy gets its own collection (``<prefix>_<strategy>``) so that
    retrieval for one strategy can never return another strategy's chunks.
    """
    embedder = embedder or OpenAIEmbedder()
    prefix = collection_prefix or settings.chroma_collection_name
    results: dict[ChunkStrategy, IngestionStats] = {}
    for strategy in ("fixed_size", "recursive", "semantic"):
        store = ChromaVectorStore(
            persist_dir=persist_dir,
            collection_name=f"{prefix}_{strategy}",
            embedding_model=embedder.model,
        )
        results[strategy] = ingest_document(
            path, strategy=strategy, store=store, embedder=embedder
        )
    return results
