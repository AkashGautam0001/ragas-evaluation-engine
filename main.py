"""
────────────────────────────────────────────────────────────────
Complete demo: ingest → query → evaluate all 3 chunking strategies.

Run:
  python main.py

Or with a custom document:
  python main.py --doc my_paper.pdf --strategy recursive
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.progress import track

# ── make src importable from project root ─────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

# Windows consoles/pipes default to cp1252, which cannot encode the emoji
# and box-drawing characters in our output. Force UTF-8 so redirected
# output (CI logs, `> out.txt`) never crashes with UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from src.configs.settings import ConfigurationError, settings
from src.chunkers import FixedSizeChunker, RecursiveChunker, SemanticChunker
from src.embeddings.openai_embedder import OpenAIEmbedder
from src.retrieval.document_loader import DocumentLoader
from src.retrieval.ingestion import ingest_document
from src.retrieval.rag_pipeline import RAGPipeline
from src.vectorstore.chroma_store import ChromaVectorStore

console = Console()
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)


# ── demo queries ──────────────────────────────────────────────────
DEMO_QUESTIONS = [
    "What is Retrieval-Augmented Generation?",
    "What are the three chunking strategies described?",
    "How does semantic chunking differ from fixed-size chunking?",
    "What are the four RAGAS metrics and what does each measure?",
    "What are production best practices for RAG systems?",
]


def demo_single_strategy(strategy: str, doc_path: Path) -> None:
    """Full pipeline demo for one chunking strategy."""

    console.print(Panel(
        f"[bold cyan]RAG Demo — Strategy: {strategy.upper()}[/bold cyan]\n"
        f"Document: {doc_path.name}",
        border_style="cyan",
    ))

    # Setup
    embedder = OpenAIEmbedder()
    store = ChromaVectorStore(
        collection_name=f"demo_{strategy}", embedding_model=embedder.model
    )
    store.reset()   # fresh start

    # Ingest
    console.print("\n[yellow]📥 Ingesting document…[/yellow]")
    stats = ingest_document(doc_path, strategy=strategy, store=store, embedder=embedder)
    console.print(
        f"   ✅ [green]{stats.num_chunks} chunks[/green] | "
        f"avg {stats.chunk_size_avg:.0f} tokens | "
        f"{stats.elapsed_seconds:.1f}s | "
        f"{stats.tokens_embedded:,} embedding tokens"
    )

    # Query
    pipeline = RAGPipeline(store=store, embedder=embedder)
    console.print("\n[yellow]🔍 Running demo queries…[/yellow]")

    for q in DEMO_QUESTIONS:
        response = pipeline.query(q)
        console.print(f"\n  [bold]Q:[/bold] {q}")
        console.print(f"  [bold]A:[/bold] {response.answer}")
        console.print(
            f"  [dim]Sources: {response.sources} | "
            f"Chunks used: {len(response.retrieved_chunks)} | "
            f"Tokens: {response.total_tokens}[/dim]"
        )

    console.print(f"\n[green]✅ Strategy '{strategy}' demo complete.[/green]")
    console.print(f"[dim]Total embeddings tokens used: {embedder.total_tokens_used:,}[/dim]")


def demo_all_strategies(doc_path: Path) -> None:
    """Run all 3 strategies and show chunking comparison."""

    console.print(Panel(
        "[bold]🚀 RAG Engine from Scratch — All 3 Strategies[/bold]\n"
        "No LangChain. Raw embeddings + ChromaDB + RAGAS.",
        border_style="green",
    ))

    loader = DocumentLoader()
    text = loader.load(doc_path)

    console.print(f"\n[bold]Document:[/bold] {doc_path.name} ({len(text):,} chars)\n")

    # Show chunking comparison
    console.rule("[bold]Chunking Strategy Comparison[/bold]")

    strategies = {
        "fixed_size": FixedSizeChunker(),
        "recursive":  RecursiveChunker(),
    }
    # Semantic requires API — skip in offline mode
    try:
        strategies["semantic"] = SemanticChunker()
    except ConfigurationError:
        console.print("[yellow]⚠️  Semantic chunker skipped: OPENAI_API_KEY is not set[/yellow]")

    from rich.table import Table
    table = Table(title="Chunking Output Comparison")
    table.add_column("Strategy", style="cyan")
    table.add_column("# Chunks", justify="right")
    table.add_column("Avg Tokens", justify="right")
    table.add_column("Min Tokens", justify="right")
    table.add_column("Max Tokens", justify="right")
    table.add_column("Sample chunk (first 80 chars)")

    for name, chunker in strategies.items():
        try:
            chunks = chunker.chunk(text, source=doc_path.name)
            sizes = [c.token_count for c in chunks]
            avg = sum(sizes) / len(sizes) if sizes else 0
            table.add_row(
                name,
                str(len(chunks)),
                f"{avg:.0f}",
                str(min(sizes)),
                str(max(sizes)),
                repr(chunks[0].text[:80]),
            )
        except Exception as e:
            table.add_row(name, "ERROR", "-", "-", "-", str(e)[:60])

    console.print(table)
    console.print()

    console.print(
        "\n[dim]To run the full pipeline with queries, use:[/dim]\n"
        "  [bold]python main.py --strategy recursive[/bold]\n\n"
        "To run RAGAS benchmarks across all strategies:\n"
        "  [bold]python -m src.evaluation.benchmark --doc data/sample_docs/rag_overview.txt[/bold]"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG Engine Demo")
    parser.add_argument(
        "--doc",
        default="data/sample_docs/rag_overview.txt",
        help="Path to document to ingest",
    )
    parser.add_argument(
        "--strategy",
        choices=["fixed_size", "recursive", "semantic", "all"],
        default="all",
        help="Chunking strategy (default: all = comparison mode)",
    )
    args = parser.parse_args()

    doc_path = Path(args.doc)
    if not doc_path.exists():
        console.print(f"[red]Document not found: {doc_path}[/red]")
        sys.exit(1)

    try:
        if args.strategy == "all":
            demo_all_strategies(doc_path)
        else:
            demo_single_strategy(args.strategy, doc_path)
    except ConfigurationError as exc:
        console.print(f"[red]Configuration error:[/red] {exc}")
        sys.exit(2)