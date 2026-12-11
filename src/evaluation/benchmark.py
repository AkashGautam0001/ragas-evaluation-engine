"""
────────────────────────────────────────────────────────────────
Benchmark all 3 chunking strategies on the same document + question set.

Outputs a comparison table so you can pick the best strategy for
your specific corpus — because the answer is ALWAYS "it depends."

Usage
-----
  python -m src.evaluation.benchmark \\
      --doc data/sample_docs/rag_overview.txt \\
      --output results/benchmark.csv
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

from src.configs.settings import ConfigurationError
from src.embeddings.openai_embedder import OpenAIEmbedder
from src.evaluation.ragas_evaluator import RAGASEvaluator, EvalReport, make_sample_dataset
from src.retrieval.ingestion import ingest_document
from src.retrieval.rag_pipeline import RAGPipeline
from src.vectorstore.chroma_store import ChromaVectorStore

logger = logging.getLogger(__name__)

# Windows consoles/pipes default to cp1252, which cannot encode the emoji
# and box-drawing characters in our output. Force UTF-8 so redirected
# output (CI logs, `> out.txt`) never crashes with UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")
console = Console()

STRATEGIES = ["fixed_size", "recursive", "semantic"]


def run_benchmark(
    doc_path: str | Path,
    output_csv: str = "benchmark_results.csv",
    custom_samples=None,
) -> pd.DataFrame:
    """
    Ingest *doc_path* with each strategy, evaluate with RAGAS,
    and return a DataFrame comparing all strategies.
    """
    doc_path = Path(doc_path)
    embedder = OpenAIEmbedder()
    samples = custom_samples or make_sample_dataset()
    reports: list[EvalReport] = []

    for strategy in STRATEGIES:
        console.rule(f"[bold cyan]Strategy: {strategy}[/bold cyan]")

        # Fresh collection per strategy to avoid cross-contamination
        collection_name = f"bench_{strategy}_{doc_path.stem}"
        store = ChromaVectorStore(
            collection_name=collection_name, embedding_model=embedder.model
        )
        store.reset()

        # Ingest
        stats = ingest_document(doc_path, strategy=strategy, store=store, embedder=embedder)
        console.print(
            f"  Chunks: {stats.num_chunks} | "
            f"Avg size: {stats.chunk_size_avg:.0f} tokens | "
            f"Time: {stats.elapsed_seconds:.1f}s"
        )

        # Evaluate
        pipeline = RAGPipeline(store=store, embedder=embedder)
        evaluator = RAGASEvaluator(pipeline=pipeline, strategy=strategy)
        report = evaluator.evaluate(samples)
        report.print_summary()
        reports.append(report)

    # ── build comparison table ────────────────────────────────
    rows = []
    all_metrics = sorted(reports[0].scores.keys())

    for report in reports:
        row = {"strategy": report.strategy}
        row.update(report.scores)
        rows.append(row)

    df = pd.DataFrame(rows).set_index("strategy")

    # Highlight best per metric
    console.rule("[bold yellow]FINAL COMPARISON[/bold yellow]")
    table = Table(title="Chunking Strategy Benchmark (RAGAS Scores)")
    table.add_column("Strategy", style="cyan")
    for m in all_metrics:
        table.add_column(m.replace("_", " ").title(), justify="right")

    for _, row_data in df.iterrows():
        strategy = row_data.name
        cells = []
        for m in all_metrics:
            val = row_data[m]
            best = df[m].max()
            color = "bold green" if val == best else "white"
            cells.append(f"[{color}]{val:.4f}[/{color}]")
        table.add_row(strategy, *cells)

    console.print(table)

    # Save
    df.to_csv(output_csv)
    console.print(f"\n[green]Results saved to {output_csv}[/green]")
    return df


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="Benchmark RAG chunking strategies")
    parser.add_argument("--doc",    required=True,                    help="Path to document")
    parser.add_argument("--output", default="benchmark_results.csv",  help="Output CSV path")
    args = parser.parse_args()

    try:
        run_benchmark(args.doc, args.output)
    except ConfigurationError as exc:
        console.print(f"[red]Configuration error:[/red] {exc}")
        sys.exit(2)