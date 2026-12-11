"""
────────────────────────────────────────────────────────────────
Benchmark all 3 chunking strategies on the same document + question set.

Outputs a comparison table so you can pick the best strategy for
your specific corpus — because the answer is ALWAYS "it depends."

Usage
-----
  python -m src.evaluation.benchmark \\
      --doc data/sample_docs/rag_overview.txt \\
      --dataset data/eval/rag_overview_qa.jsonl \\
      --output results/benchmark.csv

A strategy that fails (e.g. an API error during ingestion) is reported
and skipped; the remaining strategies are still benchmarked.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

from src.configs.settings import ConfigurationError
from src.embeddings.openai_embedder import OpenAIEmbedder
from src.evaluation.ragas_evaluator import (
    EvalReport,
    EvalSample,
    RAGASEvaluator,
    load_eval_dataset,
    make_sample_dataset,
)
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


def _benchmark_strategy(
    strategy: str,
    doc_path: Path,
    embedder: OpenAIEmbedder,
    samples: list[EvalSample],
) -> EvalReport:
    """Ingest with one strategy into a fresh collection, then evaluate."""
    store = ChromaVectorStore(
        collection_name=f"bench_{strategy}_{doc_path.stem}",
        embedding_model=embedder.model,
    )
    store.reset()  # fresh collection per strategy: no cross-contamination

    stats = ingest_document(doc_path, strategy=strategy, store=store, embedder=embedder)
    console.print(
        f"  Chunks: {stats.num_chunks} | "
        f"Avg size: {stats.chunk_size_avg:.0f} tokens | "
        f"Time: {stats.elapsed_seconds:.1f}s"
    )

    pipeline = RAGPipeline(store=store, embedder=embedder)
    report = RAGASEvaluator(pipeline=pipeline, strategy=strategy).evaluate(samples)
    report.print_summary()
    return report


def run_benchmark(
    doc_path: str | Path,
    output_csv: str | Path = "results/benchmark.csv",
    custom_samples: list[EvalSample] | None = None,
    strategies: list[str] | None = None,
) -> pd.DataFrame:
    """
    Ingest *doc_path* with each strategy, evaluate with RAGAS,
    and return a DataFrame comparing all strategies.

    Per-question results for each strategy are written next to
    *output_csv* as ``<stem>_<strategy>_samples.csv``.
    """
    doc_path = Path(doc_path)
    if not doc_path.exists():
        raise FileNotFoundError(f"Document not found: {doc_path}")
    strategies = list(strategies or STRATEGIES)
    unknown = sorted(set(strategies) - set(STRATEGIES))
    if unknown:
        raise ValueError(f"Unknown strategies {unknown}; choose from {STRATEGIES}")

    output_csv = Path(output_csv)
    embedder = OpenAIEmbedder()  # fails fast on a missing key, before any output
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    samples = make_sample_dataset() if custom_samples is None else custom_samples
    reports: list[EvalReport] = []
    failures: dict[str, str] = {}

    for strategy in strategies:
        console.rule(f"[bold cyan]Strategy: {strategy}[/bold cyan]")
        try:
            report = _benchmark_strategy(strategy, doc_path, embedder, samples)
        except ConfigurationError:
            raise  # same for every strategy: stop now
        except Exception as exc:
            logger.exception("Strategy %r failed", strategy)
            failures[strategy] = f"{type(exc).__name__}: {exc}"
            console.print(f"[red]✗ Strategy {strategy!r} failed: {failures[strategy]}[/red]")
            continue
        report.to_csv(output_csv.with_name(f"{output_csv.stem}_{strategy}_samples.csv"))
        reports.append(report)

    if not reports:
        raise RuntimeError(f"All strategies failed: {failures}")

    # ── build comparison table ────────────────────────────────
    all_metrics = sorted({m for r in reports for m in r.scores})
    df = pd.DataFrame(
        [{"strategy": r.strategy, **r.scores, "failed_samples": r.num_failed} for r in reports]
    ).set_index("strategy")

    console.rule("[bold yellow]FINAL COMPARISON[/bold yellow]")
    table = Table(title="Chunking Strategy Benchmark (RAGAS Scores)")
    table.add_column("Strategy", style="cyan")
    for m in all_metrics:
        table.add_column(m.replace("_", " ").title(), justify="right")

    for strategy, row in df.iterrows():
        cells = []
        for m in all_metrics:
            val = row.get(m, float("nan"))
            if val is None or math.isnan(val):
                cells.append("[red]n/a[/red]")
                continue
            color = "bold green" if val == df[m].max() else "white"  # max() skips NaN
            cells.append(f"[{color}]{val:.4f}[/{color}]")
        table.add_row(str(strategy), *cells)

    console.print(table)
    for strategy, err in failures.items():
        console.print(f"[red]Skipped {strategy}: {err}[/red]")

    df.to_csv(output_csv)
    console.print(f"\n[green]Results saved to {output_csv}[/green]")
    return df


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    )
    parser = argparse.ArgumentParser(description="Benchmark RAG chunking strategies with RAGAS")
    parser.add_argument("--doc", required=True, help="Path to the document to ingest")
    parser.add_argument(
        "--dataset",
        help="Evaluation questions (.json/.jsonl/.csv with question + ground_truth). "
             "Default: small built-in set",
    )
    parser.add_argument("--output", default="results/benchmark.csv", help="Output CSV path")
    parser.add_argument(
        "--strategies", nargs="+", choices=STRATEGIES, default=STRATEGIES,
        help="Strategies to compare (default: all)",
    )
    args = parser.parse_args(argv)

    try:
        samples = load_eval_dataset(args.dataset) if args.dataset else None
        run_benchmark(args.doc, args.output, custom_samples=samples, strategies=args.strategies)
    except ConfigurationError as exc:
        console.print(f"[red]Configuration error:[/red] {exc}")
        return 2
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
