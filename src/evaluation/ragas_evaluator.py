"""
────────────────────────────────────────────────────────────────
RAGAS evaluation harness.

What is RAGAS?
──────────────
RAGAS (Retrieval Augmented Generation Assessment) evaluates your
RAG pipeline along 4 core axes using an LLM-as-judge approach.
Faithfulness and answer relevancy need no labels; context precision
and context recall compare against a reference (ground-truth) answer.

The 4 Core Metrics
──────────────────
1. Faithfulness (0-1)
   Does every claim in the answer appear in the retrieved context?
   → Detects hallucination.
   Formula: # claims in answer that are in context / # total claims

2. Answer Relevancy (0-1)
   Is the answer relevant to the question?
   → Detects off-topic or overly verbose answers.
   Formula: cosine-sim(question, generated_questions_from_answer)

3. Context Precision (0-1)
   Of the retrieved chunks, what fraction was actually useful?
   → Tells you if retrieval is bringing in noise.
   Formula: # relevant chunks / # total retrieved chunks

4. Context Recall (0-1)
   Does the retrieved context cover all the information in the
   ground-truth answer?
   → Tells you if retrieval is missing key information.
   Formula: # GT sentences supported by context / # GT sentences

Perfect pipeline = all 4 scores close to 1.0.

Usage
-----
  evaluator = RAGASEvaluator(pipeline)
  report    = evaluator.evaluate(load_eval_dataset("data/eval/rag_overview_qa.jsonl"))
  report.print_summary()
  report.to_csv("results/samples.csv")

Robustness
  • A failing pipeline call or metric affects only that sample/metric:
    its score is NaN and the error is kept in the report.
  • Judge calls run concurrently, bounded by `max_concurrency`.
  • Input samples are never mutated, so one dataset can be reused
    across strategies.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import math
from collections.abc import Callable, Coroutine, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import pandas as pd

from src.configs.settings import settings

logger = logging.getLogger(__name__)

T = TypeVar("T")

# metric name → the inputs its `ascore` takes
METRIC_INPUTS: dict[str, tuple[str, ...]] = {
    "faithfulness": ("user_input", "response", "retrieved_contexts"),
    "answer_relevancy": ("user_input", "response"),
    "context_precision": ("user_input", "reference", "retrieved_contexts"),
    "context_recall": ("user_input", "retrieved_contexts", "reference"),
}
DEFAULT_METRICS: tuple[str, ...] = tuple(METRIC_INPUTS)


# ── data types ────────────────────────────────────────────────────

@dataclass
class EvalSample:
    """One Q&A pair for evaluation."""
    question: str
    ground_truth: str             # reference answer for context precision/recall
    contexts: list[str] = field(default_factory=list)   # filled at eval time
    answer: str = ""              # filled at eval time


@dataclass
class EvalReport:
    """Aggregated + per-sample RAGAS results."""
    strategy: str
    scores: dict[str, float]       # metric → mean score (NaN if nothing scored)
    per_sample: list[dict]         # one row per question: answer, scores, errors
    num_samples: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def num_failed(self) -> int:
        return sum(1 for row in self.per_sample if row.get("errors"))

    def print_summary(self) -> None:
        from rich.console import Console
        from rich.table import Table

        console = Console()
        table = Table(title=f"RAGAS Report — Strategy: {self.strategy!r}")
        table.add_column("Metric", style="cyan")
        table.add_column("Score", style="green")
        table.add_column("Interpretation")

        interpretations = {
            "faithfulness":      "Hallucination resistance (higher = less hallucination)",
            "answer_relevancy":  "Answer stays on-topic",
            "context_precision": "Retrieval signal-to-noise ratio",
            "context_recall":    "Retrieval coverage of ground truth",
        }

        for metric, score in sorted(self.scores.items()):
            interp = interpretations.get(metric, "")
            if math.isnan(score):
                table.add_row(metric, "[red]n/a[/red]", interp)
                continue
            color = "green" if score >= 0.7 else ("yellow" if score >= 0.5 else "red")
            table.add_row(metric, f"[{color}]{score:.4f}[/{color}]", interp)

        console.print(table)
        if self.num_failed:
            console.print(
                f"[yellow]⚠️  {self.num_failed}/{self.num_samples} samples had errors "
                "(see the 'errors' column in the CSV)[/yellow]"
            )

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.per_sample)

    def to_csv(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.to_dataframe().to_csv(path, index=False)
        logger.info("Saved eval results to %s", path)


# ── helpers ───────────────────────────────────────────────────────

def _run_coroutine(factory: Callable[[], Coroutine[Any, Any, T]]) -> T:
    """
    Run a coroutine from sync code, even if an event loop is already
    running (e.g. inside Jupyter), by using a worker thread in that case.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(factory())
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(lambda: asyncio.run(factory())).result()


def _mean(values: list[float]) -> float:
    real = [v for v in values if not math.isnan(v)]
    return sum(real) / len(real) if real else float("nan")


# ── evaluator ─────────────────────────────────────────────────────

class RAGASEvaluator:
    """
    Runs the RAG pipeline on a question set and scores it with RAGAS.

    Parameters
    ----------
    pipeline        : RAGPipeline — generates answers + retrieves context
    strategy        : Label for the current chunking strategy (for reports)
    judge_model     : LLM used as the RAGAS judge (default: settings.chat_model)
    max_concurrency : Max judge requests in flight at once
    """

    def __init__(
        self,
        pipeline,
        strategy: str = "unknown",
        judge_model: str | None = None,
        max_concurrency: int = 4,
    ):
        if max_concurrency < 1:
            raise ValueError(f"max_concurrency must be >= 1 (got {max_concurrency})")
        self.pipeline = pipeline
        self.strategy = strategy
        self.judge_model = judge_model or settings.chat_model
        self.max_concurrency = max_concurrency

    # ── metric construction (overridable in tests) ────────────

    def _build_metrics(self, names: list[str]) -> dict[str, Any]:
        try:
            from ragas.embeddings import OpenAIEmbeddings
            from ragas.llms import llm_factory
            from ragas.metrics.collections import (
                AnswerRelevancy,
                ContextPrecision,
                ContextRecall,
                Faithfulness,
            )
        except ImportError as exc:  # keep the real cause visible
            raise ImportError(
                f"Could not import RAGAS ({exc}). Install the pinned versions: "
                "pip install -r requirements.txt"
            ) from exc

        from src.openai_client import make_async_openai_client

        client = make_async_openai_client()
        llm = llm_factory(self.judge_model, client=client)
        builders: dict[str, Callable[[], Any]] = {
            "faithfulness": lambda: Faithfulness(llm=llm),
            "answer_relevancy": lambda: AnswerRelevancy(
                llm=llm, embeddings=OpenAIEmbeddings(client=client, model=settings.embedding_model)
            ),
            "context_precision": lambda: ContextPrecision(llm=llm),
            "context_recall": lambda: ContextRecall(llm=llm),
        }
        return {name: builders[name]() for name in names}

    # ── steps ─────────────────────────────────────────────────

    def _run_pipeline(self, samples: list[EvalSample]) -> list[tuple[EvalSample, str | None]]:
        """Answer every question. Returns (filled copy, error) per sample."""
        out: list[tuple[EvalSample, str | None]] = []
        for i, sample in enumerate(samples, 1):
            filled = EvalSample(question=sample.question, ground_truth=sample.ground_truth)
            try:
                response = self.pipeline.query(sample.question)
                filled.answer = response.answer
                filled.contexts = [r.text for r in response.retrieved_chunks]
                out.append((filled, None))
            except Exception as exc:
                logger.warning("Pipeline failed on sample %d (%r): %s", i, sample.question, exc)
                out.append((filled, f"pipeline: {type(exc).__name__}: {exc}"))
        return out

    async def _score_all(
        self,
        metrics: Mapping[str, Any],
        samples: list[EvalSample],
    ) -> list[dict[str, float | str]]:
        """Score every (sample, metric) pair; failures become NaN + error text."""
        semaphore = asyncio.Semaphore(self.max_concurrency)

        async def score(sample: EvalSample, name: str, metric: Any) -> float | str:
            if not sample.contexts and "retrieved_contexts" in METRIC_INPUTS[name]:
                return "no contexts retrieved"
            fields = {
                "user_input": sample.question,
                "response": sample.answer,
                "retrieved_contexts": sample.contexts,
                "reference": sample.ground_truth,
            }
            kwargs = {k: fields[k] for k in METRIC_INPUTS[name]}
            async with semaphore:
                try:
                    result = await metric.ascore(**kwargs)
                    return float(getattr(result, "value", result))
                except Exception as exc:
                    logger.warning("Metric %s failed for %r: %s", name, sample.question, exc)
                    return f"{type(exc).__name__}: {exc}"

        tasks = [
            asyncio.gather(*(score(s, name, m) for name, m in metrics.items()))
            for s in samples
        ]
        rows = await asyncio.gather(*tasks)
        return [dict(zip(metrics, row, strict=True)) for row in rows]

    # ── public ────────────────────────────────────────────────

    def evaluate(
        self,
        samples: list[EvalSample],
        metrics: list[str] | None = None,
    ) -> EvalReport:
        """
        Run the pipeline on *samples* and score them with RAGAS.

        Parameters
        ----------
        samples : (question, ground_truth) pairs; not modified
        metrics : Metric names (default: all four core metrics)

        Raises
        ------
        ValueError : empty sample list or unknown metric name
        """
        if not samples:
            raise ValueError("No evaluation samples given")
        names = list(metrics) if metrics else list(DEFAULT_METRICS)
        unknown = sorted(set(names) - set(METRIC_INPUTS))
        if unknown:
            raise ValueError(f"Unknown metric(s) {unknown}; choose from {list(METRIC_INPUTS)}")

        metric_objs = self._build_metrics(names)

        logger.info("Running pipeline on %d evaluation samples …", len(samples))
        answered = self._run_pipeline(samples)

        ok = [s for s, err in answered if err is None]
        logger.info("Scoring %d samples with RAGAS (%s) …", len(ok), ", ".join(names))
        scored = _run_coroutine(lambda: self._score_all(metric_objs, ok)) if ok else []
        scored_iter = iter(scored)

        per_sample: list[dict] = []
        errors: list[str] = []
        for sample, pipeline_err in answered:
            row: dict[str, Any] = {
                "question": sample.question,
                "answer": sample.answer,
                "contexts": json.dumps(sample.contexts, ensure_ascii=False),
                "ground_truth": sample.ground_truth,
            }
            row_errors: list[str] = []
            if pipeline_err:
                row_errors.append(pipeline_err)
                row.update({name: float("nan") for name in names})
            else:
                for name, value in next(scored_iter).items():
                    if isinstance(value, str):
                        row[name] = float("nan")
                        row_errors.append(f"{name}: {value}")
                    else:
                        row[name] = value
            row["errors"] = "; ".join(row_errors)
            errors.extend(f"{sample.question!r}: {e}" for e in row_errors)
            per_sample.append(row)

        scores = {name: _mean([row[name] for row in per_sample]) for name in names}
        return EvalReport(
            strategy=self.strategy,
            scores=scores,
            per_sample=per_sample,
            num_samples=len(samples),
            errors=errors,
        )


# ── datasets ──────────────────────────────────────────────────────

def load_eval_dataset(path: str | Path) -> list[EvalSample]:
    """
    Load evaluation samples from .json (a list), .jsonl or .csv.

    Each record needs `question` and `ground_truth` (`reference` and
    `answer` are accepted as aliases for `ground_truth`).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        records = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif suffix == ".json":
        records = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(records, list):
            raise ValueError(f"{path}: expected a JSON list of objects")
    elif suffix == ".csv":
        records = pd.read_csv(path).to_dict(orient="records")
    else:
        raise ValueError(f"Unsupported dataset format {suffix!r}; use .json, .jsonl or .csv")

    samples: list[EvalSample] = []
    for i, rec in enumerate(records, 1):
        question = str(rec.get("question") or "").strip()
        truth = str(rec.get("ground_truth") or rec.get("reference") or rec.get("answer") or "").strip()
        if not question or not truth:
            raise ValueError(f"{path}: record {i} needs non-empty 'question' and 'ground_truth'")
        samples.append(EvalSample(question=question, ground_truth=truth))
    if not samples:
        raise ValueError(f"{path}: no samples found")
    return samples


# ── sample test datasets ──────────────────────────────────────────

def make_sample_dataset() -> list[EvalSample]:
    """
    A minimal built-in test set for quick smoke-tests.
    Replace with your domain-specific Q&A pairs for real evaluation.
    """
    return [
        EvalSample(
            question="What is Retrieval-Augmented Generation?",
            ground_truth=(
                "RAG is a technique that combines information retrieval with "
                "language model generation. It retrieves relevant documents from "
                "a knowledge base and uses them as context to generate grounded answers."
            ),
        ),
        EvalSample(
            question="What are the main components of a RAG system?",
            ground_truth=(
                "The main components are: a document store or vector database, "
                "an embedding model to convert text to vectors, a retriever that "
                "finds relevant chunks, and a language model that generates answers "
                "from the retrieved context."
            ),
        ),
        EvalSample(
            question="What is chunking in the context of RAG?",
            ground_truth=(
                "Chunking is the process of splitting large documents into smaller "
                "pieces before embedding them. Common strategies include fixed-size "
                "chunking, recursive chunking, and semantic chunking."
            ),
        ),
        EvalSample(
            question="What does RAGAS measure?",
            ground_truth=(
                "RAGAS measures faithfulness (hallucination resistance), "
                "answer relevancy, context precision (retrieval signal-to-noise), "
                "and context recall (retrieval coverage)."
            ),
        ),
    ]
