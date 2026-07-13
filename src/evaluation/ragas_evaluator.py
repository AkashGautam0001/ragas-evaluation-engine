"""
src/evaluation/ragas_evaluator.py
────────────────────────────────────────────────────────────────
RAGAS evaluation harness.

What is RAGAS?
──────────────
RAGAS (Retrieval Augmented Generation Assessment) evaluates your
RAG pipeline along 4 core axes WITHOUT needing human annotations
— it uses an LLM-as-judge approach.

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
  report    = evaluator.evaluate(test_dataset)
  report.print_summary()
  report.to_csv("results.csv")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class EvalSample:
    """One Q&A pair for evaluation."""
    question: str
    ground_truth: str             # reference answer for context_recall
    contexts: list[str] = field(default_factory=list)   # filled at eval time
    answer: str = ""              # filled at eval time


@dataclass
class EvalReport:
    """Aggregated + per-sample RAGAS results."""
    strategy: str
    scores: dict[str, float]       # metric → mean score
    per_sample: list[dict]         # raw per-question scores
    num_samples: int = 0

    def print_summary(self) -> None:
        from rich.table import Table
        from rich.console import Console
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
            color = "green" if score >= 0.7 else ("yellow" if score >= 0.5 else "red")
            table.add_row(metric, f"[{color}]{score:.4f}[/{color}]", interp)

        console.print(table)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.per_sample)

    def to_csv(self, path: str) -> None:
        self.to_dataframe().to_csv(path, index=False)
        logger.info("Saved eval results to %s", path)


class RAGASEvaluator:
    """
    Wraps the RAGAS library with a clean interface.

    Parameters
    ----------
    pipeline : RAGPipeline — used to generate answers + retrieve context
    strategy : Label for the current chunking strategy (for reports)
    """

    def __init__(self, pipeline, strategy: str = "unknown"):
        self.pipeline = pipeline
        self.strategy = strategy

    def _run_pipeline(self, samples: list[EvalSample]) -> list[EvalSample]:
        """Run the RAG pipeline on every sample to fill contexts + answers."""
        for sample in samples:
            response = self.pipeline.query(sample.question)
            sample.answer = response.answer
            sample.contexts = [r.text for r in response.retrieved_chunks]
        return samples

    def evaluate(
        self,
        samples: list[EvalSample],
        metrics: list[str] | None = None,
    ) -> EvalReport:
        """
        Run RAGAS evaluation on a list of EvalSample objects.

        Parameters
        ----------
        samples  : List of (question, ground_truth) pairs
        metrics  : Which metrics to compute. Defaults to all 4 core metrics.

        Returns
        -------
        EvalReport with aggregate scores + per-sample breakdown
        """
        try:
            from ragas import evaluate as ragas_evaluate
            from ragas.metrics import (
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
            )
            from datasets import Dataset
        except ImportError:
            raise ImportError(
                "Install evaluation dependencies: pip install ragas datasets"
            )

        # 1. Generate answers + retrieve context via our pipeline
        logger.info("Running pipeline on %d evaluation samples …", len(samples))
        samples = self._run_pipeline(samples)

        # 2. Build HuggingFace Dataset (RAGAS expects this format)
        data = {
            "question":   [s.question for s in samples],
            "answer":     [s.answer for s in samples],
            "contexts":   [s.contexts for s in samples],
            "ground_truth": [s.ground_truth for s in samples],
        }
        dataset = Dataset.from_dict(data)

        # 3. Select metrics
        all_metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
        if metrics:
            metric_map = {
                "faithfulness": faithfulness,
                "answer_relevancy": answer_relevancy,
                "context_precision": context_precision,
                "context_recall": context_recall,
            }
            selected = [metric_map[m] for m in metrics if m in metric_map]
        else:
            selected = all_metrics

        # 4. Run RAGAS
        logger.info("Running RAGAS evaluation …")
        result = ragas_evaluate(dataset=dataset, metrics=selected)
        result_df = result.to_pandas()

        # 5. Aggregate scores
        score_cols = [c for c in result_df.columns if c not in {"question", "answer", "contexts", "ground_truth"}]
        agg_scores = {col: float(result_df[col].mean()) for col in score_cols}

        return EvalReport(
            strategy=self.strategy,
            scores=agg_scores,
            per_sample=result_df.to_dict(orient="records"),
            num_samples=len(samples),
        )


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