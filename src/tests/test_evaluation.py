"""
Tests for the RAGAS evaluator, dataset loading and the benchmark runner.

RAGAS judge calls are replaced with fake async metrics, so these run
offline; one test builds the real RAGAS metric objects (no network)
to catch API changes in the pinned RAGAS version.
"""

import asyncio
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import SecretStr

import src.evaluation.benchmark as bench
from src.configs.settings import settings
from src.evaluation.ragas_evaluator import (
    DEFAULT_METRICS,
    EvalReport,
    EvalSample,
    RAGASEvaluator,
    load_eval_dataset,
    make_sample_dataset,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# ── fakes ─────────────────────────────────────────────────────────

class FakePipeline:
    def __init__(self, fail_on=(), contexts=("ctx one", "ctx two")):
        self.fail_on, self.contexts = set(fail_on), list(contexts)

    def query(self, question):
        if question in self.fail_on:
            raise RuntimeError("pipeline boom")
        return SimpleNamespace(
            answer=f"answer to {question}",
            retrieved_chunks=[SimpleNamespace(text=t) for t in self.contexts],
        )


class FakeMetric:
    def __init__(self, value=0.5, fail_on=(), delay=0.0, tracker=None):
        self.value, self.fail_on, self.delay = value, set(fail_on), delay
        self.tracker = tracker
        self.calls: list[dict] = []

    async def ascore(self, **kwargs):
        self.calls.append(kwargs)
        if self.tracker is not None:
            self.tracker["now"] += 1
            self.tracker["max"] = max(self.tracker["max"], self.tracker["now"])
        try:
            await asyncio.sleep(self.delay)
            if kwargs["user_input"] in self.fail_on:
                raise ValueError("judge boom")
            return SimpleNamespace(value=self.value)
        finally:
            if self.tracker is not None:
                self.tracker["now"] -= 1


class FakeEvaluator(RAGASEvaluator):
    def __init__(self, pipeline, metrics, **kwargs):
        super().__init__(pipeline, **kwargs)
        self.fake_metrics = metrics

    def _build_metrics(self, names):
        return {n: self.fake_metrics[n] for n in names}


def all_metrics(**kwargs):
    values = {"faithfulness": 0.9, "answer_relevancy": 0.8, "context_precision": 0.7, "context_recall": 0.6}
    return {name: FakeMetric(value=v, **kwargs) for name, v in values.items()}


SAMPLES = [EvalSample(question=f"Q{i}?", ground_truth=f"truth {i}") for i in range(3)]


# ── evaluator ─────────────────────────────────────────────────────

class TestEvaluator:

    def test_scores_are_averaged(self):
        report = FakeEvaluator(FakePipeline(), all_metrics()).evaluate(SAMPLES)
        assert report.scores == pytest.approx(
            {"faithfulness": 0.9, "answer_relevancy": 0.8, "context_precision": 0.7, "context_recall": 0.6}
        )
        assert report.num_samples == 3
        assert report.num_failed == 0
        row = report.per_sample[0]
        assert row["answer"] == "answer to Q0?"
        assert json.loads(row["contexts"]) == ["ctx one", "ctx two"]

    def test_metrics_receive_the_right_inputs(self):
        metrics = all_metrics()
        FakeEvaluator(FakePipeline(), metrics).evaluate(SAMPLES[:1])
        assert set(metrics["answer_relevancy"].calls[0]) == {"user_input", "response"}
        assert metrics["context_recall"].calls[0] == {
            "user_input": "Q0?", "retrieved_contexts": ["ctx one", "ctx two"], "reference": "truth 0",
        }

    def test_one_failing_metric_only_affects_that_cell(self):
        metrics = all_metrics()
        metrics["faithfulness"] = FakeMetric(value=1.0, fail_on={"Q1?"})
        report = FakeEvaluator(FakePipeline(), metrics).evaluate(SAMPLES)
        assert math.isnan(report.per_sample[1]["faithfulness"])
        assert report.per_sample[1]["answer_relevancy"] == 0.8
        assert report.scores["faithfulness"] == 1.0          # mean ignores NaN
        assert "judge boom" in report.per_sample[1]["errors"]
        assert report.num_failed == 1

    def test_pipeline_failure_skips_only_that_sample(self):
        report = FakeEvaluator(FakePipeline(fail_on={"Q0?"}), all_metrics()).evaluate(SAMPLES)
        assert all(math.isnan(report.per_sample[0][m]) for m in DEFAULT_METRICS)
        assert "pipeline boom" in report.per_sample[0]["errors"]
        assert report.scores["faithfulness"] == pytest.approx(0.9)

    def test_all_failing_gives_nan_not_crash(self):
        names = set(DEFAULT_METRICS)
        report = FakeEvaluator(FakePipeline(fail_on={s.question for s in SAMPLES}), all_metrics()).evaluate(SAMPLES)
        assert all(math.isnan(report.scores[m]) for m in names)
        report.print_summary()  # must render "n/a", not raise on NaN formatting

    def test_no_contexts_marks_context_metrics(self):
        report = FakeEvaluator(FakePipeline(contexts=()), all_metrics()).evaluate(SAMPLES[:1])
        row = report.per_sample[0]
        assert math.isnan(row["faithfulness"]) and math.isnan(row["context_recall"])
        assert row["answer_relevancy"] == 0.8
        assert "no contexts retrieved" in row["errors"]

    def test_input_samples_not_mutated(self):
        samples = [EvalSample(question="Q?", ground_truth="t")]
        FakeEvaluator(FakePipeline(), all_metrics()).evaluate(samples)
        assert samples[0].answer == "" and samples[0].contexts == []

    def test_metric_subset(self):
        report = FakeEvaluator(FakePipeline(), all_metrics()).evaluate(SAMPLES, metrics=["faithfulness"])
        assert list(report.scores) == ["faithfulness"]

    def test_unknown_metric_raises(self):
        with pytest.raises(ValueError, match="Unknown metric"):
            FakeEvaluator(FakePipeline(), all_metrics()).evaluate(SAMPLES, metrics=["faithfulnes"])

    def test_empty_samples_raises(self):
        with pytest.raises(ValueError):
            FakeEvaluator(FakePipeline(), all_metrics()).evaluate([])

    def test_concurrency_is_bounded(self):
        tracker = {"now": 0, "max": 0}
        metrics = all_metrics(delay=0.01, tracker=tracker)
        samples = [EvalSample(question=f"Q{i}?", ground_truth="t") for i in range(10)]
        FakeEvaluator(FakePipeline(), metrics, max_concurrency=3).evaluate(samples)
        assert tracker["max"] == 3

    def test_works_inside_running_event_loop(self):
        async def inside_loop():
            return FakeEvaluator(FakePipeline(), all_metrics()).evaluate(SAMPLES[:1])

        report = asyncio.run(inside_loop())
        assert report.scores["faithfulness"] == pytest.approx(0.9)

    def test_report_csv_creates_parent_dirs(self, tmp_path):
        report = FakeEvaluator(FakePipeline(), all_metrics()).evaluate(SAMPLES[:1])
        out = tmp_path / "nested" / "dir" / "samples.csv"
        report.to_csv(out)
        assert out.exists()

    def test_real_ragas_metrics_build(self, monkeypatch):
        # Builds the actual RAGAS 0.4 metric objects (no network call):
        # fails loudly if the pinned RAGAS API changes.
        monkeypatch.setattr(settings, "openai_api_key", SecretStr("sk-test"))
        metrics = RAGASEvaluator(FakePipeline())._build_metrics(list(DEFAULT_METRICS))
        assert {m.name for m in metrics.values()} == set(DEFAULT_METRICS)
        assert all(hasattr(m, "ascore") for m in metrics.values())


# ── datasets ──────────────────────────────────────────────────────

class TestDatasets:

    def test_shipped_dataset_loads(self):
        samples = load_eval_dataset(REPO_ROOT / "data" / "eval" / "rag_overview_qa.jsonl")
        assert len(samples) == 8
        assert all(s.question and s.ground_truth for s in samples)

    def test_builtin_dataset(self):
        assert len(make_sample_dataset()) == 4

    def test_json_csv_and_aliases(self, tmp_path):
        j = tmp_path / "d.json"
        j.write_text(json.dumps([{"question": "a?", "reference": "ref a"}]), encoding="utf-8")
        c = tmp_path / "d.csv"
        c.write_text("question,answer\nb?,ans b\n", encoding="utf-8")
        assert load_eval_dataset(j)[0].ground_truth == "ref a"
        assert load_eval_dataset(c)[0].ground_truth == "ans b"

    @pytest.mark.parametrize(
        "name,content",
        [
            ("missing.jsonl", '{"question": "only a question"}\n'),
            ("empty.jsonl", "\n"),
            ("notlist.json", '{"question": "a", "ground_truth": "b"}'),
            ("bad.txt", "whatever"),
        ],
    )
    def test_invalid_datasets_raise(self, tmp_path, name, content):
        path = tmp_path / name
        path.write_text(content, encoding="utf-8")
        with pytest.raises(ValueError):
            load_eval_dataset(path)

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_eval_dataset(tmp_path / "nope.jsonl")


# ── benchmark ─────────────────────────────────────────────────────

def fake_report(strategy, value):
    return EvalReport(
        strategy=strategy,
        scores={m: value for m in DEFAULT_METRICS},
        per_sample=[{"question": "q", "errors": ""}],
        num_samples=1,
    )


@pytest.fixture
def doc(tmp_path):
    path = tmp_path / "doc.txt"
    path.write_text("Some text.", encoding="utf-8")
    return path


@pytest.fixture
def fake_bench(monkeypatch):
    monkeypatch.setattr(bench, "OpenAIEmbedder", lambda: SimpleNamespace(model="m"))
    calls = []

    def fake_strategy(strategy, doc_path, embedder, samples):
        calls.append(strategy)
        if strategy == "semantic":
            raise RuntimeError("semantic exploded")
        return fake_report(strategy, {"fixed_size": 0.5, "recursive": 0.7}[strategy])

    monkeypatch.setattr(bench, "_benchmark_strategy", fake_strategy)
    return calls


class TestBenchmark:

    def test_one_failing_strategy_does_not_stop_others(self, fake_bench, doc, tmp_path):
        out = tmp_path / "res" / "bench.csv"
        df = bench.run_benchmark(doc, out)
        assert fake_bench == ["fixed_size", "recursive", "semantic"]
        assert list(df.index) == ["fixed_size", "recursive"]
        assert out.exists()
        assert (tmp_path / "res" / "bench_recursive_samples.csv").exists()

    def test_all_strategies_failing_raises(self, fake_bench, doc, tmp_path):
        with pytest.raises(RuntimeError, match="All strategies failed"):
            bench.run_benchmark(doc, tmp_path / "b.csv", strategies=["semantic"])

    def test_unknown_strategy_raises(self, fake_bench, doc, tmp_path):
        with pytest.raises(ValueError):
            bench.run_benchmark(doc, tmp_path / "b.csv", strategies=["magic"])

    def test_cli_exit_codes(self, monkeypatch, doc, tmp_path):
        assert bench.main(["--doc", str(tmp_path / "missing.txt")]) == 1
        monkeypatch.setattr(settings, "openai_api_key", None)
        assert bench.main(["--doc", str(doc), "--output", str(tmp_path / "b.csv")]) == 2
