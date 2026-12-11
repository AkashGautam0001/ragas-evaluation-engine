"""
Tests for OpenAIEmbedder and RAGPipeline against fake OpenAI clients.

Real SDK exception classes are raised so the retry policy is tested
exactly as it behaves in production; back-off waits are disabled.
"""

from types import SimpleNamespace

import httpx
import openai
import pytest
from pydantic import SecretStr
from tenacity import wait_none

import src.embeddings.openai_embedder as embedder_mod
from src.configs.settings import settings
from src.embeddings.openai_embedder import OpenAIEmbedder
from src.openai_client import make_openai_client
from src.retrieval.rag_pipeline import EMPTY_ANSWER, NO_RESULTS_ANSWER, RAGPipeline
from src.vectorstore.chroma_store import SearchResult

_REQ = httpx.Request("POST", "https://api.openai.com/v1/test")


def rate_limit_error():
    return openai.RateLimitError("slow down", response=httpx.Response(429, request=_REQ), body=None)


def auth_error():
    return openai.AuthenticationError("bad key", response=httpx.Response(401, request=_REQ), body=None)


@pytest.fixture(autouse=True)
def fast_retries_and_key(monkeypatch):
    monkeypatch.setattr(settings, "openai_api_key", SecretStr("sk-test"))
    monkeypatch.setattr(OpenAIEmbedder._call_api.retry, "wait", wait_none())
    monkeypatch.setattr(RAGPipeline._generate.retry, "wait", wait_none())


# ── fakes ─────────────────────────────────────────────────────────

class FakeEmbeddingsAPI:
    def __init__(self, failures=()):
        self.failures = list(failures)
        self.calls: list[list[str]] = []

    def create(self, model, input):
        self.calls.append(list(input))
        if self.failures:
            raise self.failures.pop(0)
        data = [SimpleNamespace(index=i, embedding=[float(len(t)), 1.0]) for i, t in enumerate(input)]
        return SimpleNamespace(data=list(reversed(data)), usage=SimpleNamespace(total_tokens=len(input)))


def make_embedder(failures=(), **kwargs) -> tuple[OpenAIEmbedder, FakeEmbeddingsAPI]:
    emb = OpenAIEmbedder(**kwargs)
    api = FakeEmbeddingsAPI(failures)
    emb._client = SimpleNamespace(embeddings=api)
    return emb, api


class FakeChatAPI:
    def __init__(self, content="An answer.", failures=(), choices=True, finish_reason="stop"):
        self.content, self.failures = content, list(failures)
        self.choices, self.finish_reason = choices, finish_reason
        self.calls: list[list[dict]] = []

    def create(self, model, messages, temperature, max_tokens):
        self.calls.append(messages)
        if self.failures:
            raise self.failures.pop(0)
        choices = (
            [SimpleNamespace(message=SimpleNamespace(content=self.content), finish_reason=self.finish_reason)]
            if self.choices else []
        )
        return SimpleNamespace(choices=choices, usage=SimpleNamespace(total_tokens=42))


class FakeStore:
    def __init__(self, results):
        self.results = results

    def search(self, query, embedder, k, where=None):
        return self.results[:k]


def result(text, source="doc.txt", score=0.1):
    return SearchResult(text=text, metadata={"source": source}, score=score, doc_id=text[:10])


def make_pipeline(results, chat=None, **kwargs) -> tuple[RAGPipeline, FakeChatAPI]:
    pipe = RAGPipeline(store=FakeStore(results), embedder=None, **kwargs)
    chat = chat or FakeChatAPI()
    pipe._client = SimpleNamespace(chat=SimpleNamespace(completions=chat))
    return pipe, chat


# ── client ────────────────────────────────────────────────────────

def test_client_disables_sdk_retries_and_sets_timeout():
    client = make_openai_client()
    assert client.max_retries == 0
    assert client.timeout == settings.openai_timeout_seconds


# ── embedder: retries ─────────────────────────────────────────────

class TestEmbedderRetries:

    def test_transient_error_is_retried(self):
        emb, api = make_embedder(failures=[rate_limit_error()])
        assert len(emb.embed(["hello"])) == 1
        assert len(api.calls) == 2

    def test_connection_error_is_retried(self):
        emb, api = make_embedder(failures=[openai.APIConnectionError(request=_REQ)])
        emb.embed(["hello"])
        assert len(api.calls) == 2

    def test_auth_error_fails_fast(self):
        emb, api = make_embedder(failures=[auth_error()])
        with pytest.raises(openai.AuthenticationError):
            emb.embed(["hello"])
        assert len(api.calls) == 1

    def test_gives_up_and_reraises_original_error(self):
        attempts = settings.openai_max_retries + 1
        emb, api = make_embedder(failures=[rate_limit_error() for _ in range(attempts)])
        with pytest.raises(openai.RateLimitError):
            emb.embed(["hello"])
        assert len(api.calls) == attempts


# ── embedder: cache, batching, validation ─────────────────────────

class TestEmbedderBehaviour:

    def test_order_preserved_despite_shuffled_response(self):
        emb, _ = make_embedder(normalize=False)
        assert [v[0] for v in emb.embed(["a", "bbb", "cc"])] == [1.0, 3.0, 2.0]

    def test_cache_avoids_second_call(self):
        emb, api = make_embedder()
        emb.embed(["hello"])
        emb.embed(["hello"])
        assert len(api.calls) == 1
        assert emb.cache_hits == 1

    def test_cache_is_bounded_lru(self):
        emb, api = make_embedder(cache_size=2)
        emb.embed(["a1", "b1", "c1"])
        assert len(emb._cache) == 2
        emb.embed(["a1"])  # evicted → re-fetched
        assert api.calls[-1] == ["a1"]

    def test_cache_can_be_disabled(self):
        emb, api = make_embedder(cache_size=0)
        emb.embed(["x1"])
        emb.embed(["x1"])
        assert len(api.calls) == 2

    def test_cache_key_includes_model(self):
        small, _ = make_embedder(model="text-embedding-3-small")
        large, _ = make_embedder(model="text-embedding-3-large")
        assert small._cache_key("t") != large._cache_key("t")

    def test_duplicates_in_one_call_embedded_once(self):
        emb, api = make_embedder()
        vecs = emb.embed(["dup", "other", "dup"])
        assert api.calls == [["dup", "other"]]
        assert vecs[0] == vecs[2]

    def test_batches_respect_token_budget(self, monkeypatch):
        monkeypatch.setattr(embedder_mod, "_MAX_BATCH_TOKENS", 5)
        emb, api = make_embedder(normalize=False)
        texts = [f"word{i} word word" for i in range(6)]
        vecs = emb.embed(texts)
        assert len(api.calls) > 1
        assert [v[0] for v in vecs] == [float(len(t)) for t in texts]

    @pytest.mark.parametrize("bad", ["", "   "])
    def test_empty_text_rejected_before_api_call(self, bad):
        emb, api = make_embedder()
        with pytest.raises(ValueError, match="empty"):
            emb.embed(["fine", bad])
        assert api.calls == []

    def test_over_long_input_rejected(self):
        emb, api = make_embedder()
        with pytest.raises(ValueError, match="token limit"):
            emb.embed(["word " * 9000])
        assert api.calls == []

    def test_tokens_tracked(self):
        emb, _ = make_embedder()
        emb.embed(["a1", "b1"])
        assert emb.total_tokens_used == 2


# ── pipeline ──────────────────────────────────────────────────────

class TestPipeline:

    def test_happy_path(self):
        pipe, chat = make_pipeline([result("RAG retrieves documents.")])
        resp = pipe.query("What is RAG?")
        assert resp.answer == "An answer."
        assert resp.total_tokens == 42
        assert resp.metadata["finish_reason"] == "stop"

    def test_context_is_in_user_message_not_system(self):
        pipe, chat = make_pipeline([result("SECRET_CONTEXT")])
        pipe.query("q?")
        system, user = chat.calls[0]
        assert "SECRET_CONTEXT" not in system["content"]
        assert "SECRET_CONTEXT" in user["content"]

    def test_none_content_does_not_crash(self):
        pipe, _ = make_pipeline([result("ctx")], chat=FakeChatAPI(content=None, finish_reason="content_filter"))
        assert pipe.query("q?").answer == EMPTY_ANSWER

    def test_no_choices_does_not_crash(self):
        pipe, _ = make_pipeline([result("ctx")], chat=FakeChatAPI(choices=False))
        assert pipe.query("q?").answer == EMPTY_ANSWER

    def test_transient_error_is_retried(self):
        chat = FakeChatAPI(failures=[rate_limit_error()])
        pipe, _ = make_pipeline([result("ctx")], chat=chat)
        assert pipe.query("q?").answer == "An answer."
        assert len(chat.calls) == 2

    def test_auth_error_fails_fast(self):
        chat = FakeChatAPI(failures=[auth_error()])
        pipe, _ = make_pipeline([result("ctx")], chat=chat)
        with pytest.raises(openai.AuthenticationError):
            pipe.query("q?")
        assert len(chat.calls) == 1

    def test_only_chunks_sent_to_llm_are_returned(self):
        chunks = [result(f"chunk {i} " + "word " * 40) for i in range(5)]
        pipe, _ = make_pipeline(chunks, max_context_tokens=100)
        resp = pipe.query("q?")
        assert 0 < len(resp.retrieved_chunks) < 5
        assert resp.metadata == {"num_retrieved": 5, "num_used": len(resp.retrieved_chunks),
                                 "finish_reason": "stop"}
        for c in resp.retrieved_chunks:
            assert c.text in resp.context_text

    def test_oversized_top_chunk_is_truncated_not_dropped(self):
        pipe, _ = make_pipeline([result("word " * 500)], max_context_tokens=50)
        resp = pipe.query("q?")
        assert resp.context_text
        assert pipe._tokenizer.count(resp.context_text) <= 50
        assert len(resp.retrieved_chunks) == 1

    def test_sources_are_unique_and_ordered(self):
        pipe, _ = make_pipeline([result("a", "b.txt"), result("b", "a.txt"), result("c", "b.txt")])
        assert pipe.query("q?").sources == ["b.txt", "a.txt"]

    def test_no_results_skips_llm(self):
        pipe, chat = make_pipeline([])
        assert pipe.query("q?").answer == NO_RESULTS_ANSWER
        assert chat.calls == []

    def test_empty_question_rejected(self):
        pipe, _ = make_pipeline([result("ctx")])
        with pytest.raises(ValueError):
            pipe.query("  ")
