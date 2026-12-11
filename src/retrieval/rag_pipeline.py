"""
src/retrieval/rag_pipeline.py
────────────────────────────────────────────────────────────────
The core RAG pipeline — ties together:
  Retriever  →  Context builder  →  LLM Generator

How an AI Engineer thinks about this module
────────────────────────────────────────────
The pipeline is a pure function: query → answer.
It has no side effects (the vector store is already populated).

Key engineering decisions:
  1. Prompt engineering is the #1 lever after chunking quality.
     A bad prompt wastes perfect retrieval. We force the LLM to:
       a. Only use the provided context
       b. Say "I don't know" if context is insufficient
       c. Cite which source each claim came from

  2. Context assembly is non-trivial.
     We sort chunks by similarity, then pack until we hit the
     token budget (not just "take top-k").

  3. We return a structured RAGResponse — not just a string.
     The caller (API, UI, eval harness) needs the retrieved chunks
     to compute RAGAS metrics, build citations, debug failures.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from src.embeddings.openai_embedder import OpenAIEmbedder
from src.vectorstore.chroma_store import ChromaVectorStore, SearchResult
from src.configs.settings import settings

logger = logging.getLogger(__name__)


# ── response type ─────────────────────────────────────────────────

@dataclass
class RAGResponse:
    """
    Everything the pipeline produced for one query.

    Attributes
    ----------
    answer          : LLM-generated answer grounded in context
    query           : Original user question
    retrieved_chunks: List of SearchResult objects used as context
    context_text    : The assembled context string sent to the LLM
    model           : Which LLM was used
    total_tokens    : Tokens consumed (prompt + completion)
    """
    answer: str
    query: str
    retrieved_chunks: list[SearchResult]
    context_text: str
    model: str
    total_tokens: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def sources(self) -> list[str]:
        """Unique source documents that contributed to the answer."""
        return list({c.metadata.get("source", "unknown") for c in self.retrieved_chunks})


# ── system prompt (the most important 100 lines you'll write) ─────

_SYSTEM_PROMPT = """\
You are a precise, helpful assistant that answers questions ONLY using the
provided context passages.

Rules you must follow:
1. Base your answer EXCLUSIVELY on the context below. Do not use prior knowledge.
2. If the context does not contain enough information to answer the question,
   say exactly: "I don't have enough information in the provided documents to
   answer this question."
3. When you make a claim, cite the source with [Source: <filename>].
4. Be concise but complete. Prefer bullet points for multi-part answers.
5. Never fabricate facts, names, numbers, or dates.

Context:
────────
{context}
────────
"""

_USER_PROMPT = "Question: {query}\n\nAnswer:"


# ── pipeline ──────────────────────────────────────────────────────

class RAGPipeline:
    """
    End-to-end RAG: retrieve relevant chunks → assemble context → generate answer.

    Usage
    -----
    pipeline = RAGPipeline(store, embedder)
    response = pipeline.query("What is the capital of France?")
    print(response.answer)
    print(response.sources)
    """

    def __init__(
        self,
        store: ChromaVectorStore,
        embedder: OpenAIEmbedder,
        model: str | None = None,
        top_k: int | None = None,
        max_context_tokens: int = 6000,
    ):
        self.store = store
        self.embedder = embedder
        self.model = model or settings.chat_model
        self.top_k = top_k or settings.top_k
        self.max_context_tokens = max_context_tokens
        self._client = OpenAI(api_key=settings.require_openai_key())

    # ── context assembly ──────────────────────────────────────

    def _assemble_context(self, results: list[SearchResult]) -> str:
        """
        Pack retrieved chunks into a context string up to the token budget.

        Strategy: include chunks in similarity order, stop when budget
        is exhausted.  Each chunk is labeled with its source so the LLM
        can cite it.
        """
        lines: list[str] = []
        token_count = 0

        for r in results:
            source = r.metadata.get("source", "unknown")
            chunk_text = f"[Source: {source}]\n{r.text}"
            approx_tokens = len(chunk_text.split())  # rough estimate

            if token_count + approx_tokens > self.max_context_tokens:
                logger.debug("Context budget reached at %d tokens", token_count)
                break

            lines.append(chunk_text)
            token_count += approx_tokens

        return "\n\n---\n\n".join(lines)

    # ── generation ────────────────────────────────────────────

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=15))
    def _generate(self, context: str, query: str) -> tuple[str, int]:
        """Call the chat completion API and return (answer, total_tokens)."""
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT.format(context=context)},
                {"role": "user",   "content": _USER_PROMPT.format(query=query)},
            ],
            temperature=0.0,        # deterministic for RAG — we want factual answers
            max_tokens=1024,
        )
        answer = response.choices[0].message.content.strip()
        tokens = response.usage.total_tokens if response.usage else 0
        return answer, tokens

    # ── public ────────────────────────────────────────────────

    def query(
        self,
        question: str,
        k: int | None = None,
        metadata_filter: dict | None = None,
    ) -> RAGResponse:
        """
        Full RAG pipeline: embed query → retrieve → generate.

        Parameters
        ----------
        question        : User's natural-language question
        k               : Override top_k for this query
        metadata_filter : Optional ChromaDB metadata filter

        Returns
        -------
        RAGResponse with answer + all retrieved context
        """
        k = k or self.top_k
        logger.info("RAG query: %r (k=%d)", question, k)

        # 1. Retrieve
        results = self.store.search(
            query=question,
            embedder=self.embedder,
            k=k,
            where=metadata_filter,
        )

        if not results:
            return RAGResponse(
                answer="No relevant documents found in the knowledge base.",
                query=question,
                retrieved_chunks=[],
                context_text="",
                model=self.model,
            )

        # 2. Assemble context
        context = self._assemble_context(results)

        # 3. Generate
        answer, tokens = self._generate(context, question)

        logger.info("Generated answer (%d tokens, %d sources)", tokens, len(results))

        return RAGResponse(
            answer=answer,
            query=question,
            retrieved_chunks=results,
            context_text=context,
            model=self.model,
            total_tokens=tokens,
        )