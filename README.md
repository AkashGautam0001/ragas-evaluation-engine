# RAGAS Evaluation Engine

A retrieval-augmented generation (RAG) pipeline built from plain parts (OpenAI embeddings, ChromaDB and a chat model) that compares three chunking strategies and scores each one with [RAGAS](https://docs.ragas.io/).

Use it to answer one practical question with data instead of guesswork: **which chunking strategy gives the best answers on _my_ documents?**

```
document ──► load ──► chunk ──► embed ──► ChromaDB
                       │                     │
          fixed_size / recursive / semantic  │ top-k search
                                             ▼
               question ──► retrieve ──► build context ──► LLM ──► answer
                                                                     │
                                  RAGAS: faithfulness · answer relevancy ·
                                         context precision · context recall
```

## Features

- **Three chunking strategies** behind one interface:
  - *fixed-size*: exact token windows with overlap
  - *recursive*: splits on paragraph, then sentence, then word boundaries
  - *semantic*: starts a new chunk where the topic changes, based on embedding similarity
- **Idempotent ingestion**: chunk IDs are deterministic, so re-ingesting a file updates it instead of duplicating it, and chunks left over from an older version are removed.
- **Safe retrieval**: each strategy gets its own collection. Each collection records its embedding model, so mixing models is caught when the collection opens, before any search.
- **Strict, grounded prompting**: the model answers only from the retrieved context and cites its sources. Retrieved text is passed as untrusted input.
- **Resilient OpenAI calls**:
  - only transient errors (rate limits, timeouts, 5xx) are retried, with back-off
  - a bad key or bad request fails on the first attempt
  - embedding requests are batched to respect API limits and cached in a bounded cache
- **Robust evaluation**: if one question or metric fails, only that cell is affected (it becomes `NaN` and the error is kept). If one strategy fails, the benchmark keeps going.
- **Offline test suite**: 141 tests run against fake OpenAI clients, so CI never needs a key and never spends money.

## Requirements

- Python **3.11+** (CI runs 3.11, 3.12 and 3.13)
- An [OpenAI API key](https://platform.openai.com/api-keys) for anything that embeds or generates. The offline chunking demo and the tests don't need one.

## Quick start

```bash
# 1. Create a virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Configure your key
cp .env.example .env               # Windows: copy .env.example .env
#    then edit .env and set OPENAI_API_KEY=sk-...

# 3. Compare how the strategies chunk the sample document (no API key needed)
python main.py

# 4. Full pipeline for one strategy: ingest, then answer the demo questions
python main.py --strategy recursive

# 5. Benchmark all strategies with RAGAS
python -m src.evaluation.benchmark \
    --doc data/sample_docs/rag_overview.txt \
    --dataset data/eval/rag_overview_qa.jsonl
```

> **Cost note:** steps 4 and 5 call the OpenAI API. Semantic chunking embeds every sentence window during ingestion, and RAGAS makes several judge calls per question and metric. Try a small dataset first.

## Command-line reference

### `main.py`: demo

| Option | Default | Description |
|---|---|---|
| `--doc PATH` | `data/sample_docs/rag_overview.txt` | Document to ingest (`.txt`, `.md`, `.rst`, `.pdf`, `.docx`) |
| `--strategy` | `all` | `fixed_size`, `recursive`, `semantic`, or `all` |

`all` only chunks the document and prints a comparison table. If no key is set, it skips the semantic chunker and still shows the other two. A single strategy runs the full pipeline: ingest, then answer 5 demo questions.

### `python -m src.evaluation.benchmark`: RAGAS benchmark

| Option | Default | Description |
|---|---|---|
| `--doc PATH` | *(required)* | Document to ingest |
| `--dataset PATH` | built-in 4 questions | Questions with reference answers (see [format](#evaluation-dataset-format)) |
| `--output PATH` | `results/benchmark.csv` | Comparison table output |
| `--strategies ...` | all three | Subset to compare, e.g. `--strategies fixed_size recursive` |

Exit codes: `0` success, `1` bad input (missing file, invalid dataset, all strategies failed), `2` configuration error (e.g. no API key).

## Outputs

For `--output results/benchmark.csv` the benchmark writes:

| File | Contents |
|---|---|
| `results/benchmark.csv` | One row per strategy: the mean of each metric, plus `failed_samples` |
| `results/benchmark_<strategy>_samples.csv` | One row per question: answer, retrieved contexts, each metric's score and any `errors` |

Each RAGAS score is between 0 and 1 (higher is better):

| Metric | Measures | Needs reference answer |
|---|---|---|
| `faithfulness` | Are the answer's claims supported by the retrieved context? (hallucination) | No |
| `answer_relevancy` | Does the answer address the question? | No |
| `context_precision` | Are the retrieved chunks relevant, and ranked well? (noise) | Yes |
| `context_recall` | Does the retrieved context cover the reference answer? (coverage) | Yes |

## Evaluation dataset format

Use questions and reference answers from your own domain for meaningful scores. Supported formats are `.jsonl`, `.json` (a list of objects) and `.csv`. Each record needs `question` and `ground_truth`; `reference` or `answer` are accepted as aliases for `ground_truth`.

```jsonl
{"question": "What is chunking?", "ground_truth": "Chunking splits documents into smaller pieces before embedding."}
{"question": "What does RAGAS measure?", "ground_truth": "Faithfulness, answer relevancy, context precision and context recall."}
```

See [`data/eval/rag_overview_qa.jsonl`](data/eval/rag_overview_qa.jsonl) for a complete example that matches the sample document.

## Configuration

All settings are read from environment variables or a `.env` file. See [`.env.example`](.env.example). Invalid values, such as an overlap larger than the chunk size, are rejected at startup with a clear message.

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | *(none)* | Required for embedding, generation and evaluation |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `CHAT_MODEL` | `gpt-4o-mini` | Answer model, also used as the RAGAS judge |
| `OPENAI_TIMEOUT_SECONDS` | `60` | Per-request timeout |
| `OPENAI_MAX_RETRIES` | `4` | Retries for transient errors only |
| `EMBEDDING_CACHE_SIZE` | `10000` | Max cached embeddings in memory (`0` disables the cache) |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | On-disk vector store location |
| `CHROMA_COLLECTION_NAME` | `rag_collection` | Default collection |
| `TOP_K` | `5` | Chunks retrieved per question (1–100) |
| `DEFAULT_CHUNK_SIZE` | `512` | Target chunk size in tokens (fixed-size and recursive) |
| `DEFAULT_CHUNK_OVERLAP` | `64` | Overlap in tokens; must be smaller than the chunk size |
| `SEMANTIC_BREAKPOINT_THRESHOLD` | `0.85` | Similarity below which semantic chunking starts a new chunk (0–1) |

## Using it as a library

```python
from src.embeddings.openai_embedder import OpenAIEmbedder
from src.evaluation.ragas_evaluator import RAGASEvaluator, load_eval_dataset
from src.retrieval.ingestion import ingest_document
from src.retrieval.rag_pipeline import RAGPipeline
from src.vectorstore.chroma_store import ChromaVectorStore

embedder = OpenAIEmbedder()
store = ChromaVectorStore(collection_name="my_docs", embedding_model=embedder.model)

# Safe to re-run: the file's previous chunks are replaced, not duplicated.
stats = ingest_document("docs/handbook.pdf", strategy="recursive", store=store, embedder=embedder)

pipeline = RAGPipeline(store=store, embedder=embedder)
response = pipeline.query("What is our refund policy?")
print(response.answer)       # grounded answer with [Source: ...] citations
print(response.sources)      # source files, most relevant first

report = RAGASEvaluator(pipeline, strategy="recursive").evaluate(
    load_eval_dataset("data/eval/my_questions.jsonl")
)
report.print_summary()
report.to_csv("results/recursive_samples.csv")
```

Chunkers can be used on their own, and the fixed-size and recursive ones work offline:

```python
from src.chunkers import RecursiveChunker

chunks = RecursiveChunker(chunk_size=256, chunk_overlap=32).chunk(text, source="notes.md")
```

## Choosing a chunking strategy

| | Fixed-size | Recursive | Semantic |
|---|---|---|---|
| Splits on | Token count | Paragraph → sentence → word boundaries | Topic shifts (embedding similarity) |
| Chunk length | Uniform | Up to the limit | Variable (capped at 2 × `DEFAULT_CHUNK_SIZE`) |
| Ingestion cost | Free, instant | Free, fast | One embedding per sentence window |
| Can cut mid-sentence | Yes | Rarely | No |
| Good default for | Baselines, uniform records | Mixed or unknown documents | Long documents that move between topics |

The best choice depends on your corpus. Run the benchmark on your own documents and questions to decide.

## Project structure

```
├── main.py                      # Demo CLI
├── src/
│   ├── chunkers/                # fixed_size, recursive, semantic (+ shared tokenizer)
│   ├── configs/settings.py      # Env-based, validated configuration
│   ├── embeddings/              # OpenAI embedder: batching, bounded cache, retries
│   ├── openai_client.py         # Client factory + transient-only retry policy
│   ├── retrieval/               # Document loader, ingestion, RAG pipeline
│   ├── vectorstore/             # ChromaDB wrapper
│   └── evaluation/              # RAGAS evaluator + benchmark CLI
├── tests/                       # Offline test suite (fake OpenAI clients)
├── data/
│   ├── sample_docs/             # Sample corpus
│   └── eval/                    # Sample evaluation dataset
├── pyproject.toml               # pytest / ruff / mypy / coverage config
├── requirements.txt             # Pinned runtime dependencies
└── requirements-dev.txt         # + test and lint tooling
```

## Development

```bash
pip install -r requirements-dev.txt

pytest                    # 141 offline tests, no API key needed
pytest --cov              # with coverage
ruff check .              # lint
mypy                      # type-check
```

GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs ruff, mypy and pytest with coverage on Python 3.11, 3.12 and 3.13 for every push to `main` and every pull request. `OPENAI_API_KEY` is forced empty there, so CI can never make paid calls.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Configuration error: OPENAI_API_KEY is not set` (exit code 2) | Copy `.env.example` to `.env` and set the key, or export `OPENAI_API_KEY`. |
| `Collection '…' holds vectors from 'X' but 'Y' was requested` | You changed `EMBEDDING_MODEL`. Vectors from different models can't be compared: use a new collection name, or `reset()` the old one and re-ingest. |
| `Input of N tokens exceeds the 8191-token limit` | A chunk is too large for the embedding model. Lower `DEFAULT_CHUNK_SIZE`. |
| A metric shows `n/a`, or `failed_samples` > 0 | Check the `errors` column in the per-sample CSV. The other questions and metrics are still scored. |
| Warning: `tiktoken unavailable (…); falling back to approximate word-based token counts` | tiktoken couldn't download its vocabulary (e.g. offline). Chunk sizes become approximate; connect once so it can cache the vocabulary. |
| Scanned PDF produces no text | PDFs are read with `pypdf`, which doesn't do OCR. Run OCR first. |
