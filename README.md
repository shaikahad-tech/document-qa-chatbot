# Document Q&A Chatbot

Ask questions in plain English and get answers **grounded in your own documents**, with
clickable citations back to the exact passage. Upload a PDF, DOCX, HTML, Markdown or text
file, and the app chunks, embeds and indexes it — then answers only from what the document
actually says.

Built as a complete, runnable product: FastAPI backend, streaming chat UI, SQLite vector
store, Gemini embeddings and generation, a fully offline fallback engine, a pytest suite and
a retrieval-quality evaluation harness.

```
┌──────────────┐    upload    ┌───────────────┐   chunk    ┌──────────────┐
│  Chat UI     │ ───────────► │  Ingestor     │ ─────────► │  Embedder    │
│ (vanilla JS) │              │ (loaders+     │            │ Gemini /     │
└──────┬───────┘              │  chunker)     │            │ hashing      │
       │ question             └───────┬───────┘            └──────┬───────┘
       ▼                              ▼                           ▼
┌──────────────┐   top-k    ┌────────────────┐            ┌──────────────┐
│  RAGPipeline │ ◄───────── │   Retriever    │ ◄───────── │ VectorStore  │
│ retrieve →   │            │ hybrid dense + │            │ (SQLite +    │
│ prompt → LLM │            │ lexical        │            │  numpy)      │
│ → guardrails │            └────────────────┘            └──────────────┘
└──────┬───────┘
       │ answer + citations
       ▼
  Streaming SSE response
```

## Quick start

```bash
git clone <this repo> && cd document-qa-chatbot
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then paste your GEMINI_API_KEY into .env
python -m uvicorn backend.app.main:app --reload
```

Open <http://127.0.0.1:8000>. Click **Load sample document** to index Einstein's
*Relativity* (public domain, bundled) and start asking questions.

No API key? It still runs. Set `OFFLINE_MODE=true` (or leave `GEMINI_API_KEY` blank) and the
app uses a deterministic local embedding + extractive answering engine. Answers are shorter
and less fluent, but retrieval, citations and the whole UI work identically.

```bash
make install     # venv + deps + .env
make run         # http://127.0.0.1:8000
make test        # pytest
make eval        # retrieval-quality report on the sample book
make docker      # container image
```

## What it does

- **Ingestion** — PDF (per-page text), DOCX (heading sections), HTML (nav/script stripped),
  Markdown and plain text. Duplicate uploads are detected by SHA-256 and not re-indexed.
- **Chunking** — word-window chunks with overlap, heading and page provenance preserved,
  never crossing a page boundary; short fragments merged forward.
- **Retrieval** — hybrid: cosine similarity over Gemini embeddings
  (`gemini-embedding-001`, 768-dim, L2-normalised) blended with a lexical overlap score,
  deduplicated and thresholded.
- **Reranking** — a second stage re-scores candidates on how much of the question they
  actually cover, plus a heading-match bonus. Cheap, local, no model download.
- **Token economy** — a context budget trims the prompt to `CONTEXT_TOKEN_BUDGET` by
  dropping the lowest-ranked passages, and an LRU answer cache keyed on question + scope +
  corpus size serves repeats without a model call. Per-answer token usage is returned.
- **Prompt-injection defence** — retrieved text is wrapped in `<context>` blocks with forged
  closing tags defanged, the system prompt declares that content to be data, and questions
  matching injection patterns are flagged in the response notes.
- **Answering** — a strict grounding prompt: answer only from retrieved context, cite as
  `[n]`, refuse with a fixed sentence when the document does not cover the question.
- **Guardrails** — citation indices are validated against the actual context set, empty and
  ungrounded answers are flagged, and the refusal path is explicit rather than a hallucination.
- **Citations** — every answer carries the source document, page, heading, relevance score
  and the exact snippet, so a claim can be checked in one click.
- **Streaming** — server-sent events; tokens render as they arrive, with citations first.
- **Conversations** — persisted in SQLite with feedback (thumbs up/down) per message.
- **Degradation** — if the Gemini API fails mid-flight the request falls back to the local
  engine and the response is marked `degraded` rather than erroring.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Status, active models, document and chunk counts |
| GET | `/api/documents` | List indexed documents |
| POST | `/api/documents` | Upload and index a file (multipart `file`) |
| POST | `/api/documents/sample` | Index a bundled sample (`{"name": "relativity"}`) |
| GET | `/api/samples` | Bundled samples and whether they are indexed |
| DELETE | `/api/documents/{id}` | Remove a document and its chunks |
| POST | `/api/chat` | Ask a question, get a grounded answer with citations |
| POST | `/api/chat/stream` | Same, streamed as SSE |
| GET | `/api/conversations` | List conversations |
| GET | `/api/conversations/{id}` | Full conversation with citations |
| POST | `/api/feedback` | Rate an answer |

```bash
curl -s -X POST http://127.0.0.1:8000/api/documents/sample \
     -H 'content-type: application/json' -d '{"name":"relativity"}'

curl -s -X POST http://127.0.0.1:8000/api/chat \
     -H 'content-type: application/json' \
     -d '{"question":"Why can the speed of light not be exceeded?"}' | jq
```

Full request/response schemas: [`docs/API.md`](docs/API.md).

## Evaluation

`scripts/eval_rag.py` runs a golden set of 15 questions against the bundled book and reports
retrieval hit-rate@k, MRR, answer-keyword recall, refusal accuracy and latency:

```bash
python scripts/eval_rag.py --doc data/samples/relativity.txt --out eval/report.json
```

Results from the offline engine (no API key, no network) and from Gemini are both recorded in
[`eval/README.md`](eval/README.md) so the fallback's quality is measurable, not assumed.

## Configuration

Every setting is an environment variable; see [`.env.example`](.env.example).

| Variable | Default | Meaning |
|---|---|---|
| `GEMINI_API_KEY` | – | Google AI Studio key. Blank ⇒ offline engine |
| `LLM_MODEL` | `gemini-flash-latest` | Generation model |
| `EMBED_MODEL` | `gemini-embedding-001` | Embedding model |
| `EMBED_DIM` | `768` | Embedding size (must match the index) |
| `CHUNK_SIZE_WORDS` / `CHUNK_OVERLAP_WORDS` | `220` / `40` | Chunking |
| `TOP_K` | `5` | Contexts per answer |
| `MIN_SCORE` | `0.15` | Below this, the answer is treated as ungrounded |
| `HYBRID_SEARCH` | `true` | Blend dense + lexical scores |
| `RERANK_ENABLED` | `true` | Second-stage rerank on query coverage |
| `CONTEXT_TOKEN_BUDGET` | `6000` | Prompt budget; lowest-ranked contexts are dropped |
| `ANSWER_CACHE_SIZE` | `128` | LRU entries for repeated questions (0 disables) |
| `OFFLINE_MODE` | `false` | Force the local engine, never call the API |
| `DB_PATH` / `UPLOAD_DIR` | `data/...` | Storage locations |
| `MAX_UPLOAD_MB` | `20` | Upload cap |

## Project layout

```
backend/app/
  config.py        environment-driven settings
  models.py        pydantic request/response schemas
  main.py          app factory, static mount, middleware, lifespan
  api/routes.py    HTTP endpoints
  services/        container (DI) + ingestion
  rag/             loaders, chunker, embeddings, store, retriever, rerank,
                   budget, safety, prompt, generator, guardrails, pipeline
frontend/          single-page chat UI (no build step)
backend/tests/     unit + API + end-to-end tests
eval/              golden Q&A set and the evaluation runner
scripts/           CLI ingestion + evaluation
docs/              contracts, architecture, API reference
```

## Design notes

- **SQLite + numpy, not a vector database.** For a single-document or departmental corpus
  (tens of thousands of chunks) brute-force cosine over a float32 matrix is milliseconds, and
  it removes an entire service from the deployment. The `VectorStore` interface is small
  enough to swap in pgvector or Qdrant later without touching the pipeline.
- **Embeddings are the expensive part, so they are batched and cached.** Documents are
  embedded once at ingest; only the question is embedded per turn.
- **The offline path is a first-class citizen.** A demo that dies without an API key or
  network is not a product. The hashing embedder and extractive generator keep retrieval and
  citation honest, and they are what the test suite runs against — so CI needs no secrets.
- **Guardrails after generation, not instead of it.** The prompt asks for citations; the
  guardrail layer verifies them. Models drift, prompts get edited; validation does not.

## Licence

MIT. The bundled *Relativity* text is public domain (Project Gutenberg #30155); see
[`data/samples/SOURCES.md`](data/samples/SOURCES.md).
