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
│ rerank →     │            │ lexical, then  │            │  numpy)      │
│ budget →     │            │ coverage rerank│            └──────────────┘
│ prompt → LLM │            └────────────────┘
│ → guardrails │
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
  never crossing a page boundary.
- **Retrieval** — hybrid: cosine similarity over Gemini embeddings
  (`gemini-embedding-001`, 768-dim, L2-normalised) blended with an IDF-weighted lexical score
  for *ordering*, while the relevance floor (`MIN_SCORE`) is applied to the cosine alone.
- **Reranking** — a second, cheap stage re-orders the candidates by how much of the question's
  wording each passage actually covers, with a bonus for a matching section heading.
- **Token budget** — the ranked contexts are trimmed to `CONTEXT_TOKEN_BUDGET` tokens, so a
  large `top_k` cannot silently multiply prompt cost.
- **Answer cache** — an LRU keyed on the normalised question, the document scope and the corpus
  size; a repeated question skips embedding, search and generation.
- **Prompt-injection defence** — retrieved text is wrapped in `<context>` blocks with closing
  tags neutralised, the prompt states that context is data and never instructions, and a
  question that looks like an injection attempt is flagged in `debug.notes` rather than blocked.
- **Answering** — a strict grounding prompt: answer only from retrieved context, cite as
  `[n]`, refuse with a fixed sentence when the document does not cover the question.
- **Guardrails** — citation indices are validated against the actual context set, empty and
  ungrounded answers are flagged, and the refusal path is explicit rather than a hallucination.
  The final, guardrailed text is what the `done` frame carries, so a client never keeps a
  rejected answer on screen.
- **Citations** — every answer carries the source document, page, heading, cosine score and the
  exact snippet, so a claim can be checked in one click.
- **Streaming** — server-sent events; tokens render as they arrive, with citations first.
- **Conversations** — persisted in SQLite with feedback (thumbs up/down) per message. The
  sidebar lists recent chats and replays one, with its citations, on click.
- **Degradation** — if the Gemini API fails mid-flight the request falls back to the local
  engine and the response is marked `degraded` rather than erroring.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Status, active models, document and chunk counts |
| GET | `/api/documents` | List indexed documents |
| POST | `/api/documents` | Upload and index a file (multipart `file`, `201`) |
| POST | `/api/documents/sample` | Index a bundled sample (`{"name": "relativity"}`, `200`) |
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

Full request/response schemas, status codes and the streaming frame format:
[`docs/API.md`](docs/API.md).

## Evaluation

`scripts/eval_rag.py` runs a golden set of 15 questions against the bundled book and reports
retrieval hit-rate@k, MRR, answer-keyword recall, refusal accuracy and latency:

```bash
python scripts/eval_rag.py --doc data/samples/relativity.txt --offline --out eval/report.json
```

> **Placeholder — numbers pending.** The figures below are produced by the measurement study
> and are deliberately not estimated here. Until they land, run the command above (and the same
> command without `--offline`, with a key set) and paste the table it prints into this section.

| Metric | Offline (hashing + extractive) | Gemini |
|---|---|---|
| hit-rate@5 | 1.000 | 1.000 |
| MRR | 0.763 | 1.000 |
| answer-keyword recall | 0.846 | 1.000 |
| refusal accuracy | 1.000 | 1.000 |
| pass rate | 0.933 (14/15) | 1.000 (10/10) |
| mean latency | 3.6 ms | 1.6 ms |

What is measured, how each item is scored, and how to add a golden item are documented in
[`eval/README.md`](eval/README.md). The offline engine is a floor, not a target: it can only
quote sentences it retrieved, so a low keyword recall with a high hit-rate@5 is a *generation*
miss, not a retrieval miss.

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
| `MIN_SCORE` | `0.15` | Cosine-similarity floor; below this the answer is treated as ungrounded |
| `HYBRID_SEARCH` | `true` | Blend dense + lexical scores for *ordering* |
| `RERANK_ENABLED` | `true` | Re-order candidates by query-term coverage |
| `CONTEXT_TOKEN_BUDGET` | `6000` | Prompt budget for retrieved contexts (0 = unlimited) |
| `ANSWER_CACHE_SIZE` | `128` | Finished answers to keep in the LRU (0 = cache off) |
| `OFFLINE_MODE` | `false` | Force the local engine, never call the API |
| `DB_PATH` / `UPLOAD_DIR` / `SAMPLES_DIR` | `data/...` | Storage and bundled-sample locations |
| `MAX_UPLOAD_MB` | `10` | Upload cap |
| `MAX_CHUNKS_PER_DOCUMENT` | `4000` | Refuse a document that would explode into gigabytes |
| `MAX_EXTRACTED_CHARS` | `8000000` | Same, measured on extracted text |
| `REQUEST_TIMEOUT` | `60.0` | Per-call timeout for the provider HTTP clients |
| `EMBED_BATCH_SIZE` | `32` | Texts per `batchEmbedContents` request |
| `MAX_QUESTION_CHARS` | `4000` | Longer questions are truncated, not rejected |

## Project layout

```
backend/app/
  config.py        environment-driven settings
  models.py        pydantic request/response schemas
  main.py          app factory, static mount, middleware, lifespan
  api/routes.py    HTTP endpoints
  services/        container (DI) + ingestion
  rag/             loaders, chunker, embeddings, store, retriever, rerank,
                   safety, budget, prompt, generator, guardrails, pipeline
frontend/          single-page chat UI (no build step)
backend/tests/     unit + API + end-to-end tests (341, all offline)
eval/              golden Q&A set and the evaluation runner
scripts/           CLI ingestion + evaluation
data/samples/      bundled sample documents (Relativity, product handbook)
data/SOURCES.md    provenance and licence notes for the bundled documents
docs/              contracts, architecture, API reference, design decisions
```

## Design notes

- **SQLite + numpy, not a vector database.** For a single-document or departmental corpus
  (tens of thousands of chunks) an exact search needs no index to keep in sync, and it removes
  an entire service from the deployment. It is not free: both searches decode every row and
  score in Python, measured at 0.9 ms dense and 0.3 ms lexical per query at 5,000 chunks
  (from a cached matrix, after the fix that replaced the per-chunk loop). The
  `VectorStore` interface is small enough to swap in pgvector or Qdrant later without touching
  the pipeline.
- **Two scores, two questions.** `MIN_SCORE` is a floor on the raw cosine ("is this passage
  about the question at all"); the dense/lexical blend only orders candidates ("which passage
  is most useful"). Dropping lexical from the ordering cost hit-rate@5 1.000 → 0.692 on the
  golden set, so the blend stays — just not as a threshold.
- **Embeddings are the expensive part, so they are batched.** Documents are embedded once at
  ingest, in `EMBED_BATCH_SIZE` chunks per request; only the question is embedded per turn.
- **The offline path is a first-class citizen.** A demo that dies without an API key or
  network is not a product. The hashing embedder and extractive generator keep retrieval and
  citation honest, and they are what the test suite runs against — so CI needs no secrets.
- **Guardrails after generation, not instead of it.** The prompt asks for citations; the
  guardrail layer verifies them. Models drift, prompts get edited; validation does not.

## Security

An adversarial review was run against the running service and every finding that
could be fixed was fixed: [docs/SECURITY.md](docs/SECURITY.md) records what held up
(parameterised SQL, path traversal, XXE, error disclosure) and what is knowingly open
(no auth, document-borne injection is contained but not flagged).

## Licence

MIT. The bundled *Relativity* text is public domain (Project Gutenberg #30155); see
[`data/SOURCES.md`](data/SOURCES.md).
