# Architecture

## Goals

1. Answer questions **only** from supplied documents, and show where each answer came from.
2. Run with a single command, on one machine, with no external service other than the LLM API.
3. Stay useful when the LLM API is unavailable (offline engine), and be testable without secrets.
4. Keep the retrieval layer replaceable.

## Layers

```
HTTP      backend/app/main.py, backend/app/api/routes.py
Domain    backend/app/rag/pipeline.py            (orchestration)
          backend/app/rag/retriever.py           (candidate selection)
          backend/app/rag/generator.py           (answer synthesis)
          backend/app/rag/guardrails.py          (post-generation validation)
Infra     backend/app/rag/store.py               (SQLite persistence + vector search)
          backend/app/rag/embeddings.py          (Gemini / hashing embedders)
          backend/app/services/ingest.py         (file → chunks → vectors)
          backend/app/rag/loaders.py             (format decoding)
Config    backend/app/config.py, backend/app/models.py
```

Dependencies point downwards only. `container.py` is the single composition root: it is the
only place that names concrete classes, which is what makes the API tests able to swap in fakes.

## Ingestion path

```
file bytes ──► sha256 duplicate check ──► loader (pypdf / python-docx / BeautifulSoup / plain)
           ──► pages[] ──► chunker (word window, overlap, page+heading provenance)
           ──► chunks[] ──► embedder (batched) ──► vectors[]
           ──► VectorStore.add_document()  (single transaction: document + chunks + vectors)
```

Design points:

- **Page-bounded chunks.** A chunk never spans two PDF pages, so a citation can name one page.
- **Heading carry-over.** Markdown and DOCX headings are attached to every chunk beneath them,
  which materially improves retrieval on structured documents.
- **Atomic write.** Document, chunks and vectors land in one SQLite transaction; a crash
  mid-ingest leaves no half-indexed document.
- **Idempotent.** Identical bytes are recognised by content hash and return the existing record.

## Retrieval path

```
question ──► embed_query ──► dense search (cosine over normalised float32 vectors)
                          ╲
                           ╲─► lexical search (token overlap, IDF-weighted)
                            ▼
                   score = 0.75*dense + 0.25*lexical   (if HYBRID_SEARCH)
                            ▼
                   filter score >= MIN_SCORE, dedup by chunk_id, sort, take top_k
```

Why hybrid: embeddings capture paraphrase but lose exact tokens — error codes, policy
numbers, "INR 0.42 per thousand". The lexical component recovers those. Why brute force: the
target corpus is thousands to low tens of thousands of chunks; a numpy dot product over a
(20000 × 768) float32 matrix is ~15 ms and needs no ANN index to keep in sync.

## Answer path

```
contexts ──► prompt.build_messages (strict grounding rules, numbered contexts)
         ──► generator (Gemini, temperature 0.2, or extractive fallback)
         ──► guardrails.enforce  (strip invalid [n], decide grounded/refused)
         ──► AnswerResult (answer, citations, usage, latency, degraded)
```

The system prompt is the first line of defence (answer only from context, cite `[n]`, refuse
with a fixed sentence). The guardrails are the second: they re-check citation indices against
the actual context list, and set `grounded=false` / `refused=true` when the model produced
the refusal, an empty answer, or nothing scored above `MIN_SCORE`. The API exposes both flags
so a client can style a refusal differently from a confident answer.

## Failure and degradation

| Failure | Behaviour |
|---|---|
| No API key / `OFFLINE_MODE` | `HashingEmbedder` + `ExtractiveGenerator`; `degraded=true` on responses |
| Gemini embedding error | `FallbackEmbedder` logs and switches to hashing vectors for that batch |
| Gemini generation error / timeout | One retry with backoff, then extractive answer, `degraded=true` |
| Empty index | Immediate refusal, no model call |
| Client disconnects mid-stream | Stream generator closed, partial message persisted |

Degrading rather than raising is a deliberate product decision: a support engineer asking a
question during an API outage should get *something checkable*, not a 500.

## Storage schema

```sql
documents(id PK, filename, title, mime, size_bytes, pages, chunk_count,
          created_at, source, status, content_hash UNIQUE)
chunks(id PK, document_id FK→documents ON DELETE CASCADE, ordinal, page,
       heading, text, vector BLOB, tokens)
conversations(id PK, title, created_at)
messages(id PK, conversation_id FK→conversations ON DELETE CASCADE,
         role, content, citations JSON, created_at)
feedback(id PK, message_id FK→messages, rating, comment, created_at)
```

Vectors are float32 little-endian blobs, L2-normalised at write time, so cosine similarity is
a plain dot product. WAL mode; writes serialised behind a lock; reads concurrent.

## Front end

One HTML file, one CSS file, one ES module — no bundler, no framework, no CDN. Streaming is
consumed with `fetch` + `ReadableStream` because `EventSource` cannot POST a body. Answer
text is escaped before the `[n]` markers are turned into chips, so model output can never
inject markup.

## Testing strategy

| Layer | Approach |
|---|---|
| Chunker / loaders | Pure functions, property-style edge cases (empty, one word, page boundaries) |
| VectorStore | Real SQLite in `tmp_path`, CRUD, cascade delete, ranking assertions |
| Retriever | HashingEmbedder + synthetic corpus, dedup and threshold behaviour |
| Guardrails | Citation stripping, refusal detection |
| Pipeline | Fakes for embedder/generator; asserts event order for streaming |
| API | `TestClient` over `create_app(settings=...)` in offline mode |
| End-to-end | Upload → index → ask → citations, including the unanswerable case |
| Quality | `scripts/eval_rag.py` over a 15-question golden set (hit-rate@k, MRR, refusal accuracy) |

No test requires a network connection or an API key. The `live` marker runs real-API smoke
tests only when `GEMINI_API_KEY` is present.

## What I would do next

- Cross-encoder re-ranking of the top 20 candidates (biggest single quality win).
- Query rewriting for conversational follow-ups ("what about the second one?").
- pgvector/Qdrant backend behind the existing `VectorStore` interface for >100k chunks.
- Per-user document scoping and auth, if this became multi-tenant.
- Structured answer caching keyed on (question normalised, corpus version).
