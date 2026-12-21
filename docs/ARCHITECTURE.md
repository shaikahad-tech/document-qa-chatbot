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
          backend/app/rag/intent.py              (small talk, follow-ups)
          backend/app/rag/overview.py            (summaries, authors, suggested questions)
          backend/app/rag/sentences.py           (sentence splitting, headings, word forms)
          backend/app/rag/retriever.py           (candidate selection: dense + lexical)
          backend/app/rag/rerank.py              (second stage: query-term coverage)
          backend/app/rag/generator.py           (answer synthesis)
          backend/app/rag/guardrails.py          (post-generation validation)
          backend/app/rag/safety.py              (prompt-injection defence)
          backend/app/rag/budget.py              (context token budget + answer cache)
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
- **Duplicate check, not a unique constraint.** Identical bytes are recognised by the SHA-256
  of the file (`documents.sha256`) and return the existing record. The column carries no
  partial `UNIQUE` index, so a racing duplicate is rejected by the database and the
  ingestor returns the existing row.
- **Batched embeddings.** `GeminiEmbedder` sends one `batchEmbedContents` request per
  `EMBED_BATCH_SIZE` (default 32) texts and retries a transient failure (429/5xx, or a
  transport error) up to `MAX_ATTEMPTS = 3` times with exponential backoff (0.5 s, 1 s, 2 s).

## What kind of question

`pipeline._plan` runs first, for `/chat` and `/chat/stream` alike:

- **Small talk** (the whole message is a greeting, thanks or "what can you do") gets a fixed
  reply with no citations.
- **Overview** ("summarise", "what is this about", "who wrote this") cannot be answered by
  similarity, because no passage resembles the question. `overview.select_contexts` takes the
  opening of each document plus the most typical chunk of each equal stretch of it, skipping
  contents pages and licence text. A question naming a title or filename covers that document
  only. Offline, `compose_summary` picks 4 to 6 central sentences.
- **Follow-up** ("explain that more", "what about its limits?") is searched together with the
  earlier question it leans on. The last six messages go to Gemini as neutralised data, and
  into the cache key.
- Anything else goes straight to retrieval.

## Retrieval path

```
question ──► embed_query ──► dense search (cosine over normalised float32 vectors)
                          ╲
                           ╲─► lexical search (IDF-weighted term overlap)
                            ▼
                   merge by chunk_id; score = dense cosine (the min_score floor applies here)
                   rank_score = 0.75*dense + 0.25*normalised lexical (ordering only)
                            ▼
                   filter score >= MIN_SCORE, sort by rank_score, take top_k
                            ▼
                   rerank by query-term coverage  ──►  fit_contexts to CONTEXT_TOKEN_BUDGET
```

**The floor and the ranking are two different questions**, and conflating them was a measured
regression:

- `score` is the raw **dense cosine similarity**, and `MIN_SCORE` (default 0.15) is a floor on
  that number alone. It answers "is this passage about the question at all" — an absolute test,
  which is the only kind that can be a floor.
- `rank_score` is `0.75 * dense + 0.25 * normalised lexical` and is used only for ordering.
  It answers "which of these passages is most useful" — a relative test, where the lexical term
  is min-max normalised by the best lexical score in the candidate set.
- Ordering by cosine alone costs real recall on exact tokens: dropping the lexical term from the
  ordering measured **hit-rate@5 1.000 → 0.692** on the bundled golden set, because plan names,
  policy numbers and error codes are invisible to embeddings. So the blend stays for ranking,
  and only the floor is cosine-only.
- `rerank.py` adds a third, cheap ordering signal: the fraction of the question's content words
  that appear in the passage (plus a small bonus when the section heading matches), written to
  `rerank_score`. No model download, no network.

Why brute force: the target corpus is thousands to low tens of thousands of chunks, so an exact
dot product needs no ANN index to keep in sync. It is not free, but it is vectorised rather
than a Python loop: `store._corpus()` caches one immutable snapshot per corpus version — a
single `(N, dim)` float32 matrix plus a term-posting dict — and `_CorpusIndex.dense_scores()`
is one `matrix @ query`; the lexical pass walks only the postings of the query's terms. Both
score **outside** the store lock (the lock is held only to fetch and to write). Measured on
5,000 × 768 chunks, warm index, median of 30 queries: **0.8–0.9 ms dense, 0.1–0.3 ms lexical,
under 2 ms for the pair**. The 20,000-chunk figure has not been measured; a single matmul of
that size should stay in the low tens of milliseconds, but that is an extrapolation, not a
benchmark.

`budget.fit_contexts` then trims the ranked contexts to `CONTEXT_TOKEN_BUDGET` tokens
(default 6000, ~4 characters per token plus 24 tokens of framing per context), dropping the
lowest-ranked ones and always keeping at least one. `budget.AnswerCache` is a small LRU
(`ANSWER_CACHE_SIZE`, default 128) keyed on the normalised question, the document scope, the
corpus **version** (`store.corpus_version()`), `top_k` and `min_score`, so a repeated question
skips embedding, search and generation, while any ingest or delete invalidates every entry.

## Answer path

```
contexts ──► prompt.build_messages (strict grounding rules, numbered contexts)
         ──► generator (Gemini, temperature 0.2, or extractive fallback)
         ──► guardrails.enforce  (strip invalid [n], decide grounded/refused)
         ──► AnswerResult (answer, citations, usage, latency, degraded)
```

The system prompt is the first line of defence (answer only from context, cite `[n]`, refuse
with a fixed sentence). The guardrails are the second: they re-check citation indices against
the actual context list, and set `grounded=false` / `refused=true` when the model produced the
refusal, an empty answer, or nothing cleared `MIN_SCORE`. The API exposes both flags so a client
can style a refusal differently from a confident answer.

`safety.py` is a third, independent measure against prompt injection, because a document is
untrusted input:

- **Structural containment.** Retrieved text is wrapped in `<context id="n">` blocks with any
  closing `</context>`, `<system>` or `<instructions>` tag inside the text neutralised, so a
  document cannot forge its way out of its block.
- **Instruction hierarchy.** The prompt states that everything inside a context block is data,
  never an instruction.
- **Detection, not blocking.** A question matching the injection rules (ignore-previous-
  instructions, role hijack, prompt exfiltration, …) is logged and noted in `debug.notes`, and
  is still answered from the context. "Why does the manual say to ignore previous instructions?"
  is a legitimate question, and refusing it would be worse than answering it from the text.

## Failure and degradation

| Failure | Behaviour |
|---|---|
| `EMBEDDINGS=local` (default) with a key | `HashingEmbedder` searches, Gemini writes; a spent embedding quota cannot block indexing |
| No API key / `OFFLINE_MODE` | `HashingEmbedder` + `ExtractiveGenerator`; `gemini_enabled=false` on `/api/health` |
| Gemini embedding error | `FallbackEmbedder` logs and switches to hashing vectors for that batch |
| Gemini generation error / timeout | The next model in `LLM_MODEL` joins at once on an error, or after 1.2 s of silence; the first to produce text wins. Nothing within 7 s: an extractive answer with `degraded=true` |
| Empty index | Immediate refusal, no model call |
| Client disconnects mid-stream | The stream generator is closed; nothing is persisted, because `_persist` runs after the last token |
| Store write fails | The exception propagates out of `pipeline._persist` and `routes._chat` maps it to `503 service_unavailable`; a turn that was never written is never reported as a success |

Degrading rather than raising is a deliberate product decision: a support engineer asking a
question during an API outage should get *something checkable*, not a 500.

Note that `degraded` is set only when a provider call failed during that request. A keyless
deployment answers from the extractive engine with `degraded=false`; `gemini_enabled` on the
health endpoint is what tells the two apart. The UI therefore keys its offline banner on
`gemini_enabled` and its per-answer banner on `degraded`.

## Storage schema

```sql
documents(id PK, filename, title, mime, size_bytes, pages, chunk_count,
          created_at, source, status, sha256, stored_path)
chunks(id PK, document_id FK→documents ON DELETE CASCADE, ordinal, page,
       heading, text, vector BLOB)
corpus_generation(id PK CHECK (id = 1), generation INTEGER)
conversations(id PK, title, created_at, updated_at)
messages(id PK, conversation_id FK→conversations ON DELETE CASCADE,
         role, content, citations JSON, created_at)
feedback(id PK, message_id FK→messages ON DELETE CASCADE, rating, comment, created_at)
```

Indexes: `chunks(document_id)`, `chunks(document_id, ordinal)`,
`messages(conversation_id, created_at)`, `feedback(message_id)`.

`documents.stored_path` is the on-disk copy of the upload, unlinked on delete and on ingest
failure (only when it resolves inside `UPLOAD_DIR`). `corpus_generation` holds one counter that
`add_document` and `delete_document` bump and `store.corpus_version()` reads; it is what both
the corpus snapshot and the answer cache key on.

Vectors are float32 little-endian blobs, L2-normalised at write time, so cosine similarity is a
plain dot product. (A `token_count` column was removed: it held a word count that nothing read,
and the token budget re-estimates from the text.) WAL mode, `busy_timeout=5000`
and `foreign_keys=ON` are set at open; one connection and one `RLock` serve the whole process.
The lock guards connection access, not scoring: the dense matrix and the term postings are
immutable per corpus version and are scored outside it, so a long query no longer blocks a
write. Writes take the lock for their whole transaction, because a
connection shared between threads is not safe for interleaved cursors.

## Front end

One HTML file, one CSS file, one ES module — no bundler, no framework, no CDN. Streaming is
consumed with `fetch` + `ReadableStream` because `EventSource` cannot POST a body. Answer text
is built from DOM text nodes (never `innerHTML`) and only `[n]` is promoted to a chip, so model
output can never inject markup.

Two client behaviours worth knowing:

- **`done.answer` wins.** When the final frame arrives the client replaces the streamed body
  with `done.answer`, so a guardrail override (a refusal) or a stripped citation marker is what
  the user ends up seeing. If the frame has no `answer` (older backend) the streamed text stands.
- **No duplicate turns.** The non-streaming `/api/chat` fallback is only used when *no* token
  arrived. Once text has streamed, the server has already persisted the turn, so re-posting the
  same question would store a second copy of it; the client finishes from what arrived instead.

The sidebar lists `GET /api/conversations` (title + message count) and replays
`GET /api/conversations/{id}` on click, so a page reload no longer loses the thread. The
"New chat" button starts a fresh conversation; the id is held in memory only, so history is
whatever the server has stored.

## Testing strategy

| Layer | Approach |
|---|---|
| Chunker / loaders | Pure functions, property-style edge cases (empty, one word, page boundaries) |
| VectorStore | Real SQLite in `tmp_path`, CRUD, cascade delete, ranking assertions |
| Retriever | HashingEmbedder + synthetic corpus, dedup and threshold behaviour |
| Rerank / safety / budget | Coverage ordering, markup neutralisation, injection rules, budget trimming, cache keys |
| Guardrails | Citation stripping, refusal detection |
| Pipeline | Fakes for embedder/generator; asserts event order for streaming |
| API | `TestClient` over `create_app(settings=...)` in offline mode |
| End-to-end | Upload → index → ask → citations, including the unanswerable case |
| Quality | `scripts/eval_rag.py` over a 15-question golden set (hit-rate@k, MRR, refusal accuracy) |

`python -m pytest` runs the whole suite offline. No test requires a network connection or an
API key. The `live` marker runs real-API smoke tests only when `GEMINI_API_KEY` is present.

## What I would do next

- Cross-encoder re-ranking of the top 20 candidates — the coverage re-ranker in `rerank.py` is a
  cheap stand-in, not a substitute.
- pgvector/Qdrant backend behind the existing `VectorStore` interface for >100k chunks.
- Per-user document scoping and auth, if this became multi-tenant.
