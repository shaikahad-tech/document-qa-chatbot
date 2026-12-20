# API reference

Base URL: `http://127.0.0.1:8000`. All endpoints are JSON unless stated otherwise.
Interactive schema: `/docs` (Swagger UI) and `/redoc`. The wire schemas are the pydantic
models in `backend/app/models.py`; this document describes what the handlers actually do.

---

## `GET /api/health`

```json
{
  "status": "ok",
  "version": "1.0.0",
  "llm_model": "gemini-flash-latest",
  "embed_model": "gemini-embedding-001",
  "embedder": "gemini",
  "gemini_enabled": true,
  "documents": 1,
  "chunks": 189,
  "db": "ok"
}
```

`status` reflects the **store**, not the model provider: it is `degraded` only when the
document/chunk counts cannot be read, in which case `db` is `"error"` and both counts are `0`.
A dead store is not a healthy service, so the handler returns HTTP **503** in that case, with
the same body.

A deployment running on the offline engine (no key, or `OFFLINE_MODE=true`) reports
`status: "ok"` with `gemini_enabled: false` and `embedder: "hashing"` — the offline engine is a
supported mode, not a fault.

---

## `GET /api/documents`

```json
{
  "documents": [
    {
      "id": "0f1c…",
      "filename": "relativity.txt",
      "title": "Relativity: The Special and General Theory",
      "mime": "text/plain",
      "size_bytes": 186905,
      "pages": 87,
      "chunk_count": 189,
      "created_at": "2026-12-21T09:14:02Z",
      "source": "sample",
      "status": "ready"
    }
  ],
  "total_chunks": 189
}
```

(The figures above are the bundled `relativity.txt`: 186,905 bytes, 87 pages, 189 chunks.)

`source` is `upload` or `sample`. `status` is `ready` for anything indexed; `processing` and
`failed` exist in the schema but ingestion is synchronous, so a document is only listed once
it is fully indexed.

`title` is derived from the file: the first heading, else the first non-front-matter line,
else a title-cased filename stem. Front-matter artefacts (`cover`, `contents`, bare page
numbers) and very short lines are skipped, so the bundled plain-text *Relativity* file — whose
first line is `cover` — is titled `Relativity: The Special and General Theory`.

## `POST /api/documents`

`multipart/form-data`, field `file`. Accepted: `.pdf .txt .md .markdown .html .htm .docx`.

| Status | Meaning |
|---|---|
| 201 | Indexed; body is the document object |
| 400 | No filename, empty file, or unreadable content |
| 409 | *(not used)* — a duplicate upload returns 201 with the existing record |
| 413 | Larger than `MAX_UPLOAD_MB` (default 10 MB) |
| 415 | Extension not in `.pdf .txt .md .markdown .html .htm .docx` (`code: unsupported_media_type`) |

Duplicates are detected by the SHA-256 of the bytes: re-uploading an identical file returns the
existing document record instead of indexing it twice.

```bash
curl -s -X POST http://127.0.0.1:8000/api/documents -F file=@data/samples/relativity.txt
```

## `POST /api/documents/sample`

```json
{ "name": "relativity" }
```

Indexes a bundled sample and returns the document object with status **200** (not 201 — only
the upload endpoint creates a client-supplied resource).

| Status | Meaning |
|---|---|
| 200 | Indexed; body is the document object |
| 400 | The name is empty, contains a path separator, or the sample cannot be read |
| 404 | No bundled sample has that name |

## `GET /api/samples`

```json
{
  "samples": [
    {
      "name": "product_handbook",
      "title": "Meridian Analytics Platform — Product Handbook",
      "description": "**Version 4.2 · Effective 1 March 2026 · Owner: Platform Product Group** This handbook is the single source of truth…",
      "ingested": false
    }
  ]
}
```

Samples are every file with a supported extension in `SAMPLES_DIR` (default `data/samples`).
`title` and `description` are derived from the first page of the file, so they are only as good
as the document's opening lines — `description` is raw text, Markdown emphasis and all, and a
client should flatten it before display. Provenance and licence notes are not samples: they
live in `data/SOURCES.md`, outside `SAMPLES_DIR`, so they are never offered for ingestion.

## `DELETE /api/documents/{id}`

```json
{ "deleted": true }
```

Deletes the document row and, by foreign-key cascade, its chunk rows (vectors are stored on
those rows). `404` if the id is unknown. The uploaded bytes are also unlinked from
`UPLOAD_DIR`, after the resolved path is checked to be inside that directory.

---

## `POST /api/chat`

```json
{
  "question": "Why does the speed of light appear the same to all observers?",
  "document_ids": null,
  "conversation_id": null,
  "top_k": 5,
  "include_debug": false
}
```

`question` is 1–4000 characters and is stripped. The HTTP schema caps it at 4000 and the
pipeline truncates to `MAX_QUESTION_CHARS` (default 4000), so the truncation is unreachable
over HTTP: 3,999 characters returns `200`, 4,001 returns `422`. `top_k` is 1–20. A blank or
whitespace-only question is a `400` from the route, not a validation error.

Response:

```json
{
  "answer": "The constancy of the speed of light is a postulate, not a derived result… [1]",
  "citations": [
    {
      "index": 1,
      "chunk_id": "c3f2…",
      "document_id": "0f1c…",
      "document_title": "Relativity: The Special and General Theory",
      "page": 12,
      "heading": "On the Relativity of Lengths and Times",
      "snippet": "…every ray of light moves in the 'stationary' system…",
      "score": 0.62
    }
  ],
  "conversation_id": "a91b…",
  "message_id": "7d02…",
  "grounded": true,
  "refused": false,
  "degraded": false,
  "latency_ms": 1420,
  "usage": { "prompt_tokens": 1830, "completion_tokens": 140, "total_tokens": 1970, "model": "gemini-flash-latest" },
  "debug": null
}
```

`citation.score` is the **raw cosine similarity** between the question and the passage
(typically 0.3–0.8 for a relevant passage, not a 0–1 confidence). `MIN_SCORE` is a floor on
that same number, so a citation that is returned has always cleared it. Ordering is a separate
signal: passages are ranked by a dense/lexical blend and then by query-term coverage, so the
list order is not the score order.

Flags:

- `grounded=false` — the answer is a refusal, or nothing cleared `MIN_SCORE`.
- `refused=true` — the document does not contain the answer; the answer is a refusal sentence
  and `grounded` is `false`. With nothing indexed at all the answer is a longer variant that
  also tells the caller to upload a document (`"…No documents have been indexed yet, …"`),
  not the plain fixed sentence.
- `degraded=true` — the Gemini call failed during this request and the answer came from the
  offline extractive engine instead. A deployment that has no key at all answers from the
  extractive engine too, but does **not** set `degraded`; use `gemini_enabled` from
  `GET /api/health` to tell the two apart.

`include_debug: true` adds a `debug` object:

```json
{
  "strategy": "hybrid",
  "embedder": "gemini",
  "model": "gemini-flash-latest",
  "candidates": 5,
  "top_k": 5,
  "min_score": 0.15,
  "scores": [0.62, 0.58, 0.41, 0.33, 0.21],
  "latency_ms": 1420,
  "notes": ["retrieval_ms=41", "generation_ms=1370", "total_ms=1420"]
}
```

`notes` is the pipeline's own log of a turn: retrieval/generation/total timings, guardrail
actions ("removed 1 citation marker(s) outside 1..5"), cache hits ("served from answer cache")
and any prompt-injection flags raised by the question.

## `POST /api/chat/stream`

Same request body. Response is `text/event-stream`:

```
data: {"type":"citations","citations":[…]}

data: {"type":"token","text":"The constancy"}

data: {"type":"token","text":" of the speed"}

data: {"type":"done","answer":"The constancy of the speed of light … [1]","grounded":true,"refused":false,"degraded":false,"usage":{"prompt_tokens":1830,"completion_tokens":140,"total_tokens":1970,"model":"gemini-flash-latest"},"message_id":"7d02…","conversation_id":"a91b…","latency_ms":1420}

data: [DONE]
```

Frame order is guaranteed: exactly one `citations` frame, then zero or more `token` frames,
then one `done` frame, then the sentinel. On a pipeline failure the stream emits
`{"type":"error","detail":"…"}` before the sentinel; the turn may already have been persisted,
so a client must not re-send the question.

`done.answer` is the **final, guardrailed** text and is authoritative: a client should replace
whatever it streamed with it. That is how a guardrail override becomes visible — if the
guardrail rejects the answer, the tokens already sent remain on the wire but `done.answer` is
the refusal sentence — and how a stripped citation marker disappears from the transcript.
`done.refused` and `done.degraded` carry the same meanings as on `POST /api/chat`.

---

## `GET /api/conversations`

```json
{ "conversations": [ { "id": "a91b…", "title": "Why does the speed of light…", "created_at": "…", "message_count": 4 } ] }
```

Most recently active first. `title` is derived from the first question of the conversation
(60 characters, with an ellipsis).

## `GET /api/conversations/{id}`

Returns the conversation with its messages in chronological order:

```json
{
  "id": "a91b…",
  "title": "Why does the speed of light…",
  "created_at": "…",
  "messages": [
    { "id": "1a…", "role": "user", "content": "Why does…", "citations": [], "created_at": "…" },
    { "id": "7d02…", "role": "assistant", "content": "…", "citations": [ … ], "created_at": "…" }
  ]
}
```

Each stored assistant message carries only the citations its answer actually referenced (all of
them if the answer cited nothing). Snippets are capped at the same 240 characters
(`pipeline.SNIPPET_CHARS`, plus a trailing `...` when trimmed) as the `POST /api/chat`
response, because both are built by `pipeline.citation_payloads`. `404` if the id is unknown.

## `POST /api/feedback`

```json
{ "message_id": "7d02…", "rating": "up", "comment": "cited the right chapter" }
```

```json
{ "ok": true }
```

`rating` is `up` or `down` (anything else is a `422`); `comment` is optional (max 2000
characters). An unknown `message_id` returns `404 not_found`.

---

## Errors

Non-2xx responses use FastAPI's shape plus a `code`:

```json
{ "detail": "Unsupported file type .exe. Supported types: .docx, .htm, .html, .markdown, .md, .pdf, .txt.", "code": "unsupported_media_type" }
```

| Status | `code` | When |
|---|---|---|
| 400 | `bad_request` | Empty upload, missing filename, unreadable document, unknown sample name, blank question |
| 404 | `not_found` | Unknown document, conversation, sample, or feedback `message_id` |
| 413 | `payload_too_large` | Upload over `MAX_UPLOAD_MB`; a non-upload `/api/` body over 1 MB |
| 415 | `unsupported_media_type` | Upload extension outside `.pdf .txt .md .markdown .html .htm .docx` |
| 422 | `validation_error` | Schema violation: missing or oversized `question` (over 4000 characters), more than 50 `document_ids`, `top_k` out of range, bad `rating` |
| 500 | `internal_error` | Unexpected server error (details logged, never returned) |
| 503 | `service_unavailable` | The answering pipeline raised (retrieval, generation or persistence), or `GET /api/health` cannot reach the store |
