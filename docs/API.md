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
  "chunks": 168,
  "db": "ok"
}
```

`status` reflects the **store**, not the model provider: it is `degraded` only when the
document/chunk counts cannot be read, in which case `db` is `"error"` and both counts are `0`.
A deployment running on the offline engine (no key, or `OFFLINE_MODE=true`) reports
`status: "ok"` with `gemini_enabled: false` and `embedder: "hashing"` — the offline engine is a
supported mode, not a fault. The current handler returns HTTP `200` even when `db` is
`"error"`; see *Known inconsistencies* at the end.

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
      "size_bytes": 185555,
      "pages": 34,
      "chunk_count": 168,
      "created_at": "2026-12-21T09:14:02Z",
      "source": "sample",
      "status": "ready"
    }
  ],
  "total_chunks": 168
}
```

`source` is `upload` or `sample`. `status` is `ready` for anything indexed; `processing` and
`failed` exist in the schema but ingestion is synchronous, so a document is only listed once
it is fully indexed.

`title` is derived from the file: the first heading, else the first non-empty line, else a
title-cased filename stem. It is only as good as the document's opening line — the bundled
plain-text *Relativity* file, for instance, opens with a cover page and is therefore titled
`cover`.

## `POST /api/documents`

`multipart/form-data`, field `file`. Accepted: `.pdf .txt .md .markdown .html .htm .docx`.

| Status | Meaning |
|---|---|
| 201 | Indexed; body is the document object |
| 400 | No filename, empty file, unreadable content, or an unsupported extension |
| 409 | *(not used)* — a duplicate upload returns 201 with the existing record |
| 413 | Larger than `MAX_UPLOAD_MB` |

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
those rows). `404` if the id is unknown. The uploaded bytes in `UPLOAD_DIR` are **not** removed.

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

`question` is 1–4000 characters and is stripped; the server additionally truncates it to
`MAX_QUESTION_CHARS` (default 2000) rather than rejecting it. `top_k` is 1–20. A blank or
whitespace-only question is rejected by request validation before the handler runs.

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
- `refused=true` — the document does not contain the answer; the answer is the fixed refusal
  sentence and `grounded` is `false`.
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
  "candidates": 20,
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
them if the answer cited nothing), with 240-character snippets — narrower than the 400-character
snippet on the `POST /api/chat` response. `404` if the id is unknown.

## `POST /api/feedback`

```json
{ "message_id": "7d02…", "rating": "up", "comment": "cited the right chapter" }
```

```json
{ "ok": true }
```

`rating` is `up` or `down`; `comment` is optional (max 2000 characters). An unknown
`message_id` returns `400`.

---

## Errors

Non-2xx responses use FastAPI's shape plus a `code`:

```json
{ "detail": "Unsupported file type .exe. Supported types: .docx, .htm, .html, .markdown, .md, .pdf, .txt.", "code": "bad_request" }
```

| Status | `code` | When |
|---|---|---|
| 400 | `bad_request` | Empty upload, unreadable document, unsupported extension, unknown sample name, feedback for an unknown message |
| 404 | `not_found` | Unknown document, conversation or sample |
| 413 | `payload_too_large` | Upload over `MAX_UPLOAD_MB` |
| 422 | `validation_error` | Schema violation: missing/blank/oversized `question`, `top_k` out of range, bad `rating` |
| 500 | `internal_error` | Unexpected server error (details logged, never returned) |
| 503 | `service_unavailable` | The answering pipeline raised (retrieval, generation or persistence) |

## Known inconsistencies

These are code bugs, not intended behaviour; they are listed here so a client is not surprised.
Each is being fixed in the backend.

| Endpoint | Today | Intended |
|---|---|---|
| `POST /api/documents` | Unsupported extension ⇒ `415 unsupported_media_type` | matches |
| `POST /api/chat` | Blank/whitespace question ⇒ `400 bad_request` | matches |
| `GET /api/health` | Dead store ⇒ `200` with `status:"degraded"`, `db:"error"` | `503` with the same body |
| `POST /api/chat` vs `GET /api/conversations/{id}` | Different citation lists (all retrieved vs cited-only) and snippet lengths for the same turn | One list, one snippet length |
| `POST /api/chat`, `POST /api/chat/stream` | Offline (keyless) answers report `degraded:false` | `degraded:true`, matching the extractive engine |
