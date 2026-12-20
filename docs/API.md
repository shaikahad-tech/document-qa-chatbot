# API reference

Base URL: `http://127.0.0.1:8000`. All endpoints are JSON unless stated otherwise.
Interactive schema: `/docs` (Swagger UI) and `/redoc`.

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

`status` is `degraded` when the app is running on the offline engine.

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

## `POST /api/documents`

`multipart/form-data`, field `file`. Accepted: `.pdf .txt .md .markdown .html .htm .docx`.

| Status | Meaning |
|---|---|
| 201 | Indexed; body is the document object |
| 400 | Empty file or unreadable content |
| 409 | *(not used)* — duplicates return 201 with the existing record |
| 413 | Larger than `MAX_UPLOAD_MB` |
| 415 | Unsupported extension |

```bash
curl -s -X POST http://127.0.0.1:8000/api/documents -F file=@data/samples/relativity.txt
```

## `POST /api/documents/sample`

```json
{ "name": "relativity" }
```

Indexes a bundled sample. Returns the document object.

## `GET /api/samples`

```json
{
  "samples": [
    {
      "name": "relativity",
      "title": "Relativity: The Special and General Theory",
      "description": "Albert Einstein, 1916 — public domain",
      "ingested": true
    }
  ]
}
```

## `DELETE /api/documents/{id}`

```json
{ "deleted": true }
```

Deletes the document, its chunks and its vectors in one transaction. `404` if unknown.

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
      "score": 0.83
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

Flags:

- `grounded=false` — the answer is a refusal or nothing cleared `MIN_SCORE`.
- `refused=true` — the document does not contain the answer; the answer is the fixed refusal
  sentence.
- `degraded=true` — produced by the offline extractive engine instead of the LLM.

`include_debug: true` adds a `debug` object with the retrieval strategy, embedder name,
candidate count and the score list.

## `POST /api/chat/stream`

Same request body. Response is `text/event-stream`:

```
data: {"type":"citations","citations":[…]}

data: {"type":"token","text":"The constancy"}

data: {"type":"token","text":" of the speed"}

data: {"type":"done","grounded":true,"usage":{…},"message_id":"7d02…","conversation_id":"a91b…","latency_ms":1420}

data: [DONE]
```

Frame order is guaranteed: exactly one `citations` frame, then zero or more `token` frames,
then one `done` frame, then the sentinel.

---

## `GET /api/conversations`

```json
{ "conversations": [ { "id": "a91b…", "title": "Why does the speed of light…", "created_at": "…", "message_count": 4 } ] }
```

## `GET /api/conversations/{id}`

Returns the conversation with its messages, each carrying the citations that were shown.

## `POST /api/feedback`

```json
{ "message_id": "7d02…", "rating": "up", "comment": "cited the right chapter" }
```

```json
{ "ok": true }
```

---

## Errors

Non-2xx responses use FastAPI's shape plus a `code`:

```json
{ "detail": "Unsupported file type: .exe", "code": "unsupported_media_type" }
```

| Status | When |
|---|---|
| 400 | Blank question, empty upload, unreadable document |
| 404 | Unknown document / conversation |
| 413 | Upload over the size cap |
| 415 | Unsupported extension |
| 422 | Schema validation failure |
| 500 | Unexpected server error (details logged, not returned) |
