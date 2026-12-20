# Runbook

Everything here is verified on this machine, in this order. If a step does not behave as
described, that is a bug — not a "try again".

## 1. First run

```bash
cd document-qa-chatbot
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then edit GEMINI_API_KEY
python -m uvicorn backend.app.main:app --reload --port 8000
```

Open <http://127.0.0.1:8000>. The sidebar shows a health chip: **Gemini live** or
**offline fallback**. Click *Load sample document*, then ask something the document answers.

```bash
make install   # same as above, plus .env
make run       # no --reload
make test      # 377 tests, no network needed
make eval      # offline retrieval-quality report
```

## 2. What "slow" looks like, and why

Measured on the bundled 8-chunk handbook with a live key:

| step | time | note |
|---|---|---|
| Ingest (8 chunks, batched embeddings) | **1.4 s** | one `batchEmbedContents` call per batch of 32 |
| Ingest the 31k-word book (~190 chunks) | **10–20 s** | six batches; one-time per document |
| Chat, warm upstream | **5–6 s** | retrieval ~0.4 s, generation ~5 s |
| Chat, cold or rate-limited upstream | **up to 80 s** | the first `generateContent` can take the full per-call timeout, then one retry succeeds |

So a first question after a period of inactivity can take a minute. It is the model call, not
the app: retrieval is sub-second and the SQLite store is local. If you need it snappier:

```bash
REQUEST_TIMEOUT=25   # give up sooner and retry, instead of waiting on a stalled call
LLM_MODEL=gemini-flash-lite-latest
```

The UI streams, so a slow answer starts rendering as soon as the first token arrives. The
non-streaming `/api/chat` waits for the whole answer — prefer the UI or `/api/chat/stream`
for interactive use.

## 3. Offline mode

No key, no network, no problem:

```bash
OFFLINE_MODE=true python -m uvicorn backend.app.main:app --port 8000
```

Retrieval, citations, conversations and the whole UI work; answers are extracted verbatim
from the document rather than paraphrased, and `degraded` is `false` (it flags a mid-request provider failure); `gemini_enabled: false` is what identifies the offline engine. This is
also how the test suite runs, so CI needs no secrets.

## 4. Common problems

| Symptom | Cause | Fix |
|---|---|---|
| Health chip says *offline fallback* with a key set | key blank/whitespace, or `OFFLINE_MODE=true` | check `.env`, restart |
| `415 Unsupported file type` | extension not in `.pdf .txt .md .markdown .html .htm .docx` | convert, or upload the text |
| `413` | file over `MAX_UPLOAD_MB` (10) | raise the cap or split the file |
| `400 … no extractable text` | scanned PDF with no text layer | OCR it first |
| Every answer is the refusal sentence | nothing indexed, or nothing scored above `MIN_SCORE` | load a document; lower `MIN_SCORE` |
| Answers look terse and quote-heavy | offline extractive engine | set a key, or check the health chip |
| `503 … temporarily unavailable` | model provider error after retries | retry; check `GEMINI_API_KEY` quota |
| Port already in use | another server | `--port 8001` |

## 5. Checking the installation is healthy

```bash
curl -s localhost:8000/api/health | jq
curl -s localhost:8000/api/samples | jq '.samples[].name'
curl -s -X POST localhost:8000/api/documents/sample \
     -H 'content-type: application/json' -d '{"name":"relativity"}' | jq '.title, .chunk_count'
curl -s -X POST localhost:8000/api/chat -H 'content-type: application/json' \
     -d '{"question":"What is the principle of equivalence?"}' | jq '.answer, .grounded'
```

`gemini_enabled: true` and `embedder: "gemini"` mean the live path is active.

## 6. Docker

```bash
docker build -t document-qa-chatbot .
docker run --rm -p 8000:8000 --env-file .env \
  --user "$(id -u):$(id -g)" \
  -v "$PWD/data:/app/data" document-qa-chatbot
```

The image runs as a non-root user, keeps `data/` on a volume so documents survive a restart,
and has a `HEALTHCHECK` against `/api/health`.
