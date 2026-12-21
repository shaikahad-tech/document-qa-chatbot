# Runbook

Everything here was run against this tree. Where a step could not be executed in the
environment that produced this document (no Docker daemon, no `GEMINI_API_KEY`), it says so
instead of quoting a number.

## 1. First run

```bash
cd document-qa-chatbot
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then edit GEMINI_API_KEY
python -m uvicorn backend.app.main:app --reload --port 8000
```

Open <http://127.0.0.1:8000>. The sidebar shows a health chip: **Gemini live** or
**offline fallback**. Add a document with *Add*, then ask something it answers.

```bash
make install   # same as above, plus .env
make run       # no --reload
make test      # no network needed
make eval      # offline retrieval-quality report (writes eval/report.json)
```

## 2. What "slow" looks like, and why

The figures in this table were recorded on a machine with a live key. **They are not
re-measured here** — this environment has no `GEMINI_API_KEY`, so treat them as indicative
orders of magnitude, not as a benchmark:

| step | time | note |
|---|---|---|
| Ingest (8 chunks, batched embeddings) | ~1.4 s | one `batchEmbedContents` call per batch of 32 |
| Ingest the 31k-word book (189 chunks) | ~10–20 s | six batches; one-time per document |
| Chat, warm upstream | ~5–6 s | retrieval is sub-second, generation dominates |
| Chat, cold or rate-limited upstream | up to ~80 s | the first `generateContent` can take the full per-call timeout, then one retry succeeds |

So a first question after a period of inactivity can take a minute. It is the model call, not
the app: retrieval is sub-millisecond to a few milliseconds against the local SQLite store. If
you need it snappier:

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
from the document rather than paraphrased. `degraded` stays `false` — it flags a *mid-request*
provider failure, not a keyless deployment — and `gemini_enabled: false` on `/api/health` is
what identifies the offline engine. This is also how the test suite runs, so CI needs no
secrets.

## 4. Common problems

| Symptom | Cause | Fix |
|---|---|---|
| Health chip says *offline fallback* with a key set | key blank/whitespace, or `OFFLINE_MODE=true` | check `.env`, restart |
| `415 Unsupported file type` | extension not in `.pdf .txt .md .markdown .html .htm .docx .csv .xlsx .pptx` | convert, or upload the text |
| `413` | file over `MAX_UPLOAD_MB` (10) | raise the cap or split the file |
| `400 … no extractable text` | scanned PDF with no text layer | OCR it first |
| Every answer is the refusal sentence | nothing indexed, or nothing scored above `MIN_SCORE` | load a document; lower `MIN_SCORE` |
| Answers look terse and quote-heavy | offline extractive engine | set a key, or check the health chip |
| `503 … temporarily unavailable` | model provider error after retries, or a store write failed | retry; check `GEMINI_API_KEY` quota |
| `503` from `/api/health` with `db: "error"` | the SQLite store is unreachable or corrupt | check `DB_PATH` and its permissions |
| Port already in use | another server | `--port 8001` |

## 5. Checking the installation is healthy

```bash
curl -s localhost:8000/api/health | jq
curl -s -X POST localhost:8000/api/documents \
     -F file=@eval/documents/relativity.txt | jq '.title, .chunk_count'
curl -s -X POST localhost:8000/api/chat -H 'content-type: application/json' \
     -d '{"question":"What is the principle of equivalence?"}' | jq '.answer, .grounded'
```

`gemini_enabled: true` and `embedder: "gemini"` mean the live path is active. The bundled
`relativity.txt` indexes to **189 chunks, 87 pages, 186,905 bytes**.

## 6. Docker

```bash
mkdir -p data/uploads
docker build -t document-qa-chatbot:latest .
docker run --rm -p 8000:8000 --env-file .env \
  --user "$(id -u):$(id -g)" \
  -v "$PWD/data:/app/data" document-qa-chatbot:latest
```

**Why `--user`.** The image runs as `appuser` (uid 10001). A bind mount hands the container the
host's `data/` directory, which is owned by *your* uid — so uid 10001 cannot create
`/app/data/docqa.sqlite3` and the process dies at startup with `PermissionError` /
`unable to open database file`. `--user "$(id -u):$(id -g)"` runs the process as you, which
owns the mount. The equivalent alternatives are to skip the bind mount entirely (the image's
own `/app/data` is writable, but documents are then lost with the container) or to
`sudo chown -R 10001:10001 data` before mounting.

`make docker-run` runs exactly this command.

The image runs as a non-root user, keeps `data/` on a volume so documents survive a restart,
and has a `HEALTHCHECK` against `/api/health` (verified: the health command exits 0 against a
running server). `docker build` and `docker run` themselves could not be executed in the
environment that produced this document — no Docker daemon — so the build is unverified.

## 10 Deploying to Vercel with Neon Postgres

A Vercel function has no writable disk, so the SQLite file and the uploads
directory cannot live there. `DATABASE_URL` switches the store onto a managed
Postgres instead; everything that matters — documents, chunks, vectors, chats
and feedback — is in that database and survives every cold start.

What does **not** survive: the original uploaded file. It is written to `/tmp`,
which is per-instance, so the "Download the original" link disappears once the
instance that received the upload is recycled. Answers, citations and the
reader are unaffected, because they read chunk text from Postgres.

### Steps

1. **Create a Neon project** and copy its pooled connection string. It looks
   like `postgresql://user:password@ep-x-y.region.aws.neon.tech/neondb?sslmode=require`.
2. **Sign in to Vercel** (`npx vercel login`) and link the repository
   (`npx vercel link`).
3. **Set the environment variables** on the Vercel project:

   ```
   npx vercel env add DATABASE_URL production   # the Neon string
   npx vercel env add GEMINI_API_KEY production # from aistudio.google.com/apikey
   npx vercel env add UPLOAD_DIR production     # /tmp/docqa-uploads
   ```

   Attaching Neon from the project's **Storage** tab sets `DATABASE_URL` for
   you, which is easier than copying the string by hand.

   `UPLOAD_DIR` matters: the default is `data/uploads` inside the deployment,
   which is read-only. `/tmp` is the one writable path a function has.

4. **Deploy**: `npx vercel deploy --prod`.

Vercel's FastAPI preset finds the app through `[tool.vercel] entrypoint` in
`pyproject.toml`; there is no separate serverless handler to maintain.

The schema creates itself on first boot — `VectorStore.init_schema` is
idempotent and runs on every start, so there is no migration step.

### Checking the port locally

The Postgres path has its own tests, skipped unless a server is named:

```
docker run -d --name docqa-pg -e POSTGRES_PASSWORD=dev \
    -e POSTGRES_DB=docqa -p 55432:5432 postgres:16-alpine
TEST_DATABASE_URL=postgresql://postgres:dev@127.0.0.1:55432/docqa \
    python -m pytest backend/tests/test_store_postgres.py
```

To run the whole app against it:

```
DATABASE_URL=postgresql://postgres:dev@127.0.0.1:55432/docqa \
    python -m uvicorn backend.app.main:app --port 8001
```
