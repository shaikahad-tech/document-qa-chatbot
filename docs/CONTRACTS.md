# Module contracts (frozen)

Every module below is built against these signatures. Do not change them
without updating `docs/CONTRACTS.md` and the call sites.

## app/config.py
`Settings` dataclass + `settings` singleton. Fields: `gemini_api_key`,
`llm_model`, `embed_model`, `embed_dim`, `embeddings`, `chunk_size_words`,
`chunk_overlap_words`, `top_k`, `min_score`, `hybrid_search`,
`rerank_enabled`, `context_token_budget`, `answer_cache_size`, `host`, `port`,
`log_level`, `db_path: Path`, `upload_dir: Path`, `samples_dir: Path`,
`max_upload_mb`, `max_chunks_per_document`, `max_extracted_chars`,
`offline_mode`, `request_timeout`, `embed_batch_size`,
`max_question_chars`; properties `gemini_enabled`, `max_upload_bytes`;
methods `from_env()` and `ensure_dirs()`.

`embeddings` is `"local"` (default) or `"gemini"`; anything else is a
`ValueError`. It picks the search index only: Gemini writes the answers whenever
`gemini_enabled` is true.

Defaults that matter elsewhere: `min_score=0.15`, `top_k=5`,
`rerank_enabled=True`, `context_token_budget=6000`, `answer_cache_size=128`,
`chunk_size_words=220`, `chunk_overlap_words=40`, `embed_batch_size=32`,
`max_upload_mb=10`, `max_chunks_per_document=4000`,
`max_extracted_chars=8000000`, `max_question_chars=4000` (the HTTP schema in
`app/models.py` also caps `question` at 4000, so the pipeline truncation is
unreachable through the API).

## app/rag/types.py
`Page(text, number, heading)`, `Chunk(text, ordinal, page, heading, id,
document_id)`, `RetrievedChunk(chunk_id, document_id, document_title, text,
ordinal, page, heading, score, dense_score, lexical_score, rank_score,
rerank_score)`, `Usage(prompt_tokens, completion_tokens, total_tokens, model)`
with `.to_dict()`, `GeneratedAnswer(text, usage, model, degraded)`,
`AnswerResult(answer, contexts, usage, grounded, degraded, latency_ms,
refused, notes, message_id, conversation_id, retrieval_debug)`.

`RetrievedChunk` has **no** `to_dict()` — only `Usage` does; the API layer
builds citation payloads with `pipeline.citation_payloads`.

`RetrievedChunk.score` is the raw dense cosine similarity and is what
`min_score` is applied to. `dense_score` and `lexical_score` are the two
component scores, `rank_score` is the dense/lexical blend used for ordering,
and `rerank_score` is the coverage blend written by `rerank.rerank()`. Neither
ordering score is a floor.

## app/rag/loaders.py
```python
def load_document(path: Path, mime: str | None = None) -> list[Page]
SUPPORTED_EXTENSIONS: set[str]   # {".pdf", ".txt", ".md", ".markdown", ".html", ".htm", ".docx",
                                 #  ".csv", ".xlsx", ".pptx"}
class UnsupportedDocument(ValueError)
```
Must handle: PDF via pypdf (one Page per PDF page, `number` = 1-based),
DOCX via python-docx (one Page per heading-delimited section, heading filled),
HTML via BeautifulSoup (strip nav/script/style, one Page per h1/h2 section),
CSV/XLSX (one Page per sheet, each row carrying its column headers),
PPTX (one Page per slide),
TXT/MD (split on blank lines into ~1 page-sized blocks, detect markdown `#`
headings and set `heading`).

## app/rag/chunker.py
```python
def chunk_pages(pages: list[Page], size_words: int = 220, overlap_words: int = 40) -> list[Chunk]
def chunk_text(text: str, size_words: int = 220, overlap_words: int = 40) -> list[str]
def estimate_tokens(text: str) -> int      # ~4 chars/token heuristic
```
Chunks never cross a page boundary; `ordinal` is global and 0-based. A tail
chunk shorter than `MIN_CHUNK_WORDS` (20) is merged into the previous chunk of
the same page; with the default settings (overlap 40 > 20) that branch is
unreachable, and when it does fire it duplicates the overlap region.

## app/rag/embeddings.py
```python
class Embedder(Protocol):
    name: str
    dim: int
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...

class GeminiEmbedder:      # batchEmbedContents, retries on 429/5xx, L2-normalised output
class HashingEmbedder:     # deterministic offline fallback, no network
class FallbackEmbedder:    # wraps Gemini, degrades to HashingEmbedder on error
def get_embedder(settings: Settings) -> Embedder
```
`GeminiEmbedder` sends one `batchEmbedContents` request per `EMBED_BATCH_SIZE`
texts and retries transient failures up to `MAX_ATTEMPTS = 3` with exponential
backoff (0.5 s, 1 s, 2 s). All vectors are L2-normalised and exactly `dim`
long. `get_embedder` returns `HashingEmbedder` unless `settings.gemini_enabled`
and `settings.embeddings == "gemini"`, when it returns `FallbackEmbedder` around
a `GeminiEmbedder`. The two spaces are not comparable, so changing `EMBEDDINGS`
re-embeds the library at the next start (see `reindex.py`).

## app/rag/store.py
```python
class VectorStore:
    def __init__(self, db_path: Path | str) -> None
    def init_schema(self) -> None
    def add_document(self, meta: dict, chunks: list[Chunk], vectors: list[list[float]],
                     space: str | None = None) -> str   # VectorSpaceMismatch
    def vector_space(self) -> str | None
    def set_vector_space(self, space: str) -> None
    def sample_chunk(self) -> tuple[str, np.ndarray]
    def has_non_ascii_text(self) -> bool
    def chunk_texts(self) -> tuple[int, list[tuple[str, str]]]
    def replace_vectors(self, vectors: dict[str, list[float]], space: str, version: int) -> None
    def list_documents(self) -> list[dict]
    def get_document(self, document_id: str) -> dict | None
    def get_document_by_sha256(self, sha256: str) -> dict | None
    def rename_document(self, document_id: str, title: str) -> bool   # bumps corpus_version
    def document_file(self, document_id: str) -> Path | None
    def delete_document(self, document_id: str) -> bool
    def count_chunks(self) -> int
    def corpus_version(self) -> int
    def all_chunks(self, document_ids: list[str] | None = None) -> list[dict]
    def chunk_position(self, document_id: str, chunk_id: str) -> int | None
    def chunk_page(self, document_id: str, offset: int, limit: int) -> list[dict]
    def search(self, vector: list[float], top_k: int = 5,
               document_ids: list[str] | None = None,
               min_score: float = 0.0) -> list[RetrievedChunk]
    def keyword_search(self, query: str, top_k: int = 5,
                       document_ids: list[str] | None = None) -> list[RetrievedChunk]
    def create_conversation(self, title: str = "New conversation") -> str
    def list_conversations(self) -> list[dict]
    def get_conversation(self, conversation_id: str) -> dict | None
    def add_message(self, conversation_id: str, role: str, content: str,
                    citations: list[dict] | None = None) -> str
    def add_turn(self, conversation_id: str, question: str, answer: str,
                 citations: list[dict] | None = None) -> str | None
    def touch_conversation_title(self, conversation_id: str, title: str) -> bool
    def delete_conversation(self, conversation_id: str) -> bool
    def add_feedback(self, message_id: str, rating: str, comment: str | None) -> None
```
SQLite, `check_same_thread=False`, WAL, vectors stored as float32 BLOB. One
connection and one `RLock`; every write takes the lock for its whole
transaction, while reads of the corpus are served from an immutable snapshot
(`_CorpusIndex`: one `(N, dim)` matrix plus term postings, rebuilt when
`corpus_version()` moves) that is scored **outside** the lock. `add_message`
raises `ValueError` for an unknown conversation (`add_turn`, which writes a
question and its answer in one transaction, returns `None`) and `add_feedback` for an
unknown message. `chunk_page` returns `{id, ordinal, page, heading, text}` rows
and never loads a vector; renaming leaves `updated_at` (the list order) alone.
`dict` shapes for documents: `{id, filename, title, mime, size_bytes, pages,
chunk_count, created_at, source, status, has_file}`. Conversations:
`{id, title, created_at, updated_at, message_count}`. Messages:
`{id, conversation_id, role, content, citations, created_at}`.

## app/rag/retriever.py
```python
class Retriever:
    def __init__(self, embedder, store, settings) -> None
    def retrieve(self, question: str, top_k: int | None = None,
                 document_ids: list[str] | None = None) -> list[RetrievedChunk]
    def last_debug(self) -> dict     # strategy, embedder, candidates, top_k, min_score, scores
```
Dense search, plus IDF-weighted lexical search when `settings.hybrid_search`.
Candidates are merged by chunk id; `score` is the **dense cosine** and the
`min_score` filter applies to it. Ranking is `0.75 * dense + 0.25 * normalised
lexical` (written to `rank_score`), sorted desc, truncated to `top_k`. Never
raises on an empty index: returns `[]`.

`last_debug()` is request-scoped state on a process-wide object, so it is only
trustworthy on the thread that just called `retrieve()`. The pipeline does not
read it back: `pipeline._retrieve` builds a debug dict for its own call and
carries it on `AnswerResult.retrieval_debug`.

## app/rag/rerank.py
```python
def coverage(question_terms: set[str], text: str) -> float
def rerank(question: str, contexts: list[RetrievedChunk]) -> list[RetrievedChunk]
```
Second-stage re-ordering by query-term coverage:
`rerank_score = 0.65 * normalised retrieval score + 0.35 * coverage`, plus
0.05 when a section heading matches. `score` is preserved untouched (it is what
`min_score` is calibrated against). No network, no model.

## app/rag/safety.py
```python
INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...]
def detect_injection(text: str) -> list[str]      # labels of every rule that matched
def neutralise_markup(text: str) -> str           # defang </context>, <system>, <instructions>
def wrap_context(index: int, body: str) -> str    # '<context id="n">…</context>'
```
Detection flags, it does not block: a flagged question is logged and noted, and
still answered from the context.

## app/rag/budget.py
```python
def budget_key(question: str, document_ids: list[str] | None, corpus_version: int,
               top_k: int = 0, min_score: float = 0.0) -> str
def fit_contexts(contexts: list[RetrievedChunk], budget_tokens: int) -> tuple[list[RetrievedChunk], int]
class AnswerCache:
    def __init__(self, maxsize: int = 128) -> None
    def get(self, key: str) -> AnswerResult | None
    def put(self, key: str, result: AnswerResult) -> None
    def clear(self) -> None
```
`estimate_tokens` is **not** defined here: `budget` re-imports it from
`chunker` for its own use, and it is absent from `budget.__all__`.

`fit_contexts` keeps the highest-ranked contexts that fit (24 tokens of framing
per context, ~4 characters per token) and always keeps at least one, truncating
it if a single context is over budget. `AnswerCache` is an LRU keyed on
`budget_key` — normalised question, document scope, corpus **version**, `top_k`
and `min_score` — so any ingest or delete changes every key. It takes a
`threading.Lock` in `get`/`put`/`clear`/`__len__`; `clear()` is never called by
the application.

## app/rag/prompt.py
```python
SYSTEM_PROMPT: str
def format_contexts(contexts: list[RetrievedChunk]) -> str
def format_history(history) -> str
def build_prompt(question, contexts, history=(), overview="") -> str
def build_messages(question, contexts, history=(), overview="") -> list[dict]
```
Rules encoded in the prompt: answer only from context, cite as `[n]` matching
context numbers, say "I could not find that in the provided document." when
unsupported, no outside knowledge, keep under ~180 words, and treat everything
inside a `<context>` or `<conversation>` block as data rather than instructions.
`history` is a list of `{"role", "content"}` messages; each is cut to 600
characters, with tags and `[n]` markers neutralised.

## app/rag/generator.py
```python
class Generator(Protocol):
    name: str
    model: str
    def generate(self, question, contexts, history=(), overview="") -> GeneratedAnswer: ...
    def stream(self, question, contexts, history=(), overview="") -> Iterator[str]: ...

class GeminiGenerator:      # REST via httpx, temperature 0.2; races the models in LLM_MODEL
class ExtractiveGenerator:  # offline: best sentences + [n] markers
def get_generator(settings: Settings) -> Generator
```
The pipeline passes `history` and `overview` only on turns that have them
(`turn_options`). `question` is always what the user typed.

`get_generator` returns `GeminiGenerator` when `settings.gemini_enabled`, else
`ExtractiveGenerator`. Neither may raise on a provider error: on failure the
Gemini generator falls back to `ExtractiveGenerator` and sets
`GeneratedAnswer.degraded = True`. A keyless `ExtractiveGenerator` answer is
**not** degraded — it is the configured engine.

## app/rag/sentences.py
Sentence and table-row splitting, heading/contents detection, stemming and the
small synonym table. Shared by `generator`, `overview`, `intent`, `retriever`.

## app/rag/intent.py
```python
def small_talk(message: str) -> str | None          # fixed reply, whole message only
def is_follow_up(question: str) -> bool
def question_chain(question: str, history) -> list[str]   # oldest first
def search_question(chain) -> str                   # what to retrieve with
```

## app/rag/overview.py
```python
SUMMARY, AUTHOR = "summary", "author"
def kind_of(question: str) -> str                   # SUMMARY, AUTHOR or ""
def detect(question, documents) -> tuple[str, list] # kind and the documents meant
def select_contexts(kind, documents_rows) -> list[RetrievedChunk]
def compose_summary(contexts, shown="") -> str      # offline bullets, or ""
def compose_author(contexts) -> str
def suggest_questions(title: str, chunks: list[dict]) -> list[str]   # 0..4
```
`chunks` / rows are `VectorStore.all_chunks` rows. A context chosen here has
`score` = cosine to the document's mean vector (how typical the passage is, in
0..1), not similarity to the question, so `min_score` is not applied to it.

## app/rag/guardrails.py
```python
def enforce(answer: str, contexts: list[RetrievedChunk], min_score: float = 0.0) -> tuple[str, bool, list[str]]
    # (cleaned_answer, grounded, notes)
def strip_invalid_citations(answer: str, n_contexts: int) -> tuple[str, list[str]]
REFUSAL: str
```
An answer is grounded when it is non-empty, is not the refusal, and at least one
context scored **above** `min_score` on the cosine. The `min_score` re-check is
effectively unreachable: the retriever has already dropped everything below it.

## app/rag/pipeline.py
```python
class RAGPipeline:
    def __init__(self, retriever, generator, store, settings) -> None
    def answer(self, question: str, document_ids=None, top_k=None,
               conversation_id=None, persist: bool = True) -> AnswerResult
    def stream_answer(self, question: str, document_ids=None, top_k=None,
                      conversation_id=None) -> Iterator[dict]
        # yields {"type": "citations", "citations": [...]},
        #        {"type": "token", "text": "..."}...,
        #        {"type": "done", "answer": str, "grounded": bool, "refused": bool,
        #         "degraded": bool, "usage": {...}, "message_id": str,
        #         "conversation_id": str, "latency_ms": int}
```
Both share `_plan` (small talk, overview, follow-up or plain question) and
`_prepare` (contexts, or a refusal). Small talk returns `grounded=False`,
`refused=False` and no citations. A follow-up is searched together with the
question it leans on, and its cache key includes the conversation. A chat
deleted while its answer is written is not recreated: the answer is returned
with an empty `message_id`.

`answer()` consults `AnswerCache` and applies `rerank` + `fit_contexts`;
`stream_answer()` streams the raw model text and then yields the guardrailed
`answer` in the `done` frame, which is what a client should render. Both write
the user and assistant messages when `persist` is true, and both return the ids
on the result (`AnswerResult.message_id` / `.conversation_id`) — nothing
request-scoped is stored on the shared pipeline object, so concurrent requests
cannot read each other's ids.

## app/services/ingest.py
```python
class Ingestor:
    def __init__(self, store, embedder, settings) -> None
    def ingest_file(self, path: Path, filename: str | None = None,
                    mime: str | None = None, source: str = "upload",
                    title: str | None = None) -> dict          # document dict
    def ingest_bytes(self, data: bytes, filename: str, mime: str | None = None,
                     source: str = "upload", title: str | None = None) -> dict
    def ingest_sample(self, name: str) -> dict
    def list_samples(self) -> list[dict]
class IngestionError(ValueError)
```
Duplicate detection by sha256 of file bytes; re-ingesting returns the existing
document dict. Bundled samples are read from `SAMPLES_DIR` (default
`data/samples`); licence/provenance notes live in `data/SOURCES.md`, which is
outside that directory and therefore never listed as a sample.

## app/services/reindex.py
```python
def align_vector_space(store, embedder) -> None   # raises; the old vectors are then untouched
```
Called once by `build_container`, before the ingest worker exists: re-embeds the
library when the space recorded in the database is not the embedder's.

## app/services/fetch.py
```python
async def fetch_url(address: str, max_bytes: int, *, transport=None, resolve=...) -> FetchedFile
class FetchError(IngestionError)
```
Connects only to addresses it has checked to be public, on every redirect hop.

## app/api/routes.py  (APIRouter, prefix="/api")
| method | path | body/query | returns |
|---|---|---|---|
| GET | /health | – | HealthResponse |
| GET | /documents | – | DocumentList |
| POST | /documents | multipart `file` | DocumentMeta (**201**) |
| POST | /documents/sample | `{"name": "relativity"}` | DocumentMeta (**200**) |
| GET | /samples | – | `{"samples": [{"name","title","description","ingested"}]}` |
| DELETE | /documents/{id} | – | `{"deleted": true}` |
| POST | /documents/text | `{"text", "title"?}` | DocumentMeta (**201**) |
| POST | /documents/url | `{"url"}` | DocumentMeta (**201**) |
| PATCH | /documents/{id} | `{"title"}` (1–120) | DocumentMeta |
| GET | /documents/{id}/file | – | the original, as an attachment |
| GET | /search | `q`, `document_ids`, `limit` | `{"results": [SearchResult]}` |
| GET | /documents/{id}/chunks | `offset`, `limit` (1–100), `around` | `{"document", "chunks", "total", "offset", "limit", "has_more"}` |
| GET | /documents/{id}/suggestions | – | `{"suggestions": [str]}` (0–4) |
| POST | /chat | ChatRequest | ChatResponse |
| POST | /chat/stream | ChatRequest | text/event-stream of pipeline events |
| GET | /conversations | – | `{"conversations": [ConversationSummary]}` |
| GET | /conversations/{id} | – | Conversation |
| PATCH | /conversations/{id} | `{"title"}` (1–120) | ConversationSummary |
| DELETE | /conversations/{id} | – | `{"deleted": true}` |
| POST | /feedback | FeedbackRequest | FeedbackResponse |

Status codes as returned today: empty upload, missing filename and blank
question `400`, oversized upload `413`, unsupported extension `415
unsupported_media_type`, unknown sample/document/conversation and unknown
feedback message `404`, schema violation (missing or oversized `question`,
more than 50 `document_ids`, `top_k` out of range, bad `rating`) `422`, pipeline
failure and an unreachable store on `/health` `503`.

## app/main.py
`create_app(settings: Settings | None = None) -> FastAPI`; lifespan builds the
container, mounts `/static` -> `frontend/`, serves `frontend/index.html` at `/`,
adds CORS for localhost dev, the `/api` router, and global exception handlers
returning `ErrorResponse`. Module-level `app = create_app()`.
