# Module contracts (frozen)

Every module below is built against these signatures. Do not change them
without updating `docs/CONTRACTS.md` and the call sites.

## app/config.py  (already written)
`Settings` dataclass + `settings` singleton. Fields: `gemini_api_key`,
`llm_model`, `embed_model`, `embed_dim`, `chunk_size_words`,
`chunk_overlap_words`, `top_k`, `min_score`, `hybrid_search`, `host`, `port`,
`log_level`, `db_path: Path`, `upload_dir: Path`, `samples_dir: Path`,
`max_upload_mb`, `offline_mode`, `request_timeout`, `embed_batch_size`,
`max_question_chars`; properties `gemini_enabled`, `max_upload_bytes`;
method `ensure_dirs()`.

## app/rag/types.py  (already written)
`Page(text, number, heading)`, `Chunk(text, ordinal, page, heading, id,
document_id)`, `RetrievedChunk(chunk_id, document_id, document_title, text,
ordinal, page, heading, score, dense_score, lexical_score)` with
`.to_dict()`, `Usage(prompt_tokens, completion_tokens, total_tokens, model)`
with `.to_dict()`, `GeneratedAnswer(text, usage, model, degraded)`,
`AnswerResult(answer, contexts, usage, grounded, degraded, latency_ms,
refused, notes)`.

## app/rag/loaders.py
```python
def load_document(path: Path, mime: str | None = None) -> list[Page]
SUPPORTED_EXTENSIONS: set[str]   # {".pdf", ".txt", ".md", ".markdown", ".html", ".htm", ".docx"}
class UnsupportedDocument(ValueError)
```
Must handle: PDF via pypdf (one Page per PDF page, `number` = 1-based),
DOCX via python-docx (one Page per heading-delimited section, heading filled),
HTML via BeautifulSoup (strip nav/script/style, one Page per h1/h2 section),
TXT/MD (split on blank lines into ~1 page-sized blocks, detect markdown `#`
headings and set `heading`).

## app/rag/chunker.py
```python
def chunk_pages(pages: list[Page], size_words: int = 220, overlap_words: int = 40) -> list[Chunk]
def chunk_text(text: str, size_words: int = 220, overlap_words: int = 40) -> list[str]
def estimate_tokens(text: str) -> int      # ~4 chars/token heuristic
```
Chunks never cross a page boundary; `ordinal` is global and 0-based; chunks
shorter than 20 words are merged into the previous chunk unless it is the
first.

## app/rag/embeddings.py
```python
class Embedder(Protocol):
    name: str
    dim: int
    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...

class GeminiEmbedder:      # batched, retries on 429/5xx, L2-normalised output
class HashingEmbedder:     # deterministic offline fallback, no network
class FallbackEmbedder:    # wraps Gemini, degrades to HashingEmbedder on error
def get_embedder(settings: Settings) -> Embedder
```
All vectors are L2-normalised and exactly `dim` long. `get_embedder` returns
`GeminiEmbedder` when `settings.gemini_enabled`, else `HashingEmbedder`;
when Gemini is enabled it returns `FallbackEmbedder` around it.

## app/rag/store.py
```python
class VectorStore:
    def __init__(self, db_path: Path | str) -> None
    def init_schema(self) -> None
    def add_document(self, meta: dict, chunks: list[Chunk], vectors: list[list[float]]) -> str
    def list_documents(self) -> list[dict]
    def get_document(self, document_id: str) -> dict | None
    def delete_document(self, document_id: str) -> bool
    def count_chunks(self) -> int
    def get_chunk(self, chunk_id: str) -> dict | None
    def all_chunks(self, document_ids: list[str] | None = None) -> list[dict]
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
    def touch_conversation_title(self, conversation_id: str, title: str) -> None
    def add_feedback(self, message_id: str, rating: str, comment: str | None) -> None
```
SQLite, `check_same_thread=False`, WAL, vectors stored as float32 BLOB.
`dict` shapes for documents: `{id, filename, title, mime, size_bytes, pages,
chunk_count, created_at, source, status}`. Messages:
`{id, conversation_id, role, content, citations, created_at}`.

## app/rag/retriever.py
```python
class Retriever:
    def __init__(self, embedder, store, settings) -> None
    def retrieve(self, question: str, top_k: int | None = None,
                 document_ids: list[str] | None = None) -> list[RetrievedChunk]
    def last_debug(self) -> dict     # strategy, embedder, candidates, top_k, min_score, scores
```
Hybrid = 0.75 * cosine + 0.25 * normalised lexical overlap when
`settings.hybrid_search`, deduplicated by chunk_id, sorted by score desc.
Never raises on empty index: returns `[]`.

## app/rag/prompt.py
```python
SYSTEM_PROMPT: str
def format_contexts(contexts: list[RetrievedChunk]) -> str
def build_prompt(question: str, contexts: list[RetrievedChunk]) -> str
def build_messages(question: str, contexts: list[RetrievedChunk]) -> list[dict]
```
Rules encoded in the prompt: answer only from context, cite as `[n]` matching
context numbers, say "I could not find that in the provided document." when
unsupported, no outside knowledge, keep under ~180 words.

## app/rag/generator.py
```python
class Generator(Protocol):
    name: str
    model: str
    def generate(self, question: str, contexts: list[RetrievedChunk]) -> GeneratedAnswer: ...
    def stream(self, question: str, contexts: list[RetrievedChunk]) -> Iterator[str]: ...

class GeminiGenerator:      # REST via httpx, temperature 0.2, retries
class ExtractiveGenerator:  # offline: best sentences + [n] markers
def get_generator(settings: Settings) -> Generator
```
`get_generator` returns `GeminiGenerator` when `settings.gemini_enabled`, else
`ExtractiveGenerator`. Neither may raise on a provider error: on failure the
Gemini generator falls back to `ExtractiveGenerator` and sets
`GeneratedAnswer.degraded = True`.

## app/rag/guardrails.py
```python
def enforce(answer: str, contexts: list[RetrievedChunk], min_score: float = 0.0) -> tuple[str, bool, list[str]]
    # (cleaned_answer, grounded, notes)
def strip_invalid_citations(answer: str, n_contexts: int) -> tuple[str, list[str]]
REFUSAL: str
```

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
        #        {"type": "done", "grounded": bool, "usage": {...}, "message_id": str,
        #         "conversation_id": str, "latency_ms": int}
```

## app/services/ingest.py
```python
class Ingestor:
    def __init__(self, store, embedder, settings) -> None
    def ingest_file(self, path: Path, filename: str | None = None,
                    mime: str | None = None, source: str = "upload",
                    title: str | None = None) -> dict          # document dict
    def ingest_bytes(self, data: bytes, filename: str, mime: str | None = None,
                     source: str = "upload") -> dict
    def ingest_sample(self, name: str) -> dict
    def list_samples(self) -> list[dict]
class IngestionError(ValueError)
```
Duplicate detection by sha256 of file bytes; re-ingesting returns the existing
document dict.

## app/api/routes.py  (APIRouter, prefix="/api")
| method | path | body/query | returns |
|---|---|---|---|
| GET | /health | – | HealthResponse |
| GET | /documents | – | DocumentList |
| POST | /documents | multipart `file` | DocumentMeta (201) |
| POST | /documents/sample | `{"name": "relativity"}` | DocumentMeta |
| GET | /samples | – | `{"samples": [{"name","title","description","ingested"}]}` |
| DELETE | /documents/{id} | – | `{"deleted": true}` |
| POST | /chat | ChatRequest | ChatResponse |
| POST | /chat/stream | ChatRequest | text/event-stream of pipeline events |
| GET | /conversations | – | `{"conversations": [ConversationSummary]}` |
| GET | /conversations/{id} | – | Conversation |
| POST | /feedback | FeedbackRequest | FeedbackResponse |

## app/main.py
`create_app(settings: Settings | None = None) -> FastAPI`; lifespan builds the
container, mounts `/static` -> `frontend/`, serves `frontend/index.html` at `/`,
CORS for localhost dev, `/api` router, global exception handler returning
`ErrorResponse`. Module-level `app = create_app()`.

## Additions made during integration

These are additive and do not change any signature above.

### `RetrievedChunk.rerank_score: float = 0.0`
Blended second-stage score. `score` keeps the retrieval value, because
`MIN_SCORE` is calibrated against it.

### app/rag/rerank.py
```python
RETRIEVAL_WEIGHT = 0.65; COVERAGE_WEIGHT = 0.35; HEADING_BONUS = 0.05
STOPWORDS: frozenset[str]
def coverage(question_terms: set[str], text: str) -> float
def rerank(question: str, contexts: list[RetrievedChunk], top_n: int | None = None) -> list[RetrievedChunk]
```
Reorders candidates by `0.65 * normalised retrieval + 0.35 * query-term coverage`
plus a heading bonus. Not clamped, because the bonus must break ties at the top.
Applied in `RAGPipeline._retrieve` when `settings.rerank_enabled`.

### app/rag/safety.py
```python
INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...]
def detect_injection(text: str) -> list[str]
def neutralise_markup(text: str) -> str
def wrap_context(index: int, body: str) -> str
```
Retrieved text is wrapped in `<context id="n">` with forged closing tags
defanged; the system prompt declares that block to be data, not instructions.
A question matching an injection rule is logged and noted, never blocked.

### app/rag/budget.py
```python
def estimate_tokens(text: str) -> int
def budget_key(question: str, document_ids: list[str] | None, corpus_size: int) -> str
def fit_contexts(contexts: list[RetrievedChunk], budget_tokens: int) -> tuple[list[RetrievedChunk], int]
class AnswerCache:            # LRU; .get(key) -> AnswerResult | None, .put(key, result), .clear(), .hits/.misses
```
`fit_contexts` keeps the highest-ranked contexts that fit `CONTEXT_TOKEN_BUDGET`
and always returns at least one. `AnswerCache` is keyed on the normalised
question, the document scope and the current chunk count, so ingesting or
deleting a document invalidates it.

### New settings
`rerank_enabled` (`RERANK_ENABLED`), `context_token_budget`
(`CONTEXT_TOKEN_BUDGET`), `answer_cache_size` (`ANSWER_CACHE_SIZE`).
