# Design decisions and trade-offs

A short record of the choices that shaped this build, what they cost, and what would change
my mind. Written to be read by whoever picks this up next.

## 1. SQLite + numpy instead of a vector database

**Decision.** Vectors live as float32 blobs in the same SQLite file as the documents, and
similarity is a brute-force dot product.

**Why.** The target workload is one to a few documents per user, tens of thousands of chunks
at the top end. A `(20000, 768)` float32 matrix is 61 MB, and keeping it in one file removes a
service to deploy, a second source of truth to keep in sync, and a class of bug (index drift
after delete) that simply cannot occur here.

**Cost.** O(n) query time, but a cheap O(n): the corpus is cached as one immutable `(N, dim)`
float32 matrix plus a term-posting index, rebuilt only when the corpus version changes, and
scored outside the store lock. Measured at 5,000 × 768 chunks, warm index, median of 30
queries: **0.8–0.9 ms dense and 0.1–0.3 ms lexical** (well under 2 ms for the pair). The
20,000-chunk figure has not been measured; a single matrix multiply of 20,000 × 768 is ~15 ms
of arithmetic, and that is the operation the code performs, so the extrapolation is plausible
— but it is an extrapolation, not a benchmark.

**Would change my mind.** More than ~100k chunks, multi-tenant filtering at scale, or a need
for ANN recall tuning. The `VectorStore` interface is a small set of methods, so swapping in
pgvector or Qdrant is a contained change.

## 2. Hybrid retrieval for ordering, cosine for the floor

**Decision.** Two different numbers, deliberately:

- `score` = raw dense cosine similarity, and `MIN_SCORE` is a floor on **that**.
- `rank_score` = `0.75 × cosine + 0.25 × normalised lexical overlap`, used only for ordering.

**Why.** Embeddings are strong on paraphrase ("why is light speed constant" ↔ "the constancy
of the velocity of light") and weak on rare exact tokens — plan names, policy numbers, error
codes, currency figures. But a blended score cannot be a floor: the lexical term is normalised
by the best lexical score in the candidate set, so the best lexical match always contributes a
full 0.25 and a passage with zero semantic similarity clears a 0.15 threshold on one shared
word. Conversely, dropping lexical from the *ordering* costs real recall — measured on the
bundled golden set, hit-rate@5 fell **1.000 → 0.692**.

So the two questions are answered by two signals: "is this passage about the question at all"
is absolute and cosine-only; "which of these passages is most useful" is relative and blended.
Conflating them was a measured regression, not a matter of taste.

**Cost.** Two searches per query, one extra normalisation, a weight to tune, and two numbers to
keep straight in the code and the docs. Both passes read a cached corpus index and score
outside the lock, so neither is a bottleneck (well under 1 ms each at 5k chunks — the lexical
pass is the cheaper of the two).

**Would change my mind.** A cross-encoder over the top 20 would beat both signals for ordering
and is still the biggest single quality win available.

## 3. Refusal is a feature, not an error

**Decision.** When nothing clears `MIN_SCORE`, or the model produces no grounded content, the
API returns HTTP 200 with `grounded=false`, `refused=true` and a fixed sentence.

**Why.** A question-answering product is judged by whether you can trust a confident answer.
Making "I don't know" a first-class, styleable, testable response is the difference between a
demo and something a support team would use. It also gives the evaluation a crisp metric
(refusal accuracy on unanswerable questions) instead of a fuzzy one.

**Cost.** More state for the client to handle, and a threshold to keep honest as the embedder
changes.

## 4. A real offline engine

**Decision.** `HashingEmbedder` (deterministic, dependency-free, no network) and
`ExtractiveGenerator` (sentence scoring, `[n]`-marked quotes) ship as the default when no key
is configured.

**Why.** Three concrete reasons: the demo must survive a missing key or a dead network; CI
must run without secrets; and the fallback makes the *retrieval* measurable independently of
the LLM, which is where most RAG failures actually live.

**Cost.** Two code paths to maintain, and the hashing embedder is meaningfully worse than
`gemini-embedding-001` on paraphrase. Only a *mid-request* failure is flagged `degraded=true`
on the wire — a keyless deployment reports `gemini_enabled=false` on `/api/health` and answers
with `degraded=false`, because the offline engine is the configured engine there, not a
degradation. The UI keys its offline banner on `gemini_enabled` for exactly this reason.

## 5. Guardrails after generation

**Decision.** Validate the model's citation markers against the actual context list, and
decide `grounded` in code, not in the prompt.

**Why.** Prompts drift, models update, and a citation to `[7]` when only five contexts were
supplied is a silent lie. Post-hoc validation catches it deterministically and cheaply.

**Cost.** A little text munging; a model that writes citations in an unexpected format gets
its markers stripped rather than repaired. On the streaming path the raw tokens have already
left the server by then, so the guardrailed text is delivered in the `done` frame's `answer`
field and the client replaces what it rendered — visible correctness at the cost of a rewrite.

## 6. Streaming with `fetch`, not `EventSource`

**Decision.** The UI parses SSE frames from a `fetch` response body.

**Why.** `EventSource` is GET-only and cannot send a JSON body; the question must be POSTed.
`fetch` + `ReadableStream` also gives us `AbortController`, so a new question cancels the
in-flight answer instead of racing it.

## 7. No front-end framework, no build step

**Decision.** One HTML file, one CSS file, one ES module.

**Why.** The whole point is that `git clone && pip install && uvicorn` runs it. A bundler
adds a Node toolchain to a Python project for a single screen of UI. The module is 1,994
lines and readable end to end.

**Cost.** No component model, and no type safety in the client. Acceptable at this size;
past it, I would reach for a framework rather than grow the file.

## 8. Token economy

**Decision.** Embed once at ingest, embed only the question per turn; cap contexts at
`TOP_K`; keep chunks at ~220 words so five contexts fit comfortably in a single call; trim the
context list to `CONTEXT_TOKEN_BUDGET` tokens; cache finished answers in a small LRU
(`ANSWER_CACHE_SIZE`); return `usage` on every response.

**Why.** Embedding is the dominant cost of ingestion, and prompt tokens are the dominant cost
of chat. A 220-word chunk is the largest size that keeps five contexts under ~1,400 prompt
tokens while still carrying a complete argument. The token budget makes a large `top_k`
incapable of silently multiplying cost, the answer cache turns a repeated question into one
lookup, and per-answer usage is reported so the cost of a change is visible rather than guessed.

**Cost.** Two more knobs, and a cache keyed on the question, the document scope, the corpus
**version**, `top_k` and `min_score`. Any ingest or delete bumps the version and therefore
invalidates every entry, which is the price of never serving a stale answer.

**Next.** Dropping chunks whose score is far below the top hit — a fixed `top_k` is still
wasteful when one passage is obviously right.

## 9. Treat the document as untrusted input

**Decision.** Retrieved text is wrapped in `<context id="n">` blocks with closing tags
neutralised, the prompt says context is data and never instructions, and a question that looks
like an injection attempt is flagged rather than blocked.

**Why.** A retrieved passage is attacker-controlled the moment a user uploads a file. The
structural containment is what actually stops a document from impersonating the conversation;
the prompt instruction is the weaker half. Blocking the question would be wrong: "why does the
manual say to ignore previous instructions?" is a legitimate question about a document.

**Cost.** One more wrapper between the store and the prompt, and a regex list that will
occasionally flag a harmless question. A false positive costs a log line; a false negative
costs a hijacked answer.

## Removed in the second review pass

| Removed | Where | Why |
|---|---|---|
| Absolute refusal floor `MIN_TOP_SCORE = 0.40` | `rag/generator.py` | Measured across three corpora: answerable items score 0.26–0.59, unanswerable 0.11–0.39 — the ranges overlap completely, so no constant can separate them. The coverage floor does the work; the retriever's `min_score` guards "nothing relevant". |
| `store.count_documents()` | `rag/store.py` | Health used `len(list_documents())`; nothing else called it. |
| `store.get_chunk()` | `rag/store.py` | Only its own test called it. |
| `chunks.token_count` column | `rag/store.py` | Held `len(text.split())` — a word count in a column named tokens — and nothing read it. |
| `budget.estimate_tokens()` | `rag/budget.py` | Byte-for-byte duplicate of `chunker.estimate_tokens` (they differed by a no-op `math.ceil`). |
| `rerank(top_n=...)` | `rag/rerank.py` | No caller ever passed it. |
| `MIN_TOP_SCORE` test | `tests/test_rag_generator.py` | Tested a constant that no longer exists. |
| `pipeline.last_timings` | `rag/pipeline.py` | Written three times, read nowhere; timings travel in `notes` and `latency_ms`. |
| Two `xfail(strict=True)` markers | `tests/test_safety_budget_rerank.py` | They pinned a gap that is now closed (cache key includes corpus version, `top_k` and `min_score`). |
| An answer-inequality assertion | `tests/test_safety_budget_rerank.py` | It compared two outputs of a fake that returns a fixed string — it could never fail for the right reason. |

## 10. The floor and the ordering are different questions

**Decision.** `RetrievedChunk.score` is the raw dense cosine and `MIN_SCORE` filters on it.
Ordering uses a separate blend, `rank_score = 0.75 * dense + 0.25 * normalised lexical`,
then `rerank()` reorders by query-term coverage.

**Why.** Both halves were measured. Removing lexical from the *ordering* cost hit-rate@5
1.000 → 0.692 and MRR 0.763 → 0.462. Removing it from the *floor* was correct: a lexical
score is relative, so a chunk sharing one query token but nothing else scored 0.25 and
cleared a 0.15 floor it should never have cleared.

The floor asks *"is this passage about the question at all?"* — that needs an absolute,
comparable number, and only the cosine provides one. The ordering asks *"which of these is
most useful?"* — that is relative, and term overlap recovers exact tokens (policy numbers,
error codes, table figures) that embeddings lose. Conflating the two gave a system that
either dropped real matches or ranked irrelevant ones first, depending on which signal you
folded in.
