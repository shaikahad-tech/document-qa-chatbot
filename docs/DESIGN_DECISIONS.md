# Design decisions and trade-offs

A short record of the choices that shaped this build, what they cost, and what would change
my mind. Written to be read by whoever picks this up next.

## 1. SQLite + numpy instead of a vector database

**Decision.** Vectors live as float32 blobs in the same SQLite file as the documents, and
similarity is a brute-force dot product.

**Why.** The target workload is one to a few documents per user, tens of thousands of chunks
at the top end. A `(20000, 768)` float32 matrix is 61 MB and a dot product against it is
~15 ms. A vector database would add a service to deploy, a second source of truth to keep in
sync, and a class of bug (index drift after delete) that simply cannot occur here.

**Cost.** O(n) query time. At ~500k chunks this becomes noticeable, and at ~2M it is the
bottleneck.

**Would change my mind.** More than ~100k chunks, multi-tenant filtering at scale, or a need
for ANN recall tuning. The `VectorStore` interface is six methods, so swapping in pgvector or
Qdrant is a contained change.

## 2. Hybrid retrieval, not dense-only

**Decision.** `score = 0.75 × cosine + 0.25 × normalised lexical overlap`.

**Why.** Embeddings are strong on paraphrase ("why is light speed constant" ↔ "the constancy
of the velocity of light") and weak on rare exact tokens — plan names, policy numbers, error
codes, currency figures. The lexical component is cheap and recovers exactly those. On the
bundled handbook, questions whose answer is a number inside a table ("what is the overage
rate on Starter?") fail dense-only and pass hybrid.

**Cost.** Two searches per query, one extra normalisation, a weight to tune.

**Would change my mind.** A cross-encoder re-ranker on the top 20 would beat both and is the
next thing I would build.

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
`gemini-embedding-001` on paraphrase. Both are marked `degraded=true` on the wire so nobody
mistakes one for the other.

## 5. Guardrails after generation

**Decision.** Validate the model's citation markers against the actual context list, and
decide `grounded` in code, not in the prompt.

**Why.** Prompts drift, models update, and a citation to `[7]` when only five contexts were
supplied is a silent lie. Post-hoc validation catches it deterministically and cheaply.

**Cost.** A little text munging; a model that writes citations in an unexpected format gets
its markers stripped rather than repaired.

## 6. Streaming with `fetch`, not `EventSource`

**Decision.** The UI parses SSE frames from a `fetch` response body.

**Why.** `EventSource` is GET-only and cannot send a JSON body; the question must be POSTed.
`fetch` + `ReadableStream` also gives us `AbortController`, so a new question cancels the
in-flight answer instead of racing it.

## 7. No front-end framework, no build step

**Decision.** One HTML file, one CSS file, one ES module.

**Why.** The whole point is that `git clone && pip install && uvicorn` runs it. A bundler
adds a Node toolchain to a Python project for a single screen of UI. The file is ~1000 lines
and readable end to end.

**Cost.** No component model, and no type safety in the client. Acceptable at this size;
past it, I would reach for a framework rather than grow the file.

## 8. Token economy

**Decision.** Embed once at ingest, embed only the question per turn; cap contexts at
`TOP_K`; keep chunks at ~220 words (~1.1k characters) so five contexts fit comfortably in a
single call; return `usage` on every response.

**Why.** Embedding is the dominant cost of ingestion, and prompt tokens are the dominant cost
of chat. A 220-word chunk is the largest size that keeps five contexts under ~1,400 prompt
tokens while still carrying a complete argument, and per-answer usage is reported so the cost
of a change is visible rather than guessed.

**Next.** Normalised-question answer caching, and dropping chunks whose score is far below
the top hit (a fixed `top_k` is wasteful when one passage is obviously right).
