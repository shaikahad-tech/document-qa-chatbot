# RAG evaluation suite

A small, deterministic quality gate for the document question-answering
pipeline. It answers one question: *given a document and a set of questions
whose answers are known to be in that document, does the system retrieve the
right passage and answer from it — and does it refuse when the answer is not
there?*

Two files do the work:

| file | role |
| --- | --- |
| `eval/golden_qa.json` | the golden set: 15 question/answer pairs |
| `scripts/eval_rag.py` | the runner: ingest → retrieve → answer → score → report |

## Running it

```bash
# offline (no API key, deterministic: HashingEmbedder + ExtractiveGenerator)
python scripts/eval_rag.py --doc data/samples/relativity.txt --offline

# against Gemini (needs GEMINI_API_KEY in the environment)
python scripts/eval_rag.py --doc data/samples/relativity.txt --k 5

# write the JSON report somewhere specific, and fail below a 0.8 pass rate
python scripts/eval_rag.py --doc data/samples/relativity.txt --offline \
    --out eval/rag_report.json --min-pass-rate 0.8
```

| flag | default | meaning |
| --- | --- | --- |
| `--doc` | `data/samples/relativity.txt` | document to evaluate against |
| `--golden` | `eval/golden_qa.json` | golden Q&A set |
| `--k` | `5` | contexts retrieved per question |
| `--out` | `eval/rag_report.json` | where the JSON report is written |
| `--offline` | off | force `HashingEmbedder` + `ExtractiveGenerator` |
| `--min-score` | `0.0` | retriever score floor (0.0 so the hashing embedder is usable) |
| `--min-pass-rate` | `0.7` | exit status 1 below this pass rate |
| `--quiet` | off | suppress the progress lines on stderr |

Every run ingests the document into a **throwaway SQLite database** in a
temporary directory, so it never touches `data/docqa.sqlite3` and never needs a
clean-up step. The markdown table is printed on stdout; the JSON report is
written to `--out`.

Exit status: `0` when the pass rate is at or above `--min-pass-rate`, `1` when
it is below, `2` when the document or the golden set is missing.

## What is measured

* **hit-rate@k** — share of answerable questions for which the `gold_section`
  phrase of the golden item appears in at least one of the `k` retrieved
  contexts. This isolates *retrieval*: if it is low, the generator never had a
  chance.
* **MRR** — mean reciprocal rank of the first context that contains the
  `gold_section` phrase (`1.0` = always ranked first, `0.0` = never retrieved).
  More sensitive than hit-rate: it rewards putting the right passage at the top.
* **answer-keyword recall** — mean share of an item's `answer_keywords` that
  appear in the produced answer. Each keyword is a literal string that a
  correct, grounded answer must contain, so this measures *answer* quality
  rather than retrieval.
* **refusal accuracy** — share of `unanswerable` items that were refused
  (`refused is True`, `grounded is False`). This is the anti-hallucination
  measure: the system must not invent an answer the book never gives.
* **false-refusal rate** — share of *answerable* items that were wrongly
  refused. The counterpart of the above: over-refusing is a failure too.
* **mean / p95 latency** — wall-clock time per question, retrieval plus
  generation, in milliseconds.
* **pass rate** — share of items meeting the per-item rule below. This is the
  number CI gates on.

### Per-item pass rule

| item type | passes when |
| --- | --- |
| `factual`, `definition`, `reasoning` | not refused, `grounded` is true, and at least 60% of `answer_keywords` appear in the answer |
| `unanswerable` | refused and not grounded |

The 60% threshold (`PASS_KEYWORD_THRESHOLD` in `scripts/eval_rag.py`) allows an
answer that paraphrases or drops one secondary keyword while still carrying the
fact. The full per-item detail — answer text, missing keywords, rank, latency —
is in the JSON report, which is the artefact to read when the pass rate drops.

## The golden set

15 items written against Albert Einstein's *Relativity: The Special and General
Theory* (Project Gutenberg eBook 30155, public domain, translated by Robert W.
Lawson). Every fact, number and quotation in the set was checked against the
Gutenberg text; nothing is taken from a secondary source.

| field | meaning |
| --- | --- |
| `id` | stable identifier, `q01`…`q15` |
| `question` | asked verbatim through the pipeline |
| `expected_answer` | a correct answer in prose, for humans reading the report |
| `answer_keywords` | 3–5 literal strings a correct grounded answer must contain |
| `gold_section` | a distinctive phrase that appears verbatim in the source; used for hit-rate and MRR |
| `type` | `factual`, `definition`, `reasoning` or `unanswerable` |

Composition: 7 `factual`, 3 `definition`, 3 `reasoning`, 2 `unanswerable`.
The topics cover the constancy of the velocity of light, the train/embankment
thought experiment, the relativity of simultaneity, time dilation, the
contraction of moving rods, the equality of inertial and gravitational mass,
the rotating disc, Minkowski's four-dimensional continuum, `E = mc2`, the
perihelion of Mercury, the deflection of light near the sun and the
gravitational red shift.

Two details matter when editing the file:

* **Keywords are matched case-insensitively with whitespace collapsed**, so a
  keyword may span a line break in the source file. Pick strings from the
  sentence that actually carries the fact — all keywords of one item should
  co-occur in one or two sentences, otherwise even a perfect answer can miss
  one.
* **For `unanswerable` items the keywords describe a refusal**, not a fact:
  they are the strings of `REFUSAL` from `app/rag/guardrails.py`. Their
  `gold_section` is a real phrase from the book so the file stays internally
  consistent, but unanswerable items are excluded from hit-rate and MRR —
  retrieval is supposed to return *something* for them.

### Adding an item

1. Find the passage in the source text and copy a distinctive phrase into
   `gold_section` (8+ words is safer than 3 — short phrases collide).
2. Copy 3–5 literal strings from the same passage into `answer_keywords`.
3. Choose the type. Use `unanswerable` only for things the document genuinely
   does not cover.
4. Run the eval offline and check the new item appears in the table with
   `hit@k = yes`.

## Interpreting the offline baseline

The offline mode is a *floor*, not a target: `HashingEmbedder` is a hashed
bag-of-words with no semantics, and `ExtractiveGenerator` can only return
sentences that already exist in the retrieved chunks. Expect it to fail
questions that need paraphrase or arithmetic ("what value…", "how much…")
even when the passage was retrieved — those show up as `hit@k = yes` with a low
keyword recall, which is the signature of a *generation* miss rather than a
retrieval miss. With Gemini embeddings and generation the same set should score
higher on `answer-keyword recall` at unchanged `hit-rate@k`.

Comparing the two runs is the point: run the suite offline in CI to catch
regressions cheaply, and run it with a key before a release to measure the
quality users actually see.

## In CI

`.github/workflows/ci.yml` runs the offline suite after `python -m pytest`, but
only when `data/samples/relativity.txt` is present in the checkout, and uploads
`eval/rag_report.json` as the `rag-eval-report` artifact (also when the step
fails, so the failure can be diagnosed). No secret is needed.

The source document is public domain and can be fetched with:

```bash
curl -fsSL https://www.gutenberg.org/cache/epub/30155/pg30155.txt \
  | sed 's/\r$//' > data/samples/relativity.txt
```
