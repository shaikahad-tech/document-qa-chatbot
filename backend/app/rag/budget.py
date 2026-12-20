"""Token economy: prompt budgeting and answer caching.

The two costs of a RAG turn are (a) prompt tokens sent to the model and
(b) the model call itself. This module attacks both without changing what the
model sees when there is budget to spare:

* :func:`fit_contexts` keeps the highest-scoring contexts that fit inside a
  token budget, so a large ``top_k`` can never silently multiply cost. The
  lowest-ranked contexts are the ones dropped, and the count is reported.
* :class:`AnswerCache` is a small, thread-safe LRU keyed on the normalised
  question, the document scope, the **corpus version**, ``top_k`` and
  ``min_score``. A repeated question costs one lookup instead of an embedding,
  a search and a generation; deleting a document or ingesting a different one
  changes the corpus version and therefore the key, so a stale answer with
  chunk ids that no longer exist can never be served.
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass

from .chunker import estimate_tokens
from .types import AnswerResult, RetrievedChunk, Usage

__all__ = ["AnswerCache", "budget_key", "fit_contexts"]

_WORD_RE = re.compile(r"\S+")
#: Per-context framing overhead in the prompt (label, tags, newlines).
CONTEXT_OVERHEAD_TOKENS = 24
#: ~4 characters per token is close enough for budgeting, and never under-counts
#: as badly as a word count.
CHARS_PER_TOKEN = 4
_ELLIPSIS = "..."


def budget_key(
    question: str,
    document_ids: list[str] | None,
    corpus_version: int,
    top_k: int = 0,
    min_score: float = 0.0,
) -> str:
    """Cache key: question, scope, corpus version and the retrieval parameters.

    ``corpus_version`` must be :meth:`VectorStore.corpus_version`, not a chunk
    count: a count cannot distinguish "same corpus" from "deleted A, ingested B
    with the same number of chunks", which is exactly the case that served a
    deleted document's answer. ``top_k`` and ``min_score`` are part of the key
    because they change the retrieved set for the same question.
    """
    normalised = " ".join(_WORD_RE.findall((question or "").lower()))
    scope = ",".join(sorted(document_ids or [])) or "all"
    raw = f"{normalised}|{scope}|{int(corpus_version)}|{int(top_k)}|{float(min_score):.6f}"
    # ``surrogatepass``: a lone surrogate in a document id used to raise
    # UnicodeEncodeError inside the cache key and surface as a 503.
    return hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()[:32]


def fit_contexts(
    contexts: list[RetrievedChunk],
    budget_tokens: int,
) -> tuple[list[RetrievedChunk], int]:
    """Trim ``contexts`` to ``budget_tokens``.

    Returns the contexts that fit (highest ranked first, order preserved) and
    the number dropped. At least one context is always returned when any were
    supplied: an empty context list would turn every answer into a refusal.
    """
    if not contexts:
        return [], 0
    if budget_tokens <= 0:
        return list(contexts), 0

    kept: list[RetrievedChunk] = []
    spent = 0
    for context in contexts:
        cost = estimate_tokens(context.text) + CONTEXT_OVERHEAD_TOKENS
        if kept and spent + cost > budget_tokens:
            continue
        if not kept and cost > budget_tokens:
            # The best context alone is over budget: keep the part that fits
            # and cut on a boundary. (A budget smaller than the framing
            # overhead cannot fit anything; the ellipsis is then the floor.)
            return [_truncate(context, budget_tokens)], len(contexts) - 1
        kept.append(context)
        spent += cost

    return kept, len(contexts) - len(kept)


def _truncate(context: RetrievedChunk, budget_tokens: int) -> RetrievedChunk:
    """The longest prefix of ``context.text`` whose cost fits ``budget_tokens``."""
    allowed = (budget_tokens - CONTEXT_OVERHEAD_TOKENS) * CHARS_PER_TOKEN - len(_ELLIPSIS)
    text = _cut_on_boundary(context.text, allowed) + _ELLIPSIS
    return RetrievedChunk(
        chunk_id=context.chunk_id,
        document_id=context.document_id,
        document_title=context.document_title,
        text=text,
        ordinal=context.ordinal,
        page=context.page,
        heading=context.heading,
        score=context.score,
        dense_score=context.dense_score,
        lexical_score=context.lexical_score,
        rerank_score=context.rerank_score,
    )


def _cut_on_boundary(text: str, allowed: int) -> str:
    """Longest prefix of ``text`` of at most ``allowed`` characters, cut on a boundary."""
    if allowed <= 0:
        return ""
    window = text[:allowed]
    if len(window) < len(text):
        # Prefer the end of a sentence, then the end of a word: a cut in the
        # middle of a word makes the citation snippet look corrupted.
        for marker in (". ", "! ", "? "):
            end = window.rfind(marker)
            if end >= allowed // 2:
                return window[: end + 1].rstrip()
        space = window.rfind(" ")
        if space > 0:
            window = window[:space]
    return window.rstrip()


@dataclass
class _Entry:
    answer: str
    contexts: list[RetrievedChunk]
    usage: Usage
    grounded: bool
    refused: bool
    degraded: bool


class AnswerCache:
    """A small LRU of finished answers, safe to use from a thread pool.

    Every mutator takes the same lock: ``get()`` moves an entry to the end and
    ``put()`` may evict, and interleaving those on a shared ``OrderedDict``
    raises ``KeyError`` (``move_to_end`` after someone else's ``popitem``) or
    ``RuntimeError: dictionary changed size during iteration`` -- an uncaught
    500 on a cache hit.
    """

    def __init__(self, maxsize: int = 128) -> None:
        self.maxsize = max(0, maxsize)
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def get(self, key: str) -> AnswerResult | None:
        if not self.maxsize:
            return None
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return AnswerResult(
                answer=entry.answer,
                contexts=list(entry.contexts),
                usage=entry.usage,
                grounded=entry.grounded,
                refused=entry.refused,
                degraded=entry.degraded,
                notes=["served from answer cache"],
            )

    def put(self, key: str, result: AnswerResult) -> None:
        if not self.maxsize or not result.answer:
            return
        with self._lock:
            self._entries[key] = _Entry(
                answer=result.answer,
                contexts=list(result.contexts),
                usage=result.usage,
                grounded=result.grounded,
                refused=result.refused,
                degraded=result.degraded,
            )
            self._entries.move_to_end(key)
            while len(self._entries) > self.maxsize:
                self._entries.popitem(last=False)

    def clear(self) -> None:
        """Drop every entry (used when the corpus version cannot be trusted)."""
        with self._lock:
            self._entries.clear()
            self.hits = self.misses = 0
