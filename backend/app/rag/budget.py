"""Token economy: prompt budgeting and answer caching.

The two costs of a RAG turn are (a) prompt tokens sent to the model and
(b) the model call itself. This module attacks both without changing what the
model sees when there is budget to spare:

* :func:`fit_contexts` keeps the highest-scoring contexts that fit inside a
  token budget, so a large ``top_k`` can never silently multiply cost. The
  lowest-ranked contexts are the ones dropped, and the count is reported.
* :class:`AnswerCache` is a small LRU keyed on the normalised question, the
  document scope and the corpus size. A repeated question costs one lookup
  instead of an embedding, a search and a generation. The corpus size is part
  of the key, so ingesting or deleting a document invalidates old answers.
"""

from __future__ import annotations

import hashlib
import re
from collections import OrderedDict
from dataclasses import dataclass

from .types import AnswerResult, RetrievedChunk, Usage

__all__ = ["AnswerCache", "budget_key", "estimate_tokens", "fit_contexts"]

_WORD_RE = re.compile(r"\S+")
#: Per-context framing overhead in the prompt (label, tags, newlines).
CONTEXT_OVERHEAD_TOKENS = 24
#: ~4 characters per token is close enough for budgeting, and never under-counts
#: as badly as a word count.
CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """Cheap token estimate. Never used for billing, only for budgeting."""
    if not text:
        return 0
    return max(1, -(-len(text) // CHARS_PER_TOKEN))


def budget_key(question: str, document_ids: list[str] | None, corpus_size: int) -> str:
    """Cache key: question, scope and corpus size."""
    normalised = " ".join(_WORD_RE.findall((question or "").lower()))
    scope = ",".join(sorted(document_ids or [])) or "all"
    digest = hashlib.sha256(f"{normalised}|{scope}|{corpus_size}".encode()).hexdigest()
    return digest[:32]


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
            # The best context alone is over budget: keep a truncated version.
            allowed = max(CHARS_PER_TOKEN * 40, (budget_tokens - CONTEXT_OVERHEAD_TOKENS) * CHARS_PER_TOKEN)
            truncated = RetrievedChunk(
                chunk_id=context.chunk_id,
                document_id=context.document_id,
                document_title=context.document_title,
                text=context.text[:allowed].rstrip() + "...",
                ordinal=context.ordinal,
                page=context.page,
                heading=context.heading,
                score=context.score,
                dense_score=context.dense_score,
                lexical_score=context.lexical_score,
                rerank_score=context.rerank_score,
            )
            return [truncated], len(contexts) - 1
        kept.append(context)
        spent += cost

    return kept, len(contexts) - len(kept)


@dataclass
class _Entry:
    answer: str
    contexts: list[RetrievedChunk]
    usage: Usage
    grounded: bool
    refused: bool
    degraded: bool


class AnswerCache:
    """A small LRU of finished answers."""

    def __init__(self, maxsize: int = 128) -> None:
        self.maxsize = max(0, maxsize)
        self._entries: OrderedDict[str, _Entry] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._entries)

    def get(self, key: str) -> AnswerResult | None:
        if not self.maxsize:
            return None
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
        self._entries.clear()
        self.hits = self.misses = 0
