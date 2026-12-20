"""Token economy: prompt budgeting and answer caching.

The two costs of a RAG turn are (a) prompt tokens sent to the model and
(b) the model call itself. This module attacks both without changing what the
model sees when there is budget to spare:

* :func:`fit_contexts` keeps the highest-scoring contexts that fit inside a
  token budget, so a large ``top_k`` can never silently multiply cost. It stops
  at the first context that does not fit -- the lowest-ranked contexts are the
  ones dropped, and a small low-ranked context may never back-fill the gap left
  by a large high-ranked one. ``budget_tokens <= 0`` disables the budget
  outright (documented, and reported on the result); a result that still costs
  more than the budget -- only possible when the budget cannot even pay for one
  context's framing -- says so on the returned :class:`FitResult` instead of
  pretending it fitted.
* :class:`AnswerCache` is a small, thread-safe LRU keyed on the normalised
  question, the document scope, the **corpus version**, the clamped ``top_k``,
  ``min_score`` and (when supplied) the retrieval settings that change the
  answer: ``rerank_enabled``, ``context_token_budget``, ``hybrid_search`` and
  the embedder model. A repeated question costs one lookup instead of an
  embedding, a search and a generation; deleting a document or ingesting a
  different one changes the corpus version and therefore the key, so a stale
  answer with chunk ids that no longer exist can never be served.
"""

from __future__ import annotations

import hashlib
import logging
import re
import string
import threading
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from .chunker import estimate_tokens
from .retriever import clamp_top_k
from .types import AnswerResult, RetrievedChunk, Usage

__all__ = ["AnswerCache", "FitResult", "budget_key", "fit_contexts"]

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"\S+")
#: Per-context framing overhead in the prompt (label, tags, newlines).
CONTEXT_OVERHEAD_TOKENS = 24
#: ~4 characters per token is close enough for budgeting, and never under-counts
#: as badly as a word count.
CHARS_PER_TOKEN = 4
_ELLIPSIS = "..."
#: A cut may land after one of these inside an unspaced run (a URL, a path, a
#: dotted identifier): they are boundaries a reader recognises as a boundary.
_UNSPACED_BREAKS = "/\\-_.?&=#:~%"
#: Typographic punctuation NFKC leaves alone; folded so that a question typed on
#: a phone ("what\u2019s next") hits the entry created from a keyboard ("what's next").
_QUOTE_FOLD = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
    }
)
_TRAILING_PUNCTUATION = string.punctuation + " \t\n\r\f\v"


def budget_key(
    question: str,
    document_ids: list[str] | None,
    corpus_version: int,
    top_k: int = 0,
    min_score: float = 0.0,
    *,
    rerank_enabled: bool | None = None,
    context_token_budget: int | None = None,
    hybrid_search: bool | None = None,
    embedder_model: str | None = None,
    settings: Any = None,
) -> str:
    """Cache key: question, scope, corpus version and the retrieval parameters.

    ``corpus_version`` must be :meth:`VectorStore.corpus_version`, not a chunk
    count: a count cannot distinguish "same corpus" from "deleted A, ingested B
    with the same number of chunks", which is exactly the case that served a
    deleted document's answer.

    Everything that changes *which contexts* or *which prompt* produced the
    answer belongs in the key: ``top_k`` (clamped first, so ``0`` and ``1`` --
    which retrieve identically -- share an entry), ``min_score``, and, when
    supplied, ``rerank_enabled``, ``context_token_budget``, ``hybrid_search``
    and the embedder model. Pass ``settings=`` to fill those four from a
    :class:`Settings` in one go rather than relying on the call site to list
    them: a parameter nobody passes protects nothing.

    The question is normalised (NFKC, case-folded, typographic quotes folded,
    whitespace collapsed, trailing punctuation stripped) so that two spellings
    of one question share an entry. Accents are *not* stripped: ``café`` and
    ``cafe`` stay different questions, which costs a miss but can never serve a
    wrong answer.
    """
    resolved = _resolve_settings(
        settings,
        rerank_enabled=rerank_enabled,
        context_token_budget=context_token_budget,
        hybrid_search=hybrid_search,
        embedder_model=embedder_model,
    )
    parts = [
        _normalise_question(question),
        ",".join(sorted(document_ids or [])) or "all",
        str(int(corpus_version)),
        str(_clamp_top_k(top_k)),
        f"{float(min_score):.6f}",
    ]
    parts.extend(_settings_parts(resolved))
    raw = "|".join(parts)
    # ``surrogatepass``: a lone surrogate in a document id used to raise
    # UnicodeEncodeError inside the cache key and surface as a 503.
    return hashlib.sha256(raw.encode("utf-8", "surrogatepass")).hexdigest()[:32]


def _normalise_question(question: str) -> str:
    """Canonical form of a question for hashing."""
    text = unicodedata.normalize("NFKC", question or "")
    text = text.translate(_QUOTE_FOLD).casefold()
    # Collapse all whitespace, then strip punctuation at the *end* only: a
    # trailing "?" or "!" is not a different question.
    return " ".join(_WORD_RE.findall(text)).rstrip(_TRAILING_PUNCTUATION)


def _clamp_top_k(top_k: Any) -> int:
    """The ``top_k`` the retriever will actually use: the *same* clamp it applies."""
    return clamp_top_k(top_k)


def _resolve_settings(
    settings: Any,
    *,
    rerank_enabled: bool | None,
    context_token_budget: int | None,
    hybrid_search: bool | None,
    embedder_model: str | None,
) -> dict[str, Any]:
    """Explicit arguments win; a ``settings`` object fills whatever is unset."""
    if settings is None:
        return {
            "rerank": rerank_enabled,
            "budget": context_token_budget,
            "hybrid": hybrid_search,
            "embedder": embedder_model,
        }
    return {
        "rerank": rerank_enabled
        if rerank_enabled is not None
        else getattr(settings, "rerank_enabled", None),
        "budget": context_token_budget
        if context_token_budget is not None
        else getattr(settings, "context_token_budget", None),
        "hybrid": hybrid_search
        if hybrid_search is not None
        else getattr(settings, "hybrid_search", None),
        "embedder": embedder_model
        if embedder_model is not None
        else getattr(settings, "embed_model", None),
    }


def _settings_parts(resolved: dict[str, Any]) -> list[str]:
    """``name=value`` fragments for the supplied settings (``None`` = not keyed)."""
    parts: list[str] = []
    for name, value in resolved.items():
        if value is None:
            continue
        if isinstance(value, bool):
            parts.append(f"{name}={int(value)}")
        elif isinstance(value, int):
            parts.append(f"{name}={value}")
        else:
            parts.append(f"{name}={str(value).strip().casefold()}")
    return parts


class FitResult(tuple):
    """What :func:`fit_contexts` returns: ``(kept, dropped)`` plus the details.

    It unpacks exactly like the old 2-tuple, so every existing call site keeps
    working, but it also carries what a 2-tuple cannot say:

    ``enabled``
        whether a budget was applied at all (``budget_tokens <= 0`` disables it);
    ``over_budget``
        whether the returned contexts still cost more than the budget -- only
        possible when the budget cannot pay for one context's framing overhead;
    ``spent``
        the estimated token cost of what was returned;
    ``note``
        one line explaining a disabled budget, a truncation or an overflow.
    """

    def __new__(
        cls,
        kept: list[RetrievedChunk],
        dropped: int,
        *,
        budget_tokens: int,
        spent: int,
        enabled: bool,
        over_budget: bool,
        note: str = "",
    ) -> FitResult:
        self = super().__new__(cls, (kept, dropped))
        self.kept = kept
        self.dropped = dropped
        self.budget_tokens = budget_tokens
        self.spent = spent
        self.enabled = enabled
        self.over_budget = over_budget
        self.note = note
        return self


def fit_contexts(
    contexts: list[RetrievedChunk],
    budget_tokens: int,
) -> FitResult:
    """Trim ``contexts`` to ``budget_tokens``.

    Returns the contexts that fit (highest ranked first, order preserved) and
    the number dropped, as a :class:`FitResult` that also reports whether the
    budget was applied, whether the result still exceeds it, and why.

    ``budget_tokens <= 0`` means **disabled**, not "fit nothing": every context
    is returned and ``enabled`` is ``False``.

    At least one context is always returned when any were supplied: an empty
    context list would turn every answer into a refusal. When the best context
    alone is over budget it is truncated to the part that fits; when the budget
    is smaller than the framing overhead even that is impossible, and the result
    is flagged ``over_budget`` with a note instead of being reported as a clean
    fit.
    """
    if not contexts:
        return FitResult(
            [],
            0,
            budget_tokens=budget_tokens,
            spent=0,
            enabled=False,
            over_budget=False,
            note="no contexts",
        )

    if budget_tokens <= 0:
        spent = sum(_cost(context.text) for context in contexts)
        return FitResult(
            list(contexts),
            0,
            budget_tokens=budget_tokens,
            spent=spent,
            enabled=False,
            over_budget=False,
            note=f"token budget disabled (budget_tokens={budget_tokens}): every context kept",
        )

    kept: list[RetrievedChunk] = []
    spent = 0
    for context in contexts:
        cost = _cost(context.text)
        if spent + cost <= budget_tokens:
            kept.append(context)
            spent += cost
            continue
        if kept:
            # The first context that does not fit ends the run: a lower-ranked
            # context may not back-fill the gap left by a higher-ranked one,
            # because then a *worse* context is served and a better one is not.
            break
        truncated = _truncate(context, budget_tokens)
        kept.append(truncated)
        spent += _cost(truncated.text)
        over = spent > budget_tokens
        if over:
            # Say it out loud as well as on the result: the caller keeps the
            # best context because an empty prompt is a refusal, but a budget
            # nobody can honour is a configuration mistake, not a clean fit.
            logger.warning(
                "token budget %d is below the %d-token context framing overhead; "
                "returned one context costing %d tokens",
                budget_tokens,
                CONTEXT_OVERHEAD_TOKENS,
                spent,
            )
        return FitResult(
            kept,
            len(contexts) - 1,
            budget_tokens=budget_tokens,
            spent=spent,
            enabled=True,
            over_budget=over,
            note=(
                f"budget {budget_tokens} < framing overhead "
                f"{CONTEXT_OVERHEAD_TOKENS}: returned a truncated context costing {spent} tokens"
                if over
                else f"truncated the best context to fit {budget_tokens} tokens"
            ),
        )

    dropped = len(contexts) - len(kept)
    return FitResult(
        kept,
        dropped,
        budget_tokens=budget_tokens,
        spent=spent,
        enabled=True,
        over_budget=False,
        note=f"dropped {dropped} context(s) below the budget" if dropped else "",
    )


def _cost(text: str) -> int:
    """What one context costs the prompt: its tokens plus the framing."""
    return estimate_tokens(text) + CONTEXT_OVERHEAD_TOKENS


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
        rank_score=context.rank_score,
        rerank_score=context.rerank_score,
    )


def _cut_on_boundary(text: str, allowed: int) -> str:
    """Longest prefix of ``text`` of at most ``allowed`` characters, cut on a boundary."""
    if allowed <= 0 or not text:
        return ""
    window = text[:allowed]
    if len(window) >= len(text):
        return window.rstrip()

    # 1. Never leave a citation/markup marker half-open: ``"See the note [1,"``
    #    is echoed by the model as a literal dangling ``[1,...`` because
    #    ``CITATION_RE`` only matches a *closed* marker.
    if window.count("[") > window.count("]"):
        cut = window.rfind("[")
        # Everything before the marker already ends on a boundary: keep it and
        # stop, rather than cutting again at the previous space.
        return window[:cut].rstrip() if cut > 0 else ""

    # 2. Prefer the end of a sentence.
    floor = allowed // 2
    for marker in (". ", "! ", "? "):
        end = window.rfind(marker)
        if end >= floor:
            return window[: end + 1].rstrip()

    # 3. Otherwise the last whitespace -- unless the window ends inside one long
    #    unspaced run (a URL, a hash, a path), which is cut at a separator of
    #    its own rather than thrown away.
    space = max(window.rfind(" "), window.rfind("\n"), window.rfind("\t"))
    separator = max(window.rfind(character) for character in _UNSPACED_BREAKS)
    if space > 0:
        if len(window) - space - 1 >= floor:
            cut = _last_separator(window[space + 1 :])
            if cut >= 0:
                return window[: space + 1 + cut + 1].rstrip()
        return window[:space].rstrip()
    if separator > 0:
        return window[: separator + 1].rstrip()

    # 4. One unbreakable run and no separator: no prefix can end on a boundary,
    #    so keep nothing rather than half a word. (Scripts written without
    #    spaces have no word boundary to respect; a character cut is correct.)
    if any(ord(character) > 0x2E7F for character in window):
        return window.rstrip()
    return ""


def _last_separator(run: str) -> int:
    """Index of the last boundary character in ``run``, or ``-1``."""
    return max(run.rfind(character) for character in _UNSPACED_BREAKS)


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

    ``hits`` and ``misses`` are cumulative and count **every** ``get()`` call,
    including calls against a cache with ``maxsize=0`` (which stores nothing but
    is still asked) and calls made before a ``clear()``. They are never reset,
    so ``hits + misses`` always equals the number of lookups.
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
        with self._lock:
            # No ``maxsize`` shortcut: a disabled cache never stores an entry,
            # so the lookup below misses anyway -- but it must be *counted*.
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
        """Drop every entry (used when the corpus version cannot be trusted).

        The hit/miss counters are deliberately *not* reset: they describe every
        lookup the process has served, and clearing the entries does not undo
        the lookups that already happened.
        """
        with self._lock:
            self._entries.clear()
