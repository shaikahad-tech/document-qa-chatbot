"""Second-stage reranking.

The retriever optimises recall: cheap dense + lexical scores over the whole
corpus. This module optimises *precision* on the handful of candidates it
returns, which is where a RAG system usually gains the most quality for the
least cost.

The signal added here is query-term coverage — how much of what the user
actually asked about appears in the passage. A chunk can score well on
embedding similarity while covering one incidental term; requiring coverage
demotes it below a chunk that addresses the whole question.

No model download, no network, ~microseconds per candidate.
"""

from __future__ import annotations

import re

from .types import RetrievedChunk

__all__ = ["coverage", "rerank"]

_WORD_RE = re.compile(r"[a-z0-9]{3,}")

#: Words that carry no topical signal in a question.
STOPWORDS = frozenset(
    ["about", "above", "after", "again", "against", "also", "and", "any", "are", "because", "been", "before", "being", "below", "between", "both", "but", "can", "could", "did", "does", "doing", "done", "down", "during", "each", "either", "few", "for", "from", "further", "had", "has", "have", "having", "here", "how", "into", "its", "itself", "just", "many", "more", "most", "much", "must", "neither", "nor", "not", "now", "off", "once", "only", "other", "our", "out", "over", "own", "same", "should", "some", "such", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "through", "too", "under", "until", "very", "was", "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with", "within", "would", "you", "your", "explain", "describe", "tell", "according", "document", "documents"]
)

#: Weight of the retrieval score against query coverage.
RETRIEVAL_WEIGHT = 0.65
COVERAGE_WEIGHT = 0.35
#: Bonus when a section heading matches the question.
HEADING_BONUS = 0.05


def _terms(text: str) -> set[str]:
    return {word for word in _WORD_RE.findall(text.lower()) if word not in STOPWORDS}


def coverage(question_terms: set[str], text: str) -> float:
    """Fraction of the question's content words present in ``text``."""
    if not question_terms:
        return 0.0
    return len(question_terms & _terms(text)) / len(question_terms)


def rerank(
    question: str,
    contexts: list[RetrievedChunk],
    top_n: int | None = None,
) -> list[RetrievedChunk]:
    """Reorder ``contexts`` by blended retrieval + coverage score.

    The original ``score`` is preserved (it is what ``min_score`` is calibrated
    against); the blended value is written to ``rerank_score``.
    """
    if not contexts:
        return []

    question_terms = _terms(question or "")
    best = max((context.score for context in contexts), default=0.0) or 1.0

    for context in contexts:
        normalised = context.score / best if best else 0.0
        blended = RETRIEVAL_WEIGHT * normalised + COVERAGE_WEIGHT * coverage(
            question_terms, f"{context.heading or ''} {context.text}"
        )
        if context.heading and question_terms & _terms(context.heading):
            blended += HEADING_BONUS
        # Not clamped: the heading bonus must still break ties at the top of
        # the range, and the value is only ever used for ordering.
        context.rerank_score = round(blended, 4)

    ordered = sorted(contexts, key=lambda item: (-item.rerank_score, -item.score))
    return ordered[:top_n] if top_n else ordered
