"""Second-stage reranking.

The retriever optimises recall: cheap dense + lexical scores over the whole
corpus. This module optimises *precision* on the handful of candidates it
returns, which is where a RAG system usually gains the most quality for the
least cost.

The signal added here is query-term coverage — how much of what the user
actually asked about appears in the passage. A chunk can score well on
embedding similarity while covering one incidental term; requiring coverage
demotes it below a chunk that addresses the whole question.

Terms are runs of letters and digits, so a 1-2 character *identifier* (``AI``,
``5G``, ``Q4``, ``v2``) counts: a three-character floor deleted exactly the
tokens that carry the question in a technical document.

``rerank_score`` is ``0.65 * normalised retrieval + 0.35 * coverage`` plus the
0.05 heading bonus, so it lives in ``[0.0, 1.05]`` and is **not** clamped. It is
an ordering key only: ``score`` stays the dense cosine that ``min_score``
floors on, and no threshold is ever compared against ``rerank_score``.

No model download, no network, ~microseconds per candidate.
"""

from __future__ import annotations

import re

from .types import RetrievedChunk

__all__ = ["coverage", "rerank"]

#: A token is a run of letters/digits. Punctuation is not a token, so ``Q4.``
#: and ``Q4`` are the same term.
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")
#: Tokens longer than this are always kept (``{3,}`` was the old rule).
SHORT_TOKEN_MAX = 2

#: Words that carry no topical signal in a question.
STOPWORDS = frozenset(
    ["about", "above", "after", "again", "against", "also", "and", "any", "are", "because", "been", "before", "being", "below", "between", "both", "but", "can", "could", "did", "does", "doing", "done", "down", "during", "each", "either", "few", "for", "from", "further", "had", "has", "have", "having", "here", "how", "into", "its", "itself", "just", "many", "more", "most", "much", "must", "neither", "nor", "not", "now", "off", "once", "only", "other", "our", "out", "over", "own", "same", "should", "some", "such", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "through", "too", "under", "until", "very", "was", "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with", "within", "would", "you", "your", "explain", "describe", "tell", "according", "document", "documents"]
)

#: Weight of the retrieval score against query coverage.
RETRIEVAL_WEIGHT = 0.65
COVERAGE_WEIGHT = 0.35
#: Bonus when a section heading matches the question.
HEADING_BONUS = 0.05


def _looks_like_an_identifier(raw: str) -> bool:
    """True for a 1-2 character token that carries signal: ``AI``, ``5G``, ``v2``.

    A length threshold of three silently deleted exactly the terms that matter
    most in technical questions ("the AI chapter", "the 5G rollout", "Q4
    revenue"), leaving those questions with no coverage signal at all. Short
    tokens are admitted only when they cannot be an ordinary word: they contain
    a digit, or they are an all-caps acronym.
    """
    if any(character.isdigit() for character in raw):
        return True
    return len(raw) >= 2 and raw.isupper()


def _terms(text: str, *, short_terms: set[str] | frozenset[str] = frozenset()) -> set[str]:
    """Content terms of ``text``, lowercased.

    ``short_terms`` are 1-2 character terms already known to be meaningful (the
    question's identifiers): they are kept wherever they occur, so a passage
    that spells "5G" as "5g" still matches a question that wrote "5G".
    """
    terms: set[str] = set()
    for raw in _TOKEN_RE.findall(text):
        word = raw.lower()
        if word in STOPWORDS:
            continue
        if len(word) > SHORT_TOKEN_MAX or _looks_like_an_identifier(raw) or word in short_terms:
            terms.add(word)
    return terms


def coverage(question_terms: set[str], text: str) -> float:
    """Fraction of the question's content words present in ``text``."""
    if not question_terms:
        return 0.0
    # Only a short term that *cannot* be an ordinary word is trusted to match a
    # lowercase occurrence in the passage: ``5G``/``Q4``/``v2`` carry a digit,
    # ``AI`` is caught on the passage side by its capitals.
    short_terms = {
        term
        for term in question_terms
        if len(term) <= SHORT_TOKEN_MAX and any(character.isdigit() for character in term)
    }
    present = _terms(text, short_terms=short_terms)
    if not present:
        return 0.0
    return len(question_terms & present) / len(question_terms)


def rerank(question: str, contexts: list[RetrievedChunk]) -> list[RetrievedChunk]:
    """Reorder ``contexts`` by blended retrieval + coverage score.

    The original ``score`` is preserved (it is the dense cosine similarity that
    ``min_score`` floors on); the blended value is written to ``rerank_score``,
    which ranges over ``[0.0, 1.0 + HEADING_BONUS]``.

    A negative retrieval score contributes nothing rather than inverting the
    ratio: normalising by a negative best score gave a ``-0.90`` chunk a
    ``rerank_score`` of ``6.2`` and first place. When no candidate has a
    positive score, coverage alone decides the order.
    """
    if not contexts:
        return []

    question_terms = _terms(question or "")
    # Only a *positive* best score can normalise: dividing by a negative one
    # inverts the ranking (a -0.90 chunk scored 6.2 and came first). With no
    # positive score in the set, retrieval contributes nothing and coverage
    # alone orders the candidates.
    best = max((context.score for context in contexts), default=0.0)
    scale = best if best > 0 else 0.0

    for context in contexts:
        normalised = min(1.0, max(0.0, context.score / scale)) if scale else 0.0
        blended = RETRIEVAL_WEIGHT * normalised + COVERAGE_WEIGHT * coverage(
            question_terms, f"{context.heading or ''} {context.text}"
        )
        if context.heading and question_terms & _terms(context.heading):
            blended += HEADING_BONUS
        # Not clamped: the heading bonus must still break ties at the top of
        # the range, and the value is only ever used for ordering.
        context.rerank_score = round(blended, 4)

    return sorted(contexts, key=lambda item: (-item.rerank_score, -item.score))
