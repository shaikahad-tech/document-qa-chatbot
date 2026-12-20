"""Output guardrails: citation hygiene plus the grounding verdict.

Two jobs, both cheap and deterministic:

1. **Citation hygiene** - the model is told to cite ``[n]`` where ``n`` is a
   context number in ``1..len(contexts)``. Models drift; a ``[9]`` when only
   three contexts were supplied is a hallucinated source. Such markers are
   removed (and reported in ``notes``) so the UI never renders a citation
   that points nowhere.
2. **Grounding verdict** - an answer is *grounded* only when it is non-empty,
   is not the refusal sentence, and at least one retrieved context scored
   above ``min_score``. When nothing scored above the floor the answer is
   replaced by :data:`REFUSAL`: an unsupported question deserves a clean
   refusal rather than a confident guess.
"""

from __future__ import annotations

import logging
import re

from .types import RetrievedChunk

logger = logging.getLogger(__name__)

__all__ = ["REFUSAL", "enforce", "strip_invalid_citations"]

#: Exact sentence the model must use when the context does not support an answer.
REFUSAL = "I could not find that in the provided document."

_CITATION_RE = re.compile(r"\[\s*(-?\d{1,3})\s*\]")
#: Collapses the double spaces / dangling punctuation left behind by a removal.
_SPACE_RE = re.compile(r"[ \t]{2,}")
_DANGLING_PUNCT_RE = re.compile(r"\s+([,.;:])")


def strip_invalid_citations(answer: str, n_contexts: int) -> tuple[str, list[str]]:
    """Remove ``[n]`` markers that fall outside ``1..n_contexts``.

    Returns the cleaned answer and human-readable notes describing what was
    dropped. Valid markers are left untouched, in place.
    """
    notes: list[str] = []
    if not answer:
        return answer, notes

    removed: list[int] = []

    def _replace(match: re.Match[str]) -> str:
        index = int(match.group(1))
        if 1 <= index <= n_contexts:
            return match.group(0)
        removed.append(index)
        return ""

    cleaned = _CITATION_RE.sub(_replace, answer)

    if removed:
        unique = sorted(set(removed))
        notes.append(
            "removed "
            f"{len(removed)} citation marker(s) outside 1..{n_contexts}: "
            + ", ".join(f"[{index}]" for index in unique)
        )
        cleaned = _tidy(cleaned)
    return cleaned, notes


def enforce(
    answer: str,
    contexts: list[RetrievedChunk],
    min_score: float = 0.0,
) -> tuple[str, bool, list[str]]:
    """Apply guardrails to a raw model answer.

    Returns ``(cleaned_answer, grounded, notes)``.
    """
    notes: list[str] = []
    n_contexts = len(contexts)
    raw = (answer or "").strip()

    if not raw:
        notes.append("empty answer replaced with refusal")
        return REFUSAL, False, notes

    cleaned, citation_notes = strip_invalid_citations(raw, n_contexts)
    notes.extend(citation_notes)
    cleaned = cleaned.strip()

    if not cleaned:
        notes.append("answer was only invalid citations; replaced with refusal")
        return REFUSAL, False, notes

    best_score = max((context.score for context in contexts), default=0.0)
    if not contexts:
        notes.append("no contexts supplied")
    elif best_score <= min_score:
        notes.append(
            f"no context scored above min_score ({best_score:.4f} <= {min_score:.4f}); "
            "refused instead of answering"
        )
        return REFUSAL, False, notes

    if _is_refusal(cleaned):
        notes.append("model refused; normalised to the standard refusal sentence")
        return REFUSAL, False, notes

    if not _CITATION_RE.search(cleaned):
        notes.append("answer carries no citation markers")

    return cleaned, True, notes


def _is_refusal(text: str) -> bool:
    """True when ``text`` is (or starts with) the standard refusal."""
    normalised = " ".join(text.split()).lower().rstrip(" .!")
    return normalised.startswith(REFUSAL.lower().rstrip(" .!"))


def _tidy(text: str) -> str:
    """Repair spacing left behind by a removed marker."""
    tidied = _SPACE_RE.sub(" ", text)
    tidied = _DANGLING_PUNCT_RE.sub(r"\1", tidied)
    return tidied.strip()
