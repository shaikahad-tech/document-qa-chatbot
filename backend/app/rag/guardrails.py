"""Output guardrails: citation hygiene plus the grounding verdict.

Two jobs, both cheap and deterministic:

1. **Citation hygiene** - the model is told to cite ``[n]`` where ``n`` is a
   context number in ``1..len(contexts)``. Models drift: a ``[9]`` when only
   three contexts were supplied is a hallucinated source, and Gemini routinely
   groups several numbers into one marker (``[1, 2]``). Every marker is parsed
   with :data:`CITATION_RE`, which matches a whole group, and only the indices
   outside ``1..len(contexts)`` are dropped - a group keeps the numbers that
   really exist. Anything left behind by a removal is reported in ``notes`` so
   the UI never renders a citation that points nowhere.
2. **Grounding verdict** - an answer is *grounded* only when it is non-empty,
   is not the refusal sentence, and at least one retrieved context scored
   above ``min_score`` (a dense cosine floor, see :mod:`app.rag.retriever`).
   When nothing scored above the floor the answer is replaced by
   :data:`REFUSAL`: an unsupported question deserves a clean refusal rather
   than a confident guess.
"""

from __future__ import annotations

import re

from .types import RetrievedChunk

__all__ = ["CITATION_RE", "REFUSAL", "enforce", "strip_invalid_citations"]

#: Exact sentence the model must use when the context does not support an answer.
REFUSAL = "I could not find that in the provided document."

#: A citation marker: one or more context numbers in square brackets, e.g.
#: ``[1]``, ``[1, 2]``, ``[1,2,3]``. Indices are signed so that ``[-1]`` and
#: ``[0]`` are recognised (and rejected) rather than silently left in the text.
#: The shared pattern for the whole stack - a checker that only matches a single
#: ``[n]`` lets every grouped marker through.
CITATION_RE = re.compile(r"\[\s*(-?\d+(?:\s*,\s*-?\d+)*)\s*\]")

#: Splits the captured group (``"1, 2"``) into its individual numbers.
_INDEX_RE = re.compile(r"-?\d+")
#: Separator between indices in a grouped marker.
_GROUP_SEP_RE = re.compile(r"\s*,\s*")
#: Collapses the double spaces / dangling punctuation left behind by a removal.
_SPACE_RE = re.compile(r"[ \t]{2,}")
_DANGLING_PUNCT_RE = re.compile(r"\s+([,.;:])")


def strip_invalid_citations(answer: str, n_contexts: int) -> tuple[str, list[str]]:
    """Remove the citation indices that fall outside ``1..n_contexts``.

    A grouped marker keeps its valid indices: with two contexts ``[1, 9]``
    becomes ``[1]`` and ``[7, 8]`` disappears entirely. Returns the cleaned
    answer and human-readable notes describing what was dropped. Valid markers
    are left untouched, in place.
    """
    notes: list[str] = []
    if not answer:
        return answer, notes

    removed: list[int] = []
    changed = False

    def _replace(match: re.Match[str]) -> str:
        nonlocal changed
        # ``int()`` refuses strings over ~4,300 digits, and a document can
        # contain one: bound the length before converting so a hostile marker
        # cannot turn a guardrail into a 500.
        indices = [
            int(number)
            for number in _GROUP_SEP_RE.split(match.group(1))
            if _INDEX_RE.fullmatch(number.strip()) and len(number.strip()) <= 6
        ]
        if not indices:
            changed = True
            return ""  # e.g. a 5,000-digit group: not a citation at all
        valid = [index for index in indices if 1 <= index <= n_contexts]
        dropped = [index for index in indices if not 1 <= index <= n_contexts]
        removed.extend(dropped)
        changed = changed or bool(dropped)
        if len(valid) == len(indices):
            return match.group(0)
        if not valid:
            return ""
        return "[" + ", ".join(str(index) for index in valid) + "]"

    cleaned = CITATION_RE.sub(_replace, answer)

    if changed:
        cleaned = _tidy(cleaned)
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

    # ``score`` is the dense cosine similarity, the same quantity the retriever
    # floors on. The pipeline refuses earlier, but ``enforce`` is also called
    # directly (and is the only check on any path that skips that pre-check), so
    # it must not answer from contexts below the floor: a ``min_score`` argument
    # that silently does nothing would be worse than no argument at all.
    best_score = max((context.score for context in contexts), default=0.0)
    if not contexts:
        notes.append("no contexts supplied; refused instead of answering")
        return REFUSAL, False, notes
    if best_score <= min_score:
        notes.append(
            f"no context scored above min_score ({best_score:.4f} <= {min_score:.4f}); "
            "refused instead of answering"
        )
        return REFUSAL, False, notes

    if _is_refusal(cleaned):
        notes.append("model refused; normalised to the standard refusal sentence")
        return REFUSAL, False, notes

    if not CITATION_RE.search(cleaned):
        notes.append("answer carries no citation markers")

    return cleaned, True, notes


def _is_refusal(text: str) -> bool:
    """True when ``text`` *is* the standard refusal.

    A prefix match discarded real answers: "I could not find that in the
    provided document, but the table on p. 4 lists 5 seats [1]" is exactly the
    shape the prompt asks for (refusal plus what it did find), and it was being
    reduced to a bare refusal with its content thrown away.

    The refusal appearing anywhere *else* in the answer (mid-sentence, quoted,
    followed by other sentences) also means the model found nothing.
    """
    normalised = " ".join(text.split()).lower().rstrip(" .!")
    target = REFUSAL.lower().rstrip(" .!")
    if normalised == target:
        return True
    if normalised.startswith(target):
        remainder = normalised[len(target) :].lstrip(" .,;:")
        if not remainder:
            return True
        # "I could not find X, but the table lists Y" is the shape the prompt
        # asks for when only part of the question is answerable: keep it.
        if remainder.startswith(("but ", "however ", "although ")):
            return False
        return True
    return target in normalised


def _tidy(text: str) -> str:
    """Repair spacing left behind by a removed marker.

    Only the gap where a marker was removed may be closed: a global
    "delete whitespace before punctuation" pass merged "Alpha [9].Beta." into
    "Alpha.Beta." and turned "Alpha([9]) beta." into "Alpha() beta.".
    """
    tidied = _SPACE_RE.sub(" ", text)
    # An empty bracket pair left behind by a removed marker.
    tidied = re.sub(r"\(\s*\)", "", tidied)
    # Close the gap a marker left before punctuation: "Alpha ." -> "Alpha."
    tidied = re.sub(r"\s+([.,;:!?])", r"\1", tidied)
    # ...then restore the sentence break it may have closed up:
    # "Alpha.Beta." -> "Alpha. Beta."
    tidied = re.sub(r"([.,;:!?])(?=[A-Za-z])", r"\1 ", tidied)
    tidied = _SPACE_RE.sub(" ", tidied)
    return tidied.strip()
