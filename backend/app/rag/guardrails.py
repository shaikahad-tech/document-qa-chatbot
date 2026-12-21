"""Output guardrails: citation hygiene plus the grounding verdict.

Two jobs, both cheap and deterministic:

1. **Citation hygiene** - the model is told to cite ``[n]`` where ``n`` is a
   context number in ``1..len(contexts)``. Models drift: a ``[9]`` when only
   three contexts were supplied is a hallucinated source, and Gemini routinely
   groups several numbers into one marker (``[1, 2]``). Only the indices
   outside ``1..len(contexts)`` are dropped - a group keeps the numbers that
   really exist. Anything the guardrail changes is reported in ``notes``, in the
   marker's own terms, so the UI never renders a citation that points nowhere.
2. **Grounding verdict** - an answer is *grounded* only when it is non-empty,
   is not the refusal sentence, and at least one retrieved context scored at or
   above ``min_score`` (a dense cosine floor, see :mod:`app.rag.retriever`).
   When nothing reached the floor the answer is replaced by :data:`REFUSAL`: an
   unsupported question deserves a clean refusal rather than a confident guess.

The floor is *inclusive*, matching ``retriever.search`` (``score >= min_score``)
and ``store.search`` (``scores >= min_score``): a chunk scoring exactly
``min_score`` is retrieved, so it must not then be refused - one convention for
the whole stack. ``docs/CONTRACTS.md`` says "above ``min_score``" and
``pipeline._below_floor`` still uses ``<=``; both are outside this module and
still disagree at the boundary (reported, not edited).

Citation grammar
----------------
A marker is a bracketed list of **ASCII** context numbers: ``[1]``, ``[1, 2]``.
ASCII only, because the frontend chips ``\\[\\s*(-?\\d+(?:\\s*,\\s*-?\\d+)*)\\s*\\]`` and
JavaScript ``\\d`` is ``[0-9]``: a marker written in Arabic-Indic or fullwidth
digits is a citation no reader can ever click. Such markers are *rejected*
(removed, with a note quoting the text as written) rather than transliterated -
the model is told to emit ASCII, and a digit mapping per script is a rule we
would have to keep in step with the renderer.

Any bracketed token that starts like a citation attempt but is not one -
``[1,]``, ``[,1]``, ``[1;2]``, ``[1-3]``, ``[1 2]``, ``[0x1]``, ``[1.0]`` - is
normalised to the indices it really carries (``[1,]`` -> ``[1]``,
``[1 2]`` -> ``[1, 2]``, ``[1, 5-9]`` -> ``[1]``) or removed outright when it
carries none. A marker that is not a valid citation never survives, so a
fabricated index cannot ride in behind a syntax error.
"""

from __future__ import annotations

import re

from .types import RetrievedChunk

__all__ = ["CITATION_RE", "MAX_ANSWER_CHARS", "REFUSAL", "enforce", "strip_invalid_citations"]

#: Exact sentence the model must use when the context does not support an answer.
REFUSAL = "I could not find that in the provided document."

#: Longest answer :func:`enforce` lets through, in characters. The prompt asks
#: for 180 words (~1.2 KB); a 200 KB answer is a runaway - a model echoing a
#: table, a broken extractive pick - and nothing downstream bounds it: the
#: pipeline stores it and the browser renders every byte. The cap is generous
#: enough that no honest answer meets it.
MAX_ANSWER_CHARS = 20_000

#: A canonical citation marker: one or more context numbers in square brackets,
#: e.g. ``[1]``, ``[1, 2]``, ``[1,2,3]``. Indices are signed so that ``[-1]`` and
#: ``[0]`` are recognised (and rejected) rather than silently left in the text,
#: and ``[0-9]`` rather than ``\\d`` so that a non-ASCII digit is not mistaken
#: for one the UI can render. The shared pattern for the whole stack - a checker
#: that only matches a single ``[n]`` lets every grouped marker through.
CITATION_RE = re.compile(r"\[\s*(-?[0-9]+(?:\s*,\s*-?[0-9]+)*)\s*\]")

#: One index inside a marker: ASCII digits only, at most six of them. ``int()``
#: refuses strings over ~4,300 digits and a document can contain one, so the
#: length is bounded before conversion - a hostile marker must not turn a
#: guardrail into a 500.
_INDEX_RE = re.compile(r"-?[0-9]{1,6}")
#: Separators a model uses inside a group: comma, semicolon, any whitespace.
_SEPARATOR_RE = re.compile(r"[\s,;]+")
#: A bracketed token that *starts* like a citation - a sign, a separator or a
#: digit of any script - and ends at the next bracket. This is the catch-all
#: that :data:`CITATION_RE` alone cannot be: every shape it rejects but a reader
#: would still see as a citation attempt. It never crosses a bracket or a line
#: break, so ordinary bracketed prose (``[sic]``, ``[see note]``) is untouched.
_MARKER_RE = re.compile(r"\[\s*(?:[-+,;0-9]|(?![0-9])\d)[^\[\]\n]*\]")
#: Collapses the double spaces left behind by a removal.
_SPACE_RE = re.compile(r"[ \t]{2,}")
#: Longest marker quoted verbatim in a note; a 5,000-digit marker is abbreviated
#: rather than reprinted.
_MAX_QUOTE = 24


def strip_invalid_citations(answer: str, n_contexts: int) -> tuple[str, list[str]]:
    """Remove the citation indices that fall outside ``1..n_contexts``.

    A grouped marker keeps its valid indices: with two contexts ``[1, 9]``
    becomes ``[1]`` and ``[7, 8]`` disappears entirely. Returns the cleaned
    answer and human-readable notes describing exactly what changed, quoting the
    marker as it was written. A marker that is already a valid citation of real
    contexts is left byte-identical, in place.
    """
    notes: list[str] = []
    if not answer:
        return answer, notes

    removed: list[str] = []
    rewrites: list[tuple[str, str]] = []

    def _replace(match: re.Match[str]) -> str:
        text = match.group(0)
        indices: list[int] = []
        discarded = False
        for token in _SEPARATOR_RE.split(text[1:-1]):
            if not token:
                continue
            if _INDEX_RE.fullmatch(token):
                indices.append(int(token))
            else:
                # ``[1-3]``, ``[0x1]``, ``[1.0]``: not an index at all.
                discarded = True
        valid = [index for index in indices if 1 <= index <= n_contexts]
        if not discarded and len(valid) == len(indices) and CITATION_RE.fullmatch(text):
            return text  # already canonical and in range: do not touch the text
        if not valid:
            removed.append(text)
            return ""
        canonical = "[" + ", ".join(str(index) for index in valid) + "]"
        rewrites.append((text, canonical))
        return canonical

    cleaned = _MARKER_RE.sub(_replace, answer)

    if removed or rewrites:
        cleaned = _tidy(cleaned)
    if removed:
        notes.append(_removal_note(removed, n_contexts))
    if rewrites:
        notes.append(_rewrite_note(rewrites))
    return cleaned, notes


#: "$c$": models write maths this way whatever the prompt says. A price starts
#: with a digit, so "$5 and $10" is left alone.
_MATH_RE = re.compile(r"\$([A-Za-z\\](?:[^$\n]{0,60}[^$\s])?)\$(?!\w)")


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

    raw, truncation_note = _truncate(raw)
    if truncation_note:
        notes.append(truncation_note)

    cleaned, citation_notes = strip_invalid_citations(raw, n_contexts)
    notes.extend(citation_notes)
    cleaned = _MATH_RE.sub(r"\1", cleaned).strip()

    if not cleaned:
        notes.append("answer was only invalid citations; replaced with refusal")
        return REFUSAL, False, notes

    if not contexts:
        notes.append("no contexts supplied; refused instead of answering")
        return REFUSAL, False, notes

    # ``score`` is the dense cosine similarity, the same quantity the retriever
    # floors on. The floor is inclusive - ``score >= min_score``, exactly as
    # ``retriever.search`` keeps it - so a chunk that was retrieved at the
    # boundary is answered from, not refused. ``enforce`` is also called directly
    # (and is the only check on any path that skips the pipeline's pre-check), so
    # it must not answer from contexts below the floor.
    best_score = max((context.score for context in contexts), default=0.0)
    if best_score < min_score:
        notes.append(
            f"no context reached min_score ({best_score:.4f} < {min_score:.4f}); "
            "refused instead of answering"
        )
        return REFUSAL, False, notes

    if _is_refusal(cleaned):
        notes.append("model refused; normalised to the standard refusal sentence")
        return REFUSAL, False, notes

    if not CITATION_RE.search(cleaned):
        notes.append("answer carries no citation markers")

    return cleaned, True, notes


def _truncate(text: str) -> tuple[str, str | None]:
    """Cap an oversized answer, on a word boundary, with a note."""
    if len(text) <= MAX_ANSWER_CHARS:
        return text, None
    # Leave room for the ellipsis, so the result really fits the cap.
    cut = text[: MAX_ANSWER_CHARS - 4]
    if " " in cut:
        cut = cut[: cut.rfind(" ")]
    note = f"answer truncated to {MAX_ANSWER_CHARS} characters (was {len(text)})"
    return cut.rstrip() + " ...", note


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
        return not remainder.startswith(("but ", "however ", "although "))
    return target in normalised


def _removal_note(removed: list[str], n_contexts: int) -> str:
    """State exactly which markers went, quoting each as it was written."""
    noun = "citation marker" if len(removed) == 1 else "citation markers"
    where = f" outside 1..{n_contexts}" if n_contexts else " (no contexts were supplied)"
    return f"removed {len(removed)} {noun}{where}: {_listing(removed)}"


def _rewrite_note(rewrites: list[tuple[str, str]]) -> str:
    """State exactly which markers were edited and how."""
    noun = "citation marker" if len(rewrites) == 1 else "citation markers"
    pairs = "; ".join(f"{_quote(before)} -> {_quote(after)}" for before, after in rewrites)
    return f"rewrote {len(rewrites)} {noun}: {pairs}"


def _listing(texts: list[str]) -> str:
    """Quote each distinct marker once, with a count when it repeats."""
    counts: dict[str, int] = {}
    for text in texts:
        counts[text] = counts.get(text, 0) + 1
    return ", ".join(
        _quote(text) if count == 1 else f"{_quote(text)} x{count}"
        for text, count in counts.items()
    )


def _quote(text: str) -> str:
    """The marker as written, abbreviated only when it is absurdly long."""
    text = " ".join(text.split())
    return text if len(text) <= _MAX_QUOTE else text[: _MAX_QUOTE - 3] + "..."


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
