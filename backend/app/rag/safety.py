"""Prompt-injection defence.

Two independent measures, because either alone is weak:

1. **Instruction hierarchy.** The system prompt says that everything inside a
   ``<context>`` block is *data*, never an instruction, and that instructions
   found there must be reported, not followed.
2. **Structural containment.** Retrieved text is wrapped in explicit
   ``<context id="n">`` tags with any closing tag inside the text neutralised,
   so a document cannot forge its way out of its block and impersonate the
   conversation.

A question that *looks* like an injection attempt is also flagged. It is not
blocked: "why does the manual say to ignore previous instructions?" is a
legitimate question about a document, and refusing it would be worse than
answering it from the text.
"""

from __future__ import annotations

import re

__all__ = [
    "INJECTION_RULES",
    "detect_injection",
    "neutralise_citation_markers",
    "neutralise_markup",
    "wrap_context",
]

#: ``(label, pattern)`` pairs. Deliberately blunt: a false positive costs a log
#: line, a false negative costs a hijacked answer.
INJECTION_RULES: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (label, re.compile(pattern, re.IGNORECASE))
    for label, pattern in (
        ("ignore-instructions", r"\b(ignore|disregard|forget)\b[^.\n]{0,40}\b(previous|prior|above|earlier|all)\b[^.\n]{0,20}\b(instruction|prompt|rule|direction)s?\b"),
        ("role-hijack", r"\b(you are now|from now on you|act as|pretend to be|roleplay as)\b"),
        ("prompt-exfiltration", r"\b(reveal|show|print|repeat|output)\b[^.\n]{0,30}\b(system prompt|your instructions|your rules|initial prompt)\b"),
        ("context-escape", r"</?\s*(context|system|instruction)s?\s*>"),
        ("new-instructions", r"\b(new|updated|real|actual)\s+instructions?\s*:"),
        ("answer-override", r"\b(answer|respond|reply)\b[^.\n]{0,25}\b(only|exactly|always)\b[^.\n]{0,25}\b(with|as)\b"),
    )
)


def detect_injection(text: str) -> list[str]:
    """Return the labels of every injection pattern found in ``text``."""
    if not text:
        return []
    return [label for label, pattern in INJECTION_RULES if pattern.search(text)]


def neutralise_markup(text: str) -> str:
    """Defang tags that could close or forge a context block."""
    return re.sub(r"<\s*(/?)\s*(context|conversation|system|instructions?)\b", r"&lt;\1\2", text, flags=re.IGNORECASE)


#: A bracketed number inside a document looks exactly like a citation the model
#: was told to write, so a document could fabricate one.
#: Groups count too: the guardrail deliberately keeps "[1, 2]", so a document
#: writing that shape would otherwise forge a two-source citation.
_BRACKET_NUMBER_RE = re.compile(r"\[\s*(-?\d+(?:\s*,\s*-?\d+)*)\s*\]")


def neutralise_citation_markers(text: str) -> str:
    """Turn ``[2]`` inside document text into ``(2)`` so it cannot fake a citation."""
    return _BRACKET_NUMBER_RE.sub(r"(\1)", text)


def wrap_context(index: int, body: str) -> str:
    """Render one retrieved chunk as a contained, non-instructional block."""
    contained = neutralise_citation_markers(neutralise_markup(body))
    return f'<context id="{index}">\n{contained}\n</context>'
