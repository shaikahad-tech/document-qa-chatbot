"""Contract tests for the prompt builder and the answer guardrails.

Everything asserted here is stated in ``docs/CONTRACTS.md`` (sections
``app/rag/prompt.py`` and ``app/rag/guardrails.py``), so the tests do not pin
down wording that the contract leaves free: where the exact phrasing is not
fixed they accept any of the plausible forms, and where the contract quotes a
literal (the refusal sentence, ``[n]`` citation markers, numbering from 1) they
demand that literal.
"""

from __future__ import annotations

import re

import pytest
from app.rag.guardrails import (
    CITATION_RE,
    MAX_ANSWER_CHARS,
    REFUSAL,
    enforce,
    strip_invalid_citations,
)
from app.rag.prompt import SYSTEM_PROMPT, build_messages, build_prompt, format_contexts
from app.rag.types import RetrievedChunk

DOC_TITLE = "Relativity: The Special and General Theory"

# Phrases that any faithful implementation of "answer only from context, never
# from outside knowledge" is going to contain in some shape or another.
CONTEXT_ONLY_PATTERNS = [
    r"outside knowledge",
    r"external knowledge",
    r"prior knowledge",
    r"own knowledge",
    r"(only|solely|exclusively)\s+(use|using|from|rely|answer|based)",
    r"(do not|don't|never|must not)\s+(use|rely|draw|invent|guess|make up)",
    r"provided (document|context|passage)",
    r"given (document|context|passage)",
]

CITATION_INSTRUCTION_PATTERNS = [
    r"\[\s*n\s*\]",
    r"\[\d\]",
    r"\[1\]",
    r"bracketed number",
    r"square brackets",
]


def _chunk(
    index: int,
    text: str,
    *,
    title: str = DOC_TITLE,
    score: float = 0.9,
) -> RetrievedChunk:
    """Build a retrieved chunk that looks like real retriever output."""
    return RetrievedChunk(
        chunk_id=f"chunk-{index}",
        document_id="doc-1",
        document_title=title,
        text=text,
        ordinal=index - 1,
        page=index,
        heading=f"Section {index}",
        score=score,
        dense_score=score,
        lexical_score=score,
    )


@pytest.fixture
def contexts() -> list[RetrievedChunk]:
    return [
        _chunk(
            1, "Every child at school knows that light travels with a velocity c = 300,000 km./sec."
        ),
        _chunk(
            2,
            "Events which are simultaneous with reference to the embankment are not "
            "simultaneous with respect to the train.",
        ),
    ]


# --------------------------------------------------------------------------- #
# SYSTEM_PROMPT
# --------------------------------------------------------------------------- #
def test_refusal_constant_is_the_contract_string() -> None:
    """The contract fixes the refusal sentence verbatim; clients key off it."""
    assert REFUSAL == "I could not find that in the provided document."


def test_system_prompt_is_non_empty_prose() -> None:
    assert isinstance(SYSTEM_PROMPT, str)
    assert len(SYSTEM_PROMPT.strip()) > 80


def test_system_prompt_forbids_outside_knowledge() -> None:
    """The model must be told to stay inside the retrieved contexts."""
    lowered = SYSTEM_PROMPT.lower()
    matches = [p for p in CONTEXT_ONLY_PATTERNS if re.search(p, lowered)]
    assert matches, (
        "SYSTEM_PROMPT never tells the model to answer only from the provided "
        f"context / not to use outside knowledge. Prompt was:\n{SYSTEM_PROMPT}"
    )


def test_system_prompt_contains_refusal_sentence_verbatim() -> None:
    """The exact refusal string is quoted in the prompt so the model can emit it."""
    assert REFUSAL in SYSTEM_PROMPT


def test_system_prompt_specifies_bracketed_citation_markers() -> None:
    lowered = SYSTEM_PROMPT.lower()
    assert any(re.search(p, lowered) for p in CITATION_INSTRUCTION_PATTERNS), (
        f"SYSTEM_PROMPT does not explain the [n] citation format:\n{SYSTEM_PROMPT}"
    )


def test_system_prompt_shows_the_grouped_citation_form() -> None:
    """The parser accepts ``[1, 2]``; the prompt must not forbid the form it parses."""
    assert "[1, 2]" in SYSTEM_PROMPT or "[1,2]" in SYSTEM_PROMPT


def test_system_prompt_keeps_answers_short() -> None:
    """The contract caps answers at roughly 180 words."""
    assert "180" in SYSTEM_PROMPT


# --------------------------------------------------------------------------- #
# format_contexts
# --------------------------------------------------------------------------- #
def test_format_contexts_numbers_start_at_one(contexts: list[RetrievedChunk]) -> None:
    rendered = format_contexts(contexts)
    assert "[1]" in rendered
    assert "[2]" in rendered
    assert "[0]" not in rendered
    assert rendered.index("[1]") < rendered.index("[2]")


def test_format_contexts_includes_document_title_and_text(contexts: list[RetrievedChunk]) -> None:
    rendered = format_contexts(contexts)
    assert DOC_TITLE in rendered
    for ctx in contexts:
        # the chunk body (or a recognisable slice of it) must reach the model
        assert ctx.text.split()[0] in rendered
    assert "300,000" in rendered
    assert "simultaneous" in rendered


def test_format_contexts_numbers_every_context(contexts: list[RetrievedChunk]) -> None:
    rendered = format_contexts(contexts)
    for number in range(1, len(contexts) + 1):
        assert f"[{number}]" in rendered


def test_format_contexts_does_not_renumber_when_contexts_are_skipped() -> None:
    """Numbers come from position in the list, not from the chunk ids."""
    shifted = [_chunk(7, "Seventh chunk body."), _chunk(9, "Ninth chunk body.")]
    rendered = format_contexts(shifted)
    assert "[1]" in rendered and "[2]" in rendered
    assert "[7]" not in rendered and "[9]" not in rendered


def test_format_contexts_handles_empty_list() -> None:
    rendered = format_contexts([])
    assert isinstance(rendered, str)
    assert "[1]" not in rendered


# --------------------------------------------------------------------------- #
# build_prompt / build_messages
# --------------------------------------------------------------------------- #
def test_build_prompt_carries_question_and_contexts(contexts: list[RetrievedChunk]) -> None:
    question = "How fast does light travel in empty space?"
    prompt = build_prompt(question, contexts)
    assert question in prompt
    assert "300,000" in prompt
    assert "[1]" in prompt


def test_build_messages_has_system_and_user_turns(contexts: list[RetrievedChunk]) -> None:
    question = "How fast does light travel in empty space?"
    messages = build_messages(question, contexts)

    assert isinstance(messages, list)
    assert len(messages) >= 2
    for message in messages:
        assert set(("role", "content")) <= set(message)
        assert isinstance(message["content"], str) and message["content"].strip()

    roles = [message["role"] for message in messages]
    assert roles[0] == "system"
    assert roles[-1] == "user"

    system_text = " ".join(m["content"] for m in messages if m["role"] == "system")
    assert REFUSAL in system_text or REFUSAL in SYSTEM_PROMPT

    user_text = messages[-1]["content"]
    assert question in user_text
    assert "300,000" in user_text


# --------------------------------------------------------------------------- #
# strip_invalid_citations
# --------------------------------------------------------------------------- #
def test_strip_invalid_citations_drops_out_of_range_markers() -> None:
    cleaned, notes = strip_invalid_citations("Light travels at c [1], and so on [4].", 2)

    assert "[1]" in cleaned
    assert "[4]" not in cleaned
    assert cleaned.startswith("Light travels at c")
    assert isinstance(notes, list)


def test_strip_invalid_citations_drops_zero_and_negative_markers() -> None:
    cleaned, _ = strip_invalid_citations("See [0] and [-1] and [2].", 2)
    assert "[0]" not in cleaned
    assert "[-1]" not in cleaned
    assert "[2]" in cleaned


def test_strip_invalid_citations_keeps_valid_markers_untouched() -> None:
    answer = "The clock goes more slowly [1]. The rod is shorter [2]."
    cleaned, _ = strip_invalid_citations(answer, 2)
    assert cleaned == answer


def test_strip_invalid_citations_with_no_markers_is_a_noop() -> None:
    cleaned, _ = strip_invalid_citations("A plain sentence.", 3)
    assert cleaned == "A plain sentence."


def test_strip_invalid_citations_reports_what_it_removed() -> None:
    _, notes = strip_invalid_citations("Fabricated support [9].", 2)
    assert notes
    assert any("9" in str(note) for note in notes)


# --------------------------------------------------------------------------- #
# grouped citation markers: [1, 2] must be parsed, not bypassed
# --------------------------------------------------------------------------- #
def test_citation_regex_matches_single_and_grouped_markers() -> None:
    text = "a [1] b [1, 2] c [1,2,3] d [-1]"
    assert CITATION_RE.findall(text) == ["1", "1, 2", "1,2,3", "-1"]


def test_strip_invalid_citations_keeps_a_grouped_marker_that_is_in_range() -> None:
    answer = "Both effects are observed [1, 2]."
    cleaned, notes = strip_invalid_citations(answer, 2)

    assert cleaned == answer
    assert notes == []


def test_strip_invalid_citations_drops_only_the_bad_index_of_a_group() -> None:
    cleaned, notes = strip_invalid_citations("Both effects are observed [1, 9].", 2)

    assert "[1]" in cleaned
    assert "9" not in cleaned
    assert notes and any("9" in note for note in notes)


def test_strip_invalid_citations_removes_a_group_whose_indices_are_all_bad() -> None:
    cleaned, notes = strip_invalid_citations("Fabricated support [7, 8].", 2)

    assert "[" not in cleaned
    assert cleaned == "Fabricated support."
    assert notes


def test_strip_invalid_citations_handles_zero_and_negative_inside_a_group() -> None:
    cleaned, _ = strip_invalid_citations("Odd markers [0] [-1] and [0, -1, 2].", 2)

    assert "[0]" not in cleaned
    assert "[-1]" not in cleaned
    assert cleaned.endswith("[2].")


def test_enforce_accepts_a_grouped_citation_within_range(contexts) -> None:
    cleaned, grounded, notes = enforce("Light is fast [1, 2].", contexts)

    assert cleaned == "Light is fast [1, 2]."
    assert grounded is True
    assert notes == []


def test_enforce_keeps_the_valid_index_of_a_partly_fabricated_group(contexts) -> None:
    cleaned, grounded, notes = enforce("Light is fast [1, 9].", contexts)

    assert cleaned == "Light is fast [1]."
    assert grounded is True
    assert any("9" in note for note in notes)


# --------------------------------------------------------------------------- #
# enforce
# --------------------------------------------------------------------------- #
def test_enforce_returns_refusal_verbatim_for_a_refusal_answer(contexts) -> None:
    cleaned, grounded, notes = enforce(REFUSAL, contexts)

    assert cleaned == REFUSAL
    assert grounded is False
    assert isinstance(notes, list)


def test_enforce_marks_empty_answer_ungrounded(contexts) -> None:
    cleaned, grounded, _ = enforce("", contexts)

    assert cleaned == "" or cleaned == REFUSAL
    assert grounded is False


def test_enforce_marks_whitespace_only_answer_ungrounded(contexts) -> None:
    cleaned, grounded, _ = enforce("   \n\t ", contexts)

    assert cleaned.strip() == "" or cleaned == REFUSAL
    assert grounded is False


def test_enforce_accepts_a_cited_answer(contexts) -> None:
    answer = "Light travels with a velocity c = 300,000 km./sec [1]."
    cleaned, grounded, _ = enforce(answer, contexts)

    assert grounded is True
    assert "[1]" in cleaned
    assert cleaned != REFUSAL


def test_enforce_strips_fabricated_citation_from_answer(contexts) -> None:
    """Only contexts that were actually supplied may be cited."""
    cleaned, _, _ = enforce("Light travels at c [1]. Einstein says so [7].", contexts)

    assert "[7]" not in cleaned
    assert "[1]" in cleaned


def test_enforce_refuses_when_no_context_reaches_the_floor() -> None:
    """``enforce`` is the last line of defence: a below-floor context is not answered from."""
    weak = [_chunk(1, "Barely related text.", score=0.02)]
    cleaned, grounded, notes = enforce("A confident guess [1].", weak, min_score=0.15)

    assert cleaned == REFUSAL
    assert grounded is False
    assert any("min_score" in note for note in notes)


def test_enforce_is_idempotent_on_a_clean_grounded_answer(contexts) -> None:
    answer = "Light travels with a velocity c = 300,000 km./sec [1]."
    once, _, _ = enforce(answer, contexts)
    twice, _, _ = enforce(once, contexts)
    assert once == twice


# --------------------------------------------------------------------------- #
# guardrail notes must state exactly what changed, in the marker's own terms
# --------------------------------------------------------------------------- #
def test_a_note_counts_markers_not_indices_and_quotes_the_text() -> None:
    """``[1, 9, 9]`` is one marker carrying two distinct bad indices, not two markers."""
    cleaned, notes = strip_invalid_citations("Both effects [1, 9, 9].", 2)

    assert cleaned == "Both effects [1]."
    assert len(notes) == 1
    assert "1 citation marker" in notes[0]
    assert "citation markers" not in notes[0]
    assert "[1, 9, 9]" in notes[0] and "[1]" in notes[0]


def test_a_rewritten_group_is_reported_not_only_the_removal() -> None:
    """A group edited in place (``[1, 9]`` -> ``[1]``) used to be silently rewritten."""
    cleaned, notes = strip_invalid_citations("Both effects [1, 9].", 2)

    assert cleaned == "Both effects [1]."
    assert notes, "a rewritten marker must be reported"
    assert any("[1, 9]" in note and "-> [1]" in note for note in notes)


def test_a_note_quotes_a_non_ascii_marker_as_written() -> None:
    """The note used to reprint the parsed integer (``[123]``) instead of the text."""
    cleaned, notes = strip_invalid_citations("Claim [\u0661\u0662\u0663].", 2)

    assert cleaned == "Claim."
    assert notes
    assert "\u0661\u0662\u0663" in notes[0]
    assert "[123]" not in notes[0]


def test_a_note_with_no_contexts_does_not_print_an_empty_range() -> None:
    """``outside 1..0`` is not a range anyone can act on."""
    cleaned, notes = strip_invalid_citations("Claim [1].", 0)

    assert cleaned == "Claim."
    assert notes
    assert "1..0" not in notes[0]
    assert "no contexts" in notes[0]


def test_a_repeated_removed_marker_is_counted_every_time() -> None:
    cleaned, notes = strip_invalid_citations("One [9], two [9].", 2)

    assert cleaned == "One, two."
    assert notes
    assert "2 citation markers" in notes[0]
    assert "[9] x2" in notes[0]


# --------------------------------------------------------------------------- #
# unicode digits: a marker the frontend cannot chip must not survive as a citation
# --------------------------------------------------------------------------- #
def test_the_citation_grammar_is_ascii_only() -> None:
    """The UI chips ``\\[(\\d+)\\]`` with ASCII digits; the parser must agree."""
    assert CITATION_RE.search("[1]") is not None
    for marker in ("[\u0661]", "[\uff11]", "[\u0967]"):
        assert CITATION_RE.search(marker) is None, marker


@pytest.mark.parametrize("marker", ["[\u0661]", "[\uff11]", "[\u0661\u0662\u0663]", "[\u0967\u0968]"])
def test_a_non_ascii_marker_is_rejected(marker: str) -> None:
    cleaned, notes = strip_invalid_citations(f"Light is fast {marker}.", 3)

    assert cleaned == "Light is fast."
    assert notes


# --------------------------------------------------------------------------- #
# a malformed marker must not survive unvalidated
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("marker", "expected"),
    [
        ("[1,]", "[1]"),
        ("[,1]", "[1]"),
        ("[1;2]", "[1, 2]"),
        ("[1 2]", "[1, 2]"),
        ("[1-3]", None),
        ("[0x1]", None),
        ("[1.0]", None),
        ("[1, 5-9]", "[1]"),
        ("[1, 4]", "[1]"),
    ],
)
def test_a_malformed_marker_is_normalised_or_removed(marker: str, expected: str | None) -> None:
    """Two contexts were supplied: no shape may carry an index the reader cannot trust."""
    cleaned, notes = strip_invalid_citations(f"Claim {marker}.", 2)

    assert cleaned == (f"Claim {expected}." if expected else "Claim.")
    assert notes, f"{marker} changed the answer but emitted no note"


def test_a_fabricated_range_inside_a_group_is_dropped() -> None:
    """``[1, 5-9]`` used to keep the invented range 5-9 verbatim."""
    cleaned, notes = strip_invalid_citations("Claim [1, 5-9].", 2)

    assert cleaned == "Claim [1]."
    assert "5-9" not in cleaned
    assert notes


@pytest.mark.parametrize("marker", ["[sic]", "[see note]", "[N/A]"])
def test_bracketed_prose_is_not_a_citation_and_is_left_alone(marker: str) -> None:
    answer = f"Claim {marker} here."
    cleaned, notes = strip_invalid_citations(answer, 2)

    assert cleaned == answer
    assert notes == []


# --------------------------------------------------------------------------- #
# the retrieval floor is inclusive, in both directions of the boundary
# --------------------------------------------------------------------------- #
def test_a_context_exactly_at_the_floor_is_answered_from() -> None:
    """``retriever.search`` keeps ``score >= min_score``; the guardrail must agree."""
    at_floor = [_chunk(1, "Barely related text.", score=0.15)]

    cleaned, grounded, notes = enforce("A claim [1].", at_floor, min_score=0.15)

    assert cleaned == "A claim [1]."
    assert grounded is True
    assert not any("min_score" in note for note in notes)


def test_a_context_below_the_floor_is_still_refused() -> None:
    below = [_chunk(1, "Barely related text.", score=0.1499)]

    cleaned, grounded, notes = enforce("A claim [1].", below, min_score=0.15)

    assert cleaned == REFUSAL
    assert grounded is False
    assert any("min_score" in note for note in notes)


# --------------------------------------------------------------------------- #
# an oversized answer is capped, not passed through
# --------------------------------------------------------------------------- #
def test_an_oversized_answer_is_capped_with_a_note(contexts) -> None:
    """A 200 KB model answer used to be returned unchanged, to be stored and rendered."""
    huge = ("light propagates " * 12_500) + "in straight lines [1]."
    assert len(huge) > 200_000

    cleaned, grounded, notes = enforce(huge, contexts)

    assert len(cleaned) <= MAX_ANSWER_CHARS
    assert any("truncated" in note for note in notes)
    assert grounded is True


def test_a_normal_answer_is_not_truncated(contexts) -> None:
    answer = "Light travels with a velocity c = 300,000 km./sec [1]."

    cleaned, _, notes = enforce(answer, contexts)

    assert cleaned == answer
    assert not any("truncated" in note for note in notes)
