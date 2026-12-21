"""Unit tests for the answer generators, aimed at the offline extractive path.

The measurement study behind these tests is ``RAG_QA_eval_report.md``: retrieval
is not the bottleneck (hit-rate@5 = 1.000), every failure is in the extractive
answerer, and each test below pins one of the four defects it found.

* the sentence splitter silently deleted 27.4% of the corpus;
* sentence selection lost the gold sentence to a question-echoing one;
* refusal needed zero token overlap, which never happens, so nothing was ever
  refused;
* ``Usage.prompt_tokens`` reported the question, not the prompt.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from app.rag.chunker import estimate_tokens
from app.rag.generator import (
    MAX_ANSWER_SENTENCES,
    MIN_ANSWER_COVERAGE,
    TRUNCATION_MARKER,
    ExtractiveGenerator,
    GeminiGenerator,
    _coverage,
)
from app.rag.guardrails import REFUSAL
from app.rag.prompt import build_prompt
from app.rag.sentences import is_table_scaffolding, split_units
from app.rag.types import RetrievedChunk

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCUMENTS = REPO_ROOT / "eval" / "documents"

HANDBOOK_PLANS = (
    "Meridian is sold in three plans: **Starter**, **Growth** and **Enterprise**. "
    "| Plan | Seats included | Monthly event quota | Data retention | Support SLA | "
    "|---|---|---|---|---| "
    "| Starter | 5 | 2 million events | 6 months | 2 business days | "
    "| Growth | 25 | 25 million events | 24 months | 8 business hours | "
    "| Enterprise | Unlimited | Custom (default 250 million) | 60 months | 1 hour, 24x7 | "
    "Overage is billed at INR 0.42 per thousand events on Starter, INR 0.31 per thousand "
    "on Growth, and is included up to the contractual ceiling on Enterprise."
)

LIGHT_TEXT = (
    "There is hardly a simpler law in physics than that according to which light is "
    "propagated in empty space. Every child at school knows, or believes he knows, that "
    "this propagation takes place in straight lines with a velocity _c_ = 300,000 km./sec."
)


def _context(text: str, score: float = 0.9, index: int = 0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"chunk-{index}",
        document_id="doc-1",
        document_title="Sample",
        text=text,
        ordinal=index,
        page=1,
        heading=None,
        score=score,
        dense_score=score,
        lexical_score=0.5,
    )


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


# --------------------------------------------------------------------------- #
# 1. the splitter must not delete text
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["product_handbook.md", "relativity.txt"])
def test_every_word_of_an_evaluation_document_survives_the_splitter(name: str) -> None:
    """The old splitter dropped 27.4% of the corpus; not one word may go now."""
    document = (DOCUMENTS / name).read_text(encoding="utf-8")
    covered: set[str] = set()
    for unit in split_units(document):
        covered.update(unit.split())

    missing = sorted({word for word in document.split() if word not in covered})
    assert missing == []


def test_table_rows_become_their_own_units() -> None:
    units = split_units(HANDBOOK_PLANS)

    assert "| Growth | 25 | 25 million events | 24 months | 8 business hours |" in units
    assert "| Enterprise | Unlimited | Custom (default 250 million) | 60 months | 1 hour, 24x7 |" in units


def test_a_sentence_after_a_table_row_is_still_a_sentence() -> None:
    units = split_units(HANDBOOK_PLANS)

    assert "Overage is billed at INR 0.42 per thousand events on Starter, INR 0.31 per thousand on Growth, and is included up to the contractual ceiling on Enterprise." in units


def test_bracketed_and_lowercase_openings_are_kept() -> None:
    """A fact starting with ``[Note]`` or mid-sentence must stay visible."""
    units = split_units(
        "[Note] The equation E = mc2 has been thoroughly proved time and again. "
        "as we find from experience, the ratio of the gravitational to the inertial mass "
        "must likewise be the same for all bodies."
    )

    assert any(unit.startswith("[Note]") for unit in units)
    assert any(unit.startswith("as we find from experience") for unit in units)


def test_a_closing_bracket_after_a_full_stop_is_not_eaten() -> None:
    units = split_units("He arrived late (see point.) and left early.")

    assert any("point.)" in unit for unit in units)


def test_table_header_and_rule_row_are_not_offered_as_answers() -> None:
    """Column labels out-match the row that holds the numbers; they must not win."""
    generator = ExtractiveGenerator()
    contexts = [_context(HANDBOOK_PLANS)]

    selected = generator._select("How many events does the Growth plan include?", contexts)
    text = " ".join(sentence for _, sentence in selected)

    assert "| Growth | 25 | 25 million events |" in text
    assert "Seats included" not in text


# --------------------------------------------------------------------------- #
# 2. selection
# --------------------------------------------------------------------------- #
def test_every_answer_line_carries_its_context_marker() -> None:
    contexts = [_context(LIGHT_TEXT, 0.9, 0), _context("A clock goes more slowly when at rest.", 0.8, 1)]

    answer = ExtractiveGenerator().generate("How fast is light in empty space?", contexts)

    assert answer.text != REFUSAL
    for line in answer.text.splitlines():
        assert re.match(r"^- \[\d+\] \S", line)


def test_answer_is_capped_at_the_sentence_limit() -> None:
    contexts = [
        _context(
            "Light is constant for observers. "
            "Observers measure light the same way. "
            "Light speed does not change for observers. "
            "Observers and light define spacetime. "
            "Light and observers are inseparable."
        )
    ]

    answer = ExtractiveGenerator().generate("How do observers measure light?", contexts)

    assert len(answer.text.splitlines()) <= MAX_ANSWER_SENTENCES


def test_the_answer_quotes_the_context_and_invents_nothing() -> None:
    contexts = [_context(LIGHT_TEXT)]

    answer = ExtractiveGenerator().generate("What is the velocity of light?", contexts)

    source = _normalise(LIGHT_TEXT)
    for line in answer.text.splitlines():
        quoted = _normalise(line.split("] ", 1)[1])
        assert quoted in source


def test_a_value_bearing_sentence_beats_a_question_echo() -> None:
    """q01: the echo shares four terms, the gold shares one and states the value."""
    contexts = [_context(LIGHT_TEXT)]

    answer = ExtractiveGenerator().generate(
        "What value does the book give for the velocity of light propagated in empty space?",
        contexts,
    )

    assert "300,000" in answer.text


def test_a_rare_query_term_outweighs_a_common_one() -> None:
    """IDF weighting: a sentence about the rare term must be offered."""
    common = " ".join(["Light is propagated in empty space."] * 1)
    rare = "The deflection at grazing incidence is 1.7 seconds of arc."
    filler = " ".join(
        "Light in empty space is the same for every observer." for _ in range(6)
    )
    contexts = [_context(f"{filler} {common} {rare}")]

    answer = ExtractiveGenerator().generate(
        "By how much is light deflected at grazing incidence?", contexts
    )

    assert "1.7 seconds of arc" in answer.text


def test_the_best_sentence_of_each_context_is_taken_before_a_second() -> None:
    contexts = [
        _context("Light is propagated in empty space with a velocity of 300,000 km./sec.", 0.9, 0),
        _context("Light is propagated in empty space, and light is fast.", 0.8, 1),
    ]

    answer = ExtractiveGenerator().generate("What is the velocity of light?", contexts)

    assert "[1]" in answer.text
    assert "[2]" in answer.text


def test_a_sentence_duplicated_by_chunk_overlap_is_quoted_once() -> None:
    sentence = "The rigid rod is thus shorter when in motion than when at rest."
    contexts = [
        _context(f"{sentence} And the more quickly it is moving, the shorter is the rod.", 0.9, 0),
        _context(f"If now we suppose the rod to move, {sentence}", 0.8, 1),
    ]

    answer = ExtractiveGenerator().generate("How does a rigid rod behave in motion?", contexts)

    assert answer.text.count("shorter when in motion than when at rest") == 1


def test_the_word_budget_is_respected() -> None:
    sentence = " ".join(["light"] * 30) + " is propagated."
    contexts = [_context(" ".join([sentence] * 4))]

    answer = ExtractiveGenerator(max_words=70).generate("How is light propagated?", contexts)

    assert len(answer.text.split()) <= 70 + 4  # one marker per line


# --------------------------------------------------------------------------- #
# 3. refusal
# --------------------------------------------------------------------------- #
def test_refuses_when_the_answer_covers_too_little_of_the_question() -> None:
    """q15: the words overlap enough to select a sentence, not enough to answer."""
    contexts = [_context("Light is propagated in straight lines.", 0.9)]

    answer = ExtractiveGenerator().generate(
        "What value does the book give for the velocity of light propagated in empty space?",
        contexts,
    )

    assert answer.text == REFUSAL


def test_does_not_refuse_a_question_the_context_answers() -> None:
    contexts = [_context(LIGHT_TEXT, 0.9)]

    answer = ExtractiveGenerator().generate(
        "What is the velocity of light propagated in empty space?", contexts
    )

    assert answer.text != REFUSAL


def test_refuses_when_no_sentence_shares_a_term() -> None:
    answer = ExtractiveGenerator().generate("What is the capital of France?", [_context(LIGHT_TEXT)])

    assert answer.text == REFUSAL


def test_refuses_when_a_phone_number_is_asked_for_and_absent() -> None:
    """h10: the document names the channel but never gives the number."""
    contexts = [
        _context(
            "Support is available by in-app chat, email at support@example.com and a "
            "24x7 phone line for Enterprise customers.",
            0.9,
        )
    ]

    answer = ExtractiveGenerator().generate(
        "What is the phone number of the 24x7 support line?", contexts
    )

    assert answer.text == REFUSAL


def test_answers_when_the_phone_number_is_present() -> None:
    contexts = [
        _context(
            "Support is available on the 24x7 phone line for Enterprise customers at "
            "+91 80 4000 1234.",
            0.9,
        )
    ]

    answer = ExtractiveGenerator().generate(
        "What is the phone number of the 24x7 support line?", contexts
    )

    assert "+91 80 4000 1234" in answer.text


def test_the_refusal_threshold_is_a_module_constant_with_a_sane_value() -> None:
    # One threshold only: coverage. An absolute score floor was removed because
    # it cannot separate answerable from unanswerable across corpora.
    assert 0.0 < MIN_ANSWER_COVERAGE < 1.0


def test_coverage_measures_the_share_of_question_words_present() -> None:
    question = "What is the velocity of light in empty space?"

    # content words: velocity, light, empty, space
    assert _coverage(question, "light is propagated in empty space") == pytest.approx(0.75)
    assert _coverage(question, "nothing relevant here") == 0.0
    assert _coverage(question, "") == 0.0


# --------------------------------------------------------------------------- #
# 4. usage accounting
# --------------------------------------------------------------------------- #
def test_usage_reports_the_prompt_that_would_really_be_sent() -> None:
    contexts = [_context(LIGHT_TEXT, 0.9, 0), _context("A clock goes slowly.", 0.8, 1)]
    question = "What is the velocity of light in empty space?"

    answer = ExtractiveGenerator().generate(question, contexts)

    assert answer.usage.prompt_tokens == estimate_tokens(build_prompt(question, contexts))
    assert answer.usage.prompt_tokens > estimate_tokens(question) * 5
    assert answer.usage.completion_tokens == estimate_tokens(answer.text)
    assert answer.usage.total_tokens == (
        answer.usage.prompt_tokens + answer.usage.completion_tokens
    )


def test_stream_reports_usage_and_the_same_answer() -> None:
    contexts = [_context(LIGHT_TEXT, 0.9)]
    question = "What is the velocity of light in empty space?"
    generator = ExtractiveGenerator()

    expected = generator.generate(question, contexts)
    streamed = "".join(generator.stream(question, contexts))

    assert streamed == expected.text
    assert generator.last_usage.prompt_tokens == expected.usage.prompt_tokens


# --------------------------------------------------------------------------- #
# 8. fragments must not rescue an unanswerable question
# --------------------------------------------------------------------------- #
def test_a_footnote_fragment_is_not_a_candidate_sentence() -> None:
    """A 2-token fragment carries query terms by coincidence.

    Regression: "[14] Cf." was selected as a sentence, which matched "14" in
    "carbon-14" and pushed coverage from 0.25 to exactly 0.50 - clearing the
    floor, so an out-of-scope question was answered confidently.
    """
    from app.rag.sentences import has_words

    assert has_words("This applies also to everyday life.") is True
    assert has_words("[14] Cf.") is False
    assert has_words("p. 27") is False
    # a markdown row has no 3+ letter word, so the caller must keep rows
    # separately rather than dropping them here
    assert has_words("| Starter | Growth | Enterprise |") is True


def test_an_out_of_scope_question_is_refused_even_when_a_word_coincides() -> None:
    contexts = [
        _context(
            "This applies not only to scientific description, but also to "
            "everyday life. [14] Cf. the remarks in the appendix.",
            0.28,
        )
    ]

    answer = ExtractiveGenerator().generate("What is the half-life of carbon-14?", contexts)

    assert answer.text == REFUSAL


# --------------------------------------------------------------------------- #
# 5. the word budget is a budget (audit §10 / §4 of the generator findings)
# --------------------------------------------------------------------------- #
def test_one_long_sentence_is_truncated_to_the_word_budget() -> None:
    """A 5,000-word sentence used to be served whole against ``max_words=180``.

    ``if picked and length > budget`` exempted the *first* pick and nothing
    truncated afterwards, so an OCR'd page or a table flattened without
    sentence terminators produced a 30 KB "grounded" answer.
    """
    big = " ".join(["light propagates"] * 2500) + "."
    contexts = [_context(big)]

    answer = ExtractiveGenerator(max_words=180).generate("How is light propagated?", contexts)

    assert answer.text != REFUSAL
    # "- [1] " is the marker; the sentence itself must fit the budget
    assert len(answer.text.split()) <= 180 + 2
    assert len(answer.text) < 2_000
    assert answer.truncated is True
    assert answer.text.rstrip().endswith(TRUNCATION_MARKER)


def test_a_short_answer_is_not_marked_truncated() -> None:
    answer = ExtractiveGenerator().generate("What is the velocity of light?", [_context(LIGHT_TEXT)])

    assert answer.text != REFUSAL
    assert answer.truncated is False
    assert TRUNCATION_MARKER not in answer.text


def test_the_truncation_happens_on_a_word_boundary() -> None:
    big = " ".join(["light propagated"] + [f"w{index}" for index in range(399)])
    contexts = [_context(f"{big}.")]

    answer = ExtractiveGenerator(max_words=40).generate("How is light propagated?", contexts)

    assert answer.text != REFUSAL
    quoted = answer.text.split("] ", 1)[1]
    words = quoted.split()
    assert len(words) == 40
    assert words[0] == "light"
    # whole words only: the cut word is the 40th, marked, never a fragment
    assert words[-1] == f"w37{TRUNCATION_MARKER}"


def test_the_gemini_fallback_respects_the_word_budget() -> None:
    """The offline fallback is the same generator, so the budget applies there too."""
    big = " ".join(["light propagates"] * 2500) + "."
    generator = GeminiGenerator(api_key=None)

    answer = generator.generate("How is light propagated?", [_context(big)])

    assert answer.degraded is True
    assert len(answer.text.split()) <= 180 + 2
    assert answer.truncated is True


# --------------------------------------------------------------------------- #
# 6. a pipe table's header row without leading pipes (audit §12)
# --------------------------------------------------------------------------- #
PIPE_FREE_TABLE = (
    "Plan | Seats included | Quota\n"
    "--- | --- | ---\n"
    "Starter | 5 | 2 million events\n"
    "Growth | 25 | 25 million events\n"
)


def test_a_header_row_without_leading_pipes_is_not_an_answer() -> None:
    """``is_table_scaffolding`` only matched ``^\\|...\\|$``, so this header won."""
    generator = ExtractiveGenerator()
    contexts = [_context(PIPE_FREE_TABLE)]

    selected = generator._select("How many seats does the Growth plan include?", contexts)
    text = " ".join(sentence for _, sentence in selected)

    assert "Seats included" not in text
    assert "Quota" not in text
    assert "Growth | 25" in text


def test_the_pipe_free_table_header_never_reaches_the_answer() -> None:
    answer = ExtractiveGenerator().generate(
        "What is the Growth plan quota in million events?", [_context(PIPE_FREE_TABLE)]
    )

    assert answer.text != REFUSAL
    assert "Seats included" not in answer.text
    assert "25 million events" in answer.text


def test_table_scaffolding_is_recognised_with_or_without_leading_pipes() -> None:
    rule = "--- | --- | ---"
    piped_rule = "| --- | --- |"
    header = "Plan | Seats included | Quota"

    assert is_table_scaffolding([rule], 0) is True
    assert is_table_scaffolding([piped_rule], 0) is True
    assert is_table_scaffolding([header, rule], 0) is True
    assert is_table_scaffolding([f"| {header} |", piped_rule], 0) is True
    # prose is not scaffolding, however many hyphens it has
    assert is_table_scaffolding([header], 0) is False
    assert is_table_scaffolding(["A well-known 24x7 phone line"], 0) is False
    assert is_table_scaffolding(["Seats included - see above"], 0) is False


# --------------------------------------------------------------------------- #
# 7. an empty question / answer can never be a grounded answer (audit §10)
# --------------------------------------------------------------------------- #
def test_coverage_of_an_empty_question_or_answer_is_zero() -> None:
    assert _coverage("", "") == 0.0
    assert _coverage("", "light is fast") == 0.0
    assert _coverage("how fast is light", "") == 0.0
    assert _coverage("???", "") == 0.0


@pytest.mark.parametrize(
    "contexts",
    [
        pytest.param([], id="no-contexts"),
        pytest.param([_context("")], id="empty-text"),
        pytest.param([_context("   \n\n  ")], id="blank-text"),
        pytest.param([_context("--- | ---")], id="scaffolding-only"),
    ],
)
def test_no_empty_answer_is_ever_returned(contexts: list[RetrievedChunk]) -> None:
    answer = ExtractiveGenerator().generate("How fast is light?", contexts)

    assert answer.text == REFUSAL
    assert answer.text.strip()


def test_an_empty_question_is_refused_not_answered() -> None:
    answer = ExtractiveGenerator().generate("", [_context(LIGHT_TEXT)])

    assert answer.text == REFUSAL


# --------------------------------------------------------------------------- #
# 8. a one-content-word question is not evidence (audit §15)
# --------------------------------------------------------------------------- #
def test_a_question_with_one_content_word_is_refused() -> None:
    """"how is it done?" has one content word, so coverage is 1.0 on anything."""
    contexts = [_context("It is about the way in which it is done.")]

    answer = ExtractiveGenerator().generate("how is it done?", contexts)

    assert answer.text == REFUSAL


def test_a_question_with_no_content_words_is_refused() -> None:
    contexts = [_context(LIGHT_TEXT)]

    assert ExtractiveGenerator().generate("???", contexts).text == REFUSAL
    assert ExtractiveGenerator().generate("😀😀", contexts).text == REFUSAL


def test_a_specific_question_still_gets_its_answer() -> None:
    """The gate is on the question's specificity, not on its length."""
    answer = ExtractiveGenerator().generate(
        "What is the velocity of light in empty space?", [_context(LIGHT_TEXT)]
    )

    assert answer.text != REFUSAL
    assert "300,000" in answer.text
