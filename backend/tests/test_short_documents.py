"""A short, structured document answers the questions people actually ask it.

The owner uploaded a one-page menu, asked "what is this?" and was told it was
not in the document. Everything here is that failure, taken apart.
"""

from __future__ import annotations

import pytest
from app.rag.chunker import chunk_text
from app.rag.generator import ExtractiveGenerator
from app.rag.guardrails import REFUSAL
from app.rag.loaders import _label_table_rows
from app.rag.sentences import split_units
from app.rag.types import RetrievedChunk

MENU = (
    "THE LAUNCH MENU\n\nStarters\nRoasted pumpkin soup with sage oil - 240\n"
    "Charred corn ribs with lime salt - 280\n\nMains\nSlow-cooked lamb with olive mash - 620\n\n"
    "Service runs from 6pm to 11pm, Tuesday to Sunday.\n"
)
WRAPPED = (
    "The present book is intended to give an exact insight into the\n"
    "theory of relativity to those readers who are interested in it\n"
    "but are not conversant with mathematics.\n"
)


def _context(text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="c", document_id="d", document_title="THE LAUNCH MENU",
        text=text, ordinal=0, score=1.0,
    )


def test_a_menus_lines_survive_chunking() -> None:
    assert split_units(chunk_text(MENU)[0])[:3] == [
        "THE LAUNCH MENU", "Starters", "Roasted pumpkin soup with sage oil - 240",
    ]


def test_a_hard_wrapped_paragraph_stays_one_sentence() -> None:
    """A book wrapped at the margin must not become one fragment per line."""
    units = split_units(chunk_text(WRAPPED)[0])
    assert len(units) == 1 and "into the theory" in units[0]


def test_a_table_row_carries_its_column_headers() -> None:
    table = "| Plan | Data retention |\n|---|---|\n| Enterprise | 60 months |\n"
    assert "| Plan: Enterprise | Data retention: 60 months |" in _label_table_rows(table)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("how much is the lamb", "620"),      # one word, and it is in the answer
        ("when are you open", "6pm"),         # one word, and the hours are there
        ("whats on the menu", "soup"),        # one word once the apostrophe is gone
    ],
)
def test_a_short_question_is_answered_from_a_short_document(question, expected) -> None:
    answer = ExtractiveGenerator().generate(question, [_context(MENU)], whole=True).text
    assert expected in answer and answer != REFUSAL


def test_a_generic_one_word_question_is_refused_in_a_corpus_too_big_to_show() -> None:
    """"how is it done?" matches any sentence, so it is evidence of nothing.

    With the whole of a short document in hand there is something honest to do
    instead -- show it -- but here there is not.
    """
    context = _context("It is about the way in which it is done.")
    assert ExtractiveGenerator().generate("how is it done?", [context]).text == REFUSAL
    shown = ExtractiveGenerator().generate("how is it done?", [context], whole=True).text
    assert shown != REFUSAL and "the way in which it is done" in shown


def test_a_duration_answers_when() -> None:
    context = _context("The carbon cartridge is replaced every 90 days.")
    answer = ExtractiveGenerator().generate("When is the carbon cartridge replaced?", [context])
    assert "90 days" in answer.text
