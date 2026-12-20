"""Tests for :mod:`app.rag.loaders` that the ingest tests cannot express.

Each test here is a regression test for a finding in
``audit-loading-chunking.md`` (F19) or ``docqa-audit-report-2.md`` (F9): text
that is invisible, and text that is not text at all.
"""

from __future__ import annotations

import codecs
import random
from pathlib import Path

import pytest
from app.rag.loaders import UnsupportedDocument, load_document

#: A sentence long enough to survive every "is this real text?" check.
SENTENCE = "The quarterly revenue was 42 crore rupees, up from 31 crore last year."


def _write(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path


# --------------------------------------------------------------------------- #
# F19 - invisible-only text is empty text
# --------------------------------------------------------------------------- #
def test_a_page_of_only_zero_width_spaces_yields_no_pages(tmp_path: Path) -> None:
    """A page of U+200B is a page of nothing, not a chunk of invisible text."""
    path = _write(tmp_path / "blank.txt", "\u200b \u200b\n\u200b\u200b\n".encode())

    assert load_document(path) == []


def test_zero_width_characters_are_removed_from_real_text(tmp_path: Path) -> None:
    path = _write(tmp_path / "spaced.txt", f"Hello\u200b {SENTENCE}\ufeff\n".encode())

    pages = load_document(path)

    assert pages
    assert "\u200b" not in pages[0].text
    assert "\ufeff" not in pages[0].text
    assert pages[0].text.startswith("Hello The quarterly revenue")


def test_a_joiner_inside_a_devanagari_word_is_preserved(tmp_path: Path) -> None:
    """ZWJ/ZWNJ are load-bearing in Indic scripts, so only ZWSP/BOM are stripped."""
    word = "\u0915\u094d\u200d\u0937"  # क्ष with an explicit ZWJ
    path = _write(tmp_path / "hindi.txt", f"{word} \u0928\u092e\u0938\u094d\u0924\u0947\n".encode())

    pages = load_document(path)

    assert pages
    assert "\u200d" in pages[0].text


# --------------------------------------------------------------------------- #
# F9 (fuzz) - encoding detection and binary rejection
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("bom", "encoding"),
    [
        (codecs.BOM_UTF16_LE, "utf-16-le"),
        (codecs.BOM_UTF16_BE, "utf-16-be"),
        (codecs.BOM_UTF32_LE, "utf-32-le"),
        (codecs.BOM_UTF8, "utf-8"),
    ],
)
def test_a_bom_is_honoured(tmp_path: Path, bom: bytes, encoding: str) -> None:
    """A UTF-16 file used to be read as UTF-8: NULs in the text, mojibake title."""
    data = bom + SENTENCE.encode(encoding)
    path = _write(tmp_path / "bom.txt", data)

    pages = load_document(path)

    assert pages
    assert pages[0].text.startswith("The quarterly revenue")
    assert "\x00" not in pages[0].text


def test_bomless_utf16_is_rejected_rather_than_indexed_as_mojibake(tmp_path: Path) -> None:
    path = _write(tmp_path / "bomless.txt", SENTENCE.encode("utf-16-le"))

    with pytest.raises(UnsupportedDocument) as excinfo:
        load_document(path)

    message = str(excinfo.value)
    assert "not readable as text" in message
    assert "UTF-8" in message


def test_a_binary_file_with_a_text_suffix_is_rejected(tmp_path: Path) -> None:
    """2 000 random bytes used to become a searchable document of garbage."""
    path = _write(tmp_path / "binary.md", random.Random(7).randbytes(2_000))

    with pytest.raises(UnsupportedDocument) as excinfo:
        load_document(path)

    assert "not readable as text" in str(excinfo.value)


def test_a_large_binary_file_is_rejected_before_it_is_chunked(tmp_path: Path) -> None:
    """5 MB of random bytes was 1 255 chunks of noise."""
    path = _write(tmp_path / "random.txt", random.Random(11).randbytes(1_000_000))

    with pytest.raises(UnsupportedDocument):
        load_document(path)


def test_binary_html_is_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path / "page.html", random.Random(3).randbytes(2_000))

    with pytest.raises(UnsupportedDocument):
        load_document(path)


def test_a_few_bad_bytes_do_not_reject_a_whole_document(tmp_path: Path) -> None:
    """Lenient UTF-8 is still lenient: one stray Latin-1 byte is not a binary file."""
    data = f"{SENTENCE}\n".encode() * 4 + b"caf\xe9\n"

    pages = load_document(_write(tmp_path / "latin1.txt", data))

    assert pages
    assert "quarterly revenue" in pages[0].text
