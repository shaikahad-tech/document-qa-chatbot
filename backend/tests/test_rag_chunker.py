"""Unit tests for the chunker: overlap, page boundaries, short-chunk merging."""

from __future__ import annotations

import itertools

import pytest
from app.rag.chunker import MIN_CHUNK_WORDS, chunk_pages, chunk_text, estimate_tokens
from app.rag.types import Page


def _words(count: int, prefix: str = "w") -> list[str]:
    return [f"{prefix}{index:03d}" for index in range(count)]


def _page(count: int, number: int, prefix: str = "w", heading: str | None = None) -> Page:
    return Page(text=" ".join(_words(count, prefix)), number=number, heading=heading)


# --------------------------------------------------------------------------- #
# chunk_text
# --------------------------------------------------------------------------- #
def test_chunk_text_blank_input_returns_no_chunks() -> None:
    assert chunk_text("") == []
    assert chunk_text("   \n\t ") == []


def test_chunk_text_short_input_is_one_chunk() -> None:
    chunks = chunk_text(" ".join(_words(5)), size_words=220)
    assert chunks == [" ".join(_words(5))]


def test_chunk_text_windows_have_expected_overlap() -> None:
    words = _words(31)
    chunks = chunk_text(" ".join(words), size_words=10, overlap_words=3)

    # 10-word windows stepping by 7: starts at 0, 7, 14, 21 (which reaches the end)
    assert len(chunks) == 4
    assert chunks[0].split() == words[0:10]
    assert chunks[-1].split() == words[21:31]
    for previous, following in itertools.pairwise(chunks):
        assert previous.split()[-3:] == following.split()[:3]


def test_chunk_text_covers_every_word_in_order() -> None:
    words = _words(240)
    chunks = chunk_text(" ".join(words), size_words=40, overlap_words=8)

    covered = {word for chunk in chunks for word in chunk.split()}
    assert covered == set(words)
    # consecutive windows share exactly `overlap_words`, so no text is lost at a seam
    for previous, following in itertools.pairwise(chunks):
        assert previous.split()[-8:] == following.split()[:8]


def test_chunk_text_respects_size_budget() -> None:
    chunks = chunk_text(" ".join(_words(500)), size_words=50, overlap_words=10)
    assert all(len(chunk.split()) <= 50 for chunk in chunks)


def test_chunk_text_rejects_an_overlap_as_large_as_the_window() -> None:
    """``overlap >= size`` is a configuration error, not something to clamp.

    It used to be clamped to ``size - 1`` so the loop made progress, which
    re-emits almost the whole window on every step: a 10,000-word page at
    220/220 became 9,781 chunks (215x the text) before the ingest chunk cap
    noticed. Failing loudly is the only way the operator finds out.
    """
    with pytest.raises(ValueError) as excinfo:
        chunk_text(" ".join(_words(20)), size_words=5, overlap_words=5)
    message = str(excinfo.value)
    assert "overlap_words (5)" in message
    assert "size_words (5)" in message

    with pytest.raises(ValueError):
        chunk_text(" ".join(_words(20)), size_words=5, overlap_words=9)


def test_a_ten_thousand_word_page_at_220_220_is_rejected_not_multiplied() -> None:
    """The audit's degenerate case: 10,000 words at 220/220 was 9,781 chunks."""
    page = Page(text=" ".join(f"w{index}" for index in range(10_000)), number=1)

    with pytest.raises(ValueError):
        chunk_pages([page], size_words=220, overlap_words=220)

    # One word less of overlap is still a valid (if wasteful) geometry.
    chunks = chunk_pages([page], size_words=220, overlap_words=219)
    assert 40 <= len(chunks) <= 10_000


def test_chunk_pages_rejects_a_bad_window_before_reading_any_page() -> None:
    """Validation happens up front, so it cannot depend on the pages given."""
    with pytest.raises(ValueError):
        chunk_pages([], size_words=10, overlap_words=10)
    with pytest.raises(ValueError):
        chunk_pages([], size_words=0, overlap_words=0)


def test_a_negative_overlap_is_clamped_to_zero() -> None:
    """A negative overlap is meaningless but harmless; it means "no overlap"."""
    assert chunk_text(" ".join(_words(20)), size_words=10, overlap_words=-5) == chunk_text(
        " ".join(_words(20)), size_words=10, overlap_words=0
    )


# --------------------------------------------------------------------------- #
# chunk_pages
# --------------------------------------------------------------------------- #
def test_chunks_never_cross_page_boundaries() -> None:
    pages = [_page(120, 1, "p1_"), _page(120, 2, "p2_")]
    chunks = chunk_pages(pages, size_words=40, overlap_words=10)

    assert chunks
    for chunk in chunks:
        tokens = chunk.text.split()
        assert all(token.startswith("p1_") for token in tokens) or all(
            token.startswith("p2_") for token in tokens
        )
    assert {chunk.page for chunk in chunks} == {1, 2}


def test_ordinals_are_global_and_zero_based() -> None:
    pages = [_page(100, 1), _page(100, 2), _page(100, 3)]
    chunks = chunk_pages(pages, size_words=30, overlap_words=5)

    assert [chunk.ordinal for chunk in chunks] == list(range(len(chunks)))
    assert chunks[0].ordinal == 0
    # page numbers are non-decreasing across the global ordering
    assert [chunk.page for chunk in chunks] == sorted(chunk.page for chunk in chunks)


def test_page_and_heading_are_preserved() -> None:
    pages = [Page(text=" ".join(_words(60)), number=7, heading="Relativity")]
    chunks = chunk_pages(pages, size_words=20, overlap_words=4)

    assert len(chunks) > 1
    assert all(chunk.page == 7 for chunk in chunks)
    assert all(chunk.heading == "Relativity" for chunk in chunks)


def test_a_merged_tail_never_exceeds_the_window() -> None:
    """35 words with 20-word windows: the 15-word tail is merged, then re-windowed.

    The merge used to produce one 35-word chunk, breaking the size contract the
    rest of the pipeline relies on. Every word must still be present exactly
    once, and no chunk may exceed ``size_words``.
    """
    pages = [_page(35, 1)]
    chunks = chunk_pages(pages, size_words=20, overlap_words=0)

    assert all(len(chunk.text.split()) <= 20 for chunk in chunks)
    words = [word for chunk in chunks for word in chunk.text.split()]
    assert words == [f"w{index:03d}" for index in range(35)]


def _seam_duplicates(chunks) -> list[list[str]]:
    """Chunks that repeat a word they already contain (a doubled overlap)."""
    return [
        chunk.text.split()
        for chunk in chunks
        if len(chunk.text.split()) != len(set(chunk.text.split()))
    ]


def test_merged_windows_never_repeat_a_word_run_across_the_seam() -> None:
    """At ``overlap=30, size=40`` no chunk may repeat words at a seam.

    Consecutive windows overlap by 30 words, so a merged tail that is
    concatenated verbatim would print the same run twice in one chunk.
    """
    for total in (41, 45, 50, 61, 75, 90, 120):
        chunks = chunk_pages([_page(total, 1)], size_words=40, overlap_words=30)
        assert chunks
        assert not _seam_duplicates(chunks), f"repeated words at total={total}"
        # words stay in document order and the whole page is still covered
        for chunk in chunks:
            assert chunk.text.split() == sorted(chunk.text.split())
        assert chunks[-1].text.split()[-1] == f"w{total - 1:03d}"


@pytest.mark.parametrize(
    ("size", "overlap"),
    [(40, 8), (20, 0), (30, 10), (220, 40), (40, 30)],
)
def test_chunk_pages_never_produce_duplicated_words(size: int, overlap: int) -> None:
    """Whatever the window geometry, a chunk never repeats text."""
    for total in (17, 19, 20, 21, 35, 49, 100, 221):
        chunks = chunk_pages([_page(total, 1)], size_words=size, overlap_words=overlap)
        assert not _seam_duplicates(chunks), (
            f"duplicate words at size={size} overlap={overlap} total={total}: "
            f"{[chunk.text.split() for chunk in chunks]}"
        )


def test_short_tail_merges_only_the_words_it_adds() -> None:
    """A merged tail repeats ``overlap`` words: only its new suffix may be appended."""
    # 49 words, 40-word windows, overlap 8 -> step 32, so the tail is 17 words:
    # 8 already present in the previous chunk and 9 genuinely new ones.
    pages = [_page(49, 1)]
    chunks = chunk_pages(pages, size_words=40, overlap_words=8)

    # The merged text (40 + 9 new words) exceeds the window, so it is re-windowed
    # rather than kept as one oversized chunk; no word may be lost or repeated.
    assert all(len(chunk.text.split()) <= 40 for chunk in chunks)
    words = [word for chunk in chunks for word in chunk.text.split()]
    assert words == _words(49)


def test_a_genuine_repeat_at_the_seam_is_not_deleted() -> None:
    """Only the overlap may be dropped from a merged tail, never real text.

    A repetitive page (table rows, a chorus, log lines) repeats words across the
    seam. Stripping the longest common run instead of exactly ``overlap_words``
    deleted the tail entirely: 35 words became one 30-word chunk with five
    source words gone. Here the window is 30 and the overlap 10, so the 5-word
    tail is new text and must survive, in order, once.
    """
    words = [f"p{index % 5}" for index in range(35)]

    chunks = chunk_pages([Page(text=" ".join(words), number=1)], size_words=30, overlap_words=10)

    recovered = [word for chunk in chunks for word in chunk.text.split()]
    assert recovered == words, "a source word was lost or reordered"
    assert sum(len(chunk.text.split()) for chunk in chunks) == 35


def test_short_first_chunk_of_page_is_kept() -> None:
    """A short chunk with no previous chunk on its page cannot be merged."""
    pages = [_page(5, 1, "a_"), _page(60, 2, "b_")]
    chunks = chunk_pages(pages, size_words=20, overlap_words=0)

    first = chunks[0]
    assert first.page == 1
    assert len(first.text.split()) == 5
    # and it did not absorb page 2 content
    assert all(token.startswith("a_") for token in first.text.split())


def test_merge_never_crosses_a_page_boundary() -> None:
    """A short chunk at the end of page 1 must not merge into page 2."""
    pages = [_page(25, 1, "a_"), _page(25, 2, "b_")]
    chunks = chunk_pages(pages, size_words=20, overlap_words=0)

    for chunk in chunks:
        tokens = chunk.text.split()
        assert all(token.startswith("a_") for token in tokens) or all(
            token.startswith("b_") for token in tokens
        )


def test_empty_pages_are_skipped() -> None:
    pages = [
        Page(text="", number=1),
        Page(text="   ", number=2),
        _page(40, 3),
    ]
    chunks = chunk_pages(pages, size_words=20, overlap_words=5)

    assert chunks
    assert all(chunk.page == 3 for chunk in chunks)


def test_no_pages_yields_no_chunks() -> None:
    assert chunk_pages([]) == []


def test_min_chunk_words_constant_is_sane() -> None:
    assert MIN_CHUNK_WORDS == 20


# --------------------------------------------------------------------------- #
# estimate_tokens
# --------------------------------------------------------------------------- #
def test_estimate_tokens_heuristic() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("a" * 40) == 10
    assert estimate_tokens("a" * 41) == 11
