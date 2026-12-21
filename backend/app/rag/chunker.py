"""Word-window chunking with overlap.

Design constraints (frozen in ``docs/CONTRACTS.md``):

* a chunk never spans two pages - page numbers are a retrieval signal and a
  citation anchor, so crossing a page boundary would make ``p. 12`` a lie;
* ``ordinal`` is global and 0-based, so the store can order chunks cheaply;
* windows overlap so a sentence cut in half is still retrievable from the
  neighbouring chunk, and the overlap must be strictly smaller than the window
  (see :func:`_window` -- a degenerate geometry is rejected, not clamped);
* a chunk with fewer than :data:`MIN_CHUNK_WORDS` words is merged into the
  previous chunk *of the same page* (or kept, if it is the first of its page),
  because a 4-word tail retrieves badly and wastes a vector slot. Merging adds
  only the words the previous chunk does not already contain: the tail starts
  with the ``overlap_words`` it shares with its predecessor, and repeating them
  would inflate the token count, double the lexical weight of that region and
  print the same prose twice in a snippet.
"""

from __future__ import annotations

import logging
import math

from .types import Chunk, Page

logger = logging.getLogger(__name__)

__all__ = ["MIN_CHUNK_WORDS", "chunk_pages", "chunk_text", "estimate_tokens"]

#: Chunks shorter than this (in words) are merged into the previous chunk.
MIN_CHUNK_WORDS = 20

#: Characters per token heuristic used for usage estimation.
CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """Estimate the token count of ``text`` (~4 characters per token)."""
    if not text:
        return 0
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))


#: Hard ceiling on one chunk's characters. A word-window chunker cannot bound
#: size for scripts without spaces: 600k characters of Japanese was one chunk
#: of ~150k tokens. Such a "word" is split on character boundaries instead.
MAX_CHUNK_CHARS = 6000


def _bound_length(text: str, limit: int = MAX_CHUNK_CHARS) -> list[str]:
    """Split ``text`` so no piece exceeds ``limit`` characters."""
    if len(text) <= limit:
        return [text]
    return [text[i : i + limit] for i in range(0, len(text), limit)]


def _window(size_words: int, overlap_words: int) -> tuple[int, int]:
    """Validate one window geometry, returning ``(size, overlap)``.

    ``overlap_words >= size_words`` used to be clamped to ``size - 1`` so the
    loop still made progress. That clamp is a silent 200x blow-up: a 10,000
    word page at 220/220 became 9,781 chunks (215x the text) and only the
    ingest chunk cap stopped it. The geometry is configuration, not input, so a
    nonsense value is rejected here instead of being degraded into something
    that looks like it worked.

    A negative overlap is clamped to 0 (a zero-overlap window is well defined
    and harmless); a window smaller than one word is rejected too.
    """
    size = int(size_words)
    overlap = int(overlap_words)
    if size < 1:
        raise ValueError(f"size_words must be at least 1, got {size_words!r}")
    overlap = max(0, overlap)
    if overlap >= size:
        raise ValueError(
            f"overlap_words ({overlap}) must be smaller than size_words ({size}): "
            "an overlap as large as the window re-emits almost the whole window "
            "on every step, multiplying the stored text by about size_words"
        )
    return size, overlap


def _split_keeping_breaks(text: str) -> list[tuple[str, str]]:
    """Every word with the whitespace before it: a space, or the line breaks.

    A line break is meaning in a menu, a price table or a CV. Collapsing all
    whitespace turned a twelve-line menu into one 61-word run that
    :func:`app.rag.sentences.split_units` could not break up, so no question
    matched a line and the answer was a refusal.
    """
    pairs: list[tuple[str, str]] = []
    breaks = 0
    previous = ""
    for index, line in enumerate((text or "").split("\n")):
        words = line.split()
        if not words:
            breaks = 2  # a blank line is a paragraph break
            continue
        if index and pairs and not _is_wrapped(previous, line):
            breaks = max(breaks, 1)
        for position, word in enumerate(words):
            # No break to keep means a wrapped line, which continues the sentence.
            joined = position or (not breaks and pairs)
            pairs.append((" " if joined else "\n" * breaks, word))
            breaks = 0
        previous = line
    return pairs


#: Below this, a line that runs on is a short entry rather than a wrapped one.
WRAP_WIDTH = 55


def _is_wrapped(line: str, following: str) -> bool:
    """True when the break between the two lines only exists because of the margin.

    A plain-text book is hard-wrapped at some width, and those breaks fall in
    the middle of sentences: keeping them would cut every sentence into pieces.
    A menu line or a table row is short and starts something new, so its break
    is real. A long line that neither finishes a sentence nor is followed by a
    new one is a wrap.
    """
    line = line.rstrip()
    return (
        len(line) >= WRAP_WIDTH
        and not line.endswith((".", "!", "?", ":", ";", '"', "\u201d", "-", "|"))
        and following[:1].islower()
    )


def _join(pairs: list[tuple[str, str]]) -> str:
    """The words back into text; the first one never carries a separator."""
    return "".join(
        (separator if index else "") + word for index, (separator, word) in enumerate(pairs)
    )


def chunk_text(text: str, size_words: int = 220, overlap_words: int = 40) -> list[str]:
    """Split ``text`` into overlapping word windows.

    Returns ``[]`` for blank input. Raises :class:`ValueError` when the window
    geometry is nonsense (``overlap_words >= size_words``, ``size_words < 1``).
    """
    size, overlap = _window(size_words, overlap_words)
    words = _split_keeping_breaks(text)
    if not words:
        return []

    step = size - overlap

    if len(words) <= size:
        return _bound_length(_join(words))

    chunks: list[str] = []
    start = 0
    total = len(words)
    while start < total:
        end = min(start + size, total)
        chunks.extend(_bound_length(_join(words[start:end])))
        if end >= total:
            break
        start += step
    return chunks


def chunk_pages(
    pages: list[Page],
    size_words: int = 220,
    overlap_words: int = 40,
) -> list[Chunk]:
    """Chunk every page of a document, preserving page provenance."""
    size, overlap = _window(size_words, overlap_words)
    chunks: list[Chunk] = []
    ordinal = 0

    for page in pages:
        if not page.text or not page.text.strip():
            continue
        windows = chunk_text(page.text, size_words=size, overlap_words=overlap)
        page_chunks = [
            Chunk(text=window, ordinal=0, page=page.number, heading=page.heading)
            for window in windows
        ]
        for chunk in _merge_short_chunks(
            page_chunks, size_words=size, overlap_words=overlap
        ):
            chunk.ordinal = ordinal
            ordinal += 1
            chunks.append(chunk)

    if not chunks:
        logger.debug("no chunks produced from %d page(s)", len(pages))
    return chunks


def _merge_short_chunks(
    chunks: list[Chunk],
    size_words: int = 220,
    overlap_words: int = 40,
) -> list[Chunk]:
    """Fold sub-:data:`MIN_CHUNK_WORDS` chunks into the previous chunk.

    Only ever merges within the list it is given, which is one page's worth of
    chunks - so a page boundary is never crossed.

    Consecutive windows overlap, so a short tail repeats the words the previous
    chunk already ends with. Only the part of the tail that is *new* is
    appended; a tail that adds nothing is dropped instead of duplicating text.
    """
    merged: list[Chunk] = []
    for chunk in chunks:
        if merged and len(chunk.text.split()) < MIN_CHUNK_WORDS:
            previous = merged[-1]
            before = _split_keeping_breaks(previous.text)
            tail = _split_keeping_breaks(chunk.text)
            new_words = _new_words(
                [word for _, word in before], [word for _, word in tail], overlap_words
            )
            if not new_words:
                continue
            kept = tail[len(tail) - len(new_words) :]
            # The tail's first word carried no separator when it opened its own
            # chunk; joined straight on it would read "w019w020".
            combined = [*before, (kept[0][0] or " ", kept[0][1]), *kept[1:]]
            if len(combined) <= size_words:
                previous.text = _join(combined)
                continue
            # Merging would exceed the window: keep the merged text as extra
            # windows of the same size rather than one oversized chunk.
            pieces = chunk_text(_join(combined), size_words=size_words, overlap_words=0)
            previous.text = pieces[0]
            for piece in pieces[1:]:
                merged.append(
                    Chunk(
                        text=piece,
                        ordinal=previous.ordinal,
                        page=previous.page,
                        heading=previous.heading,
                    )
                )
            continue
        merged.append(
            Chunk(
                text=chunk.text,
                ordinal=chunk.ordinal,
                page=chunk.page,
                heading=chunk.heading,
            )
        )
    return merged


def _new_words(
    previous: list[str], following: list[str], overlap_words: int | None = None
) -> list[str]:
    """``following`` minus the prefix it repeats from the end of ``previous``.

    ``overlap_words`` caps how much may be treated as overlap. Without the cap
    a genuine repeat at the seam (a document that really does repeat five words)
    was deleted from the text.
    """
    longest = min(len(previous), len(following))
    if overlap_words is not None:
        longest = min(longest, max(0, int(overlap_words)))
    for shared in range(longest, 0, -1):
        if previous[-shared:] == following[:shared]:
            return following[shared:]
    return list(following)
