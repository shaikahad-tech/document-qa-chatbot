"""Word-window chunking with overlap.

Design constraints (frozen in ``docs/CONTRACTS.md``):

* a chunk never spans two pages - page numbers are a retrieval signal and a
  citation anchor, so crossing a page boundary would make ``p. 12`` a lie;
* ``ordinal`` is global and 0-based, so the store can order chunks cheaply;
* windows overlap so a sentence cut in half is still retrievable from the
  neighbouring chunk;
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


def chunk_text(text: str, size_words: int = 220, overlap_words: int = 40) -> list[str]:
    """Split ``text`` into overlapping word windows.

    Returns ``[]`` for blank input. The windows always make forward progress,
    even for nonsense arguments such as ``overlap_words >= size_words``.
    """
    words = (text or "").split()
    if not words:
        return []

    size = max(1, int(size_words))
    overlap = max(0, int(overlap_words))
    if overlap >= size:
        # Guarantee progress: never step by zero or backwards.
        overlap = max(0, size - 1)
    step = max(1, size - overlap)

    if len(words) <= size:
        return [" ".join(words)]

    chunks: list[str] = []
    start = 0
    total = len(words)
    while start < total:
        end = min(start + size, total)
        chunks.append(" ".join(words[start:end]))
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
    chunks: list[Chunk] = []
    ordinal = 0

    for page in pages:
        if not page.text or not page.text.strip():
            continue
        windows = chunk_text(page.text, size_words=size_words, overlap_words=overlap_words)
        page_chunks = [
            Chunk(text=window, ordinal=0, page=page.number, heading=page.heading)
            for window in windows
        ]
        for chunk in _merge_short_chunks(page_chunks):
            chunk.ordinal = ordinal
            ordinal += 1
            chunks.append(chunk)

    if not chunks:
        logger.debug("no chunks produced from %d page(s)", len(pages))
    return chunks


def _merge_short_chunks(chunks: list[Chunk]) -> list[Chunk]:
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
            new_words = _new_words(previous.text.split(), chunk.text.split())
            if new_words:
                previous.text = " ".join([*previous.text.split(), *new_words])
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


def _new_words(previous: list[str], following: list[str]) -> list[str]:
    """``following`` minus the prefix it repeats from the end of ``previous``."""
    for shared in range(min(len(previous), len(following)), 0, -1):
        if previous[-shared:] == following[:shared]:
            return following[shared:]
    return list(following)
