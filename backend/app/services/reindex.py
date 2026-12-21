"""Keep the stored vectors in the space the configured embedder searches in.

Vectors from two embedders cannot be compared: after a switch every question
silently finds nothing. The text of every chunk is stored, so the vectors can be
rebuilt. Runs once at startup, before the ingest worker exists.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from ..rag.embeddings import HashingEmbedder

logger = logging.getLogger(__name__)

__all__ = ["align_vector_space"]

BATCH = 32


def align_vector_space(store: Any, embedder: Any) -> None:
    """Re-embed the library if it was embedded in another space than ``embedder``'s.

    Raises when the vectors cannot be rebuilt; the old ones are then untouched.
    """
    # Never through the fallback wrapper: an outage must not turn a library of
    # provider vectors into hashing ones.
    embedder = getattr(embedder, "primary", embedder)
    if not store.count_chunks():
        return  # the first document records the space
    held = store.vector_space()
    current = held == embedder.space
    if held is None:
        held = _detect(store, embedder)
        # Older versions skipped accented and non-Latin words when hashing.
        local = isinstance(embedder, HashingEmbedder)
        current = held == embedder.space and not (local and store.has_non_ascii_text())
        if held is not None and (current or held != embedder.space):
            store.set_vector_space(held)
    if current:
        return

    version, rows = store.chunk_texts()
    logger.warning(
        "re-embedding %d chunk(s): the library is in vector space %s, the embedder uses %s",
        len(rows), held or "unknown", embedder.space,
    )
    vectors: list[list[float]] = []
    for start in range(0, len(rows), BATCH):
        vectors.extend(embedder.embed_documents([text for _, text in rows[start : start + BATCH]]))
    ids = [chunk_id for chunk_id, _ in rows]
    store.replace_vectors(dict(zip(ids, vectors, strict=True)), embedder.space, version)
    logger.warning("re-embedded %d chunk(s) into %s", len(rows), embedder.space)


def _detect(store: Any, embedder: Any) -> str | None:
    """The space of an unlabelled library: embed one stored chunk again and compare."""
    text, vector = store.sample_chunk()
    for candidate in (HashingEmbedder(dim=vector.size or 1), embedder):
        again = np.asarray(candidate.embed_documents([text])[0], dtype=np.float32)
        # Both are unit vectors, so the dot product is the cosine.
        if again.size == vector.size and float(again @ vector) > 0.99:
            return candidate.space
    return None
