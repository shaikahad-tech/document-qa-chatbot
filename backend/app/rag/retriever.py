"""Hybrid retriever: dense cosine recall plus lexical recall, one score.

Scoring contract
----------------
``settings.min_score`` is a floor on the **dense (cosine) similarity** between
the query embedding and a chunk embedding, and :attr:`RetrievedChunk.score` is
exactly that cosine similarity. The two are therefore always the same quantity:
every consumer (``guardrails.enforce``, ``RAGPipeline._below_floor``) compares
``score`` against ``min_score`` and gets the answer the docs promise.

A chunk is returned only when its embedding similarity reaches the floor.

**Ranking and the floor are two different questions**, and conflating them was a
real regression (measured: hit-rate@5 fell from 1.000 to 0.692 when the lexical
signal was dropped from the ordering):

* the *floor* asks "is this passage about the question at all?" — that is the
  cosine, and only the cosine, because a lexical score has no absolute scale;
* the *order* asks "which of these passages is most useful?" — that is a blend
  of cosine and IDF term overlap, because embeddings lose exact tokens (policy
  numbers, error codes, table figures) and term overlap recovers them.

So ``score`` is the cosine and ``min_score`` filters on it, while ordering uses
``RANK_DENSE_WEIGHT * cosine + RANK_LEXICAL_WEIGHT * normalised lexical``.
``dense_score`` and ``lexical_score`` are both kept on :class:`RetrievedChunk`
for the debug payload.

This matters because a lexical score is *relative*: any normalisation that
scales the best term match to 1.0 makes "shares one query token, unrelated
otherwise" look like a strong hit, and a chunk with zero embedding similarity
would then clear a 0.15 floor it should never have cleared.

``retrieve`` never raises: an empty index, a blank question or a failing
embedder all yield ``[]`` with a note in :meth:`Retriever.last_debug`, because
retrieval runs inside a user-facing request.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from ..config import Settings
from .embeddings import Embedder
from .sentences import search_text
from .store import VectorStore
from .types import RetrievedChunk

logger = logging.getLogger(__name__)

__all__ = ["Retriever", "clamp_top_k"]

#: Candidate pool multiplier: fetch this many times ``top_k`` from each side
#: before ranking, so a chunk that is strong on only one signal still surfaces.
CANDIDATE_MULTIPLIER = 4
MIN_CANDIDATES = 10
MAX_TOP_K = 50

#: Ordering weights. The floor is *not* applied to this blend: see the module
#: docstring. Tuned against eval/golden_qa.json (see eval/README.md).
RANK_DENSE_WEIGHT = 0.75
RANK_LEXICAL_WEIGHT = 0.25


def clamp_top_k(top_k: int | None, default: int = 1) -> int:
    """The ``top_k`` the retriever will actually use.

    ``top_k`` is clamped to ``[1, MAX_TOP_K]`` before it is used *and* before it
    reaches the answer-cache key (:func:`app.rag.budget.budget_key`), so ``0``
    and ``1`` -- which retrieve identically -- share one cache entry. Never
    raises: an unusable value falls back to ``default``.
    """
    try:
        value = int(top_k if top_k is not None else default)
    except (TypeError, ValueError):
        value = int(default)
    return max(1, min(MAX_TOP_K, value))


class Retriever:
    """Turns a question into ranked :class:`RetrievedChunk` objects."""

    def __init__(self, embedder: Embedder, store: VectorStore, settings: Settings) -> None:
        self.embedder = embedder
        self.store = store
        self.settings = settings
        self._last_debug: dict[str, Any] = self._empty_debug(
            0,
            settings.min_score,
            strategy="hybrid" if settings.hybrid_search else "dense",
        )
        self._last_debug["embedder"] = str(getattr(embedder, "name", "") or "")

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #
    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        document_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve the best chunks for ``question``.

        Returns only chunks whose dense cosine similarity to the question is at
        least ``settings.min_score``, best first.
        """
        started = time.perf_counter()
        k = self._clamp_top_k(top_k)
        min_score = float(self.settings.min_score)
        strategy = "hybrid" if self.settings.hybrid_search else "dense"
        debug = self._empty_debug(k, min_score, strategy=strategy)
        debug["embedder"] = str(getattr(self.embedder, "name", "") or "")
        debug["model"] = str(getattr(self.embedder, "model", "") or "")

        text = (question or "").strip()
        if not text:
            debug["notes"] = ["blank question"]
            return self._finish(debug, [], started)

        try:
            candidates = max(k * CANDIDATE_MULTIPLIER, MIN_CANDIDATES)
            pool = self._candidate_pool(search_text(text), candidates, document_ids)
        except Exception as exc:
            logger.warning("retrieval failed: %s: %s", type(exc).__name__, exc)
            debug["notes"] = [f"retrieval error: {type(exc).__name__}"]
            return self._finish(debug, [], started)

        debug["candidates"] = pool["candidate_count"]
        # The floor is the dense cosine floor; ``score`` is that same cosine.
        results = [chunk for chunk in pool["chunks"] if chunk.score >= min_score][:k]
        return self._finish(debug, results, started)

    def last_debug(self) -> dict:
        """Diagnostics for the most recent :meth:`retrieve` call."""
        return dict(self._last_debug)

    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    def _candidate_pool(
        self,
        question: str,
        candidates: int,
        document_ids: list[str] | None,
    ) -> dict[str, Any]:
        """Dense hits, plus lexical hits in hybrid mode, deduplicated by chunk id.

        Every returned chunk carries its dense cosine in ``score`` (and in
        ``dense_score``) and its lexical score in ``lexical_score``; the list is
        ordered by dense score, with the lexical score breaking ties.
        """
        query_vector = self.embedder.embed_query(question)
        dense_results: list[RetrievedChunk] = self.store.search(
            query_vector,
            top_k=candidates,
            document_ids=document_ids,
            min_score=0.0,
        )

        merged: dict[str, RetrievedChunk] = {}
        for chunk in dense_results:
            # A store may report the cosine only in ``score``; keep both in sync.
            dense = chunk.dense_score or chunk.score
            merged[chunk.chunk_id] = RetrievedChunk(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                document_title=chunk.document_title,
                text=chunk.text,
                ordinal=chunk.ordinal,
                page=chunk.page,
                heading=chunk.heading,
                score=dense,
                dense_score=dense,
                lexical_score=0.0,
            )

        if self.settings.hybrid_search:
            lexical_results = self.store.keyword_search(
                question,
                top_k=candidates,
                document_ids=document_ids,
            )
            for chunk in lexical_results:
                existing = merged.get(chunk.chunk_id)
                if existing is None:
                    # No vector match, so no cosine: score 0, below any floor > 0.
                    merged[chunk.chunk_id] = RetrievedChunk(
                        chunk_id=chunk.chunk_id,
                        document_id=chunk.document_id,
                        document_title=chunk.document_title,
                        text=chunk.text,
                        ordinal=chunk.ordinal,
                        page=chunk.page,
                        heading=chunk.heading,
                        score=0.0,
                        dense_score=0.0,
                        lexical_score=chunk.lexical_score,
                    )
                else:
                    existing.lexical_score = chunk.lexical_score

        chunks = self._rank(list(merged.values()))
        return {"chunks": chunks, "candidate_count": len(merged)}

    @staticmethod
    def _rank(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """Order by the dense/lexical blend, leaving ``score`` as the cosine.

        The lexical term is normalised against the best lexical hit in this
        candidate set, which is why it may only ever influence ordering: a
        relative score cannot be compared against an absolute floor.
        """
        best_lexical = max((chunk.lexical_score for chunk in chunks), default=0.0)
        for chunk in chunks:
            lexical = chunk.lexical_score / best_lexical if best_lexical > 0 else 0.0
            chunk.rank_score = (
                RANK_DENSE_WEIGHT * chunk.dense_score + RANK_LEXICAL_WEIGHT * lexical
            )
        return sorted(
            chunks,
            key=lambda item: (-item.rank_score, -item.score, item.ordinal),
        )

    def _clamp_top_k(self, top_k: int | None) -> int:
        return clamp_top_k(top_k, self.settings.top_k)

    def _finish(
        self,
        debug: dict[str, Any],
        results: list[RetrievedChunk],
        started: float,
    ) -> list[RetrievedChunk]:
        debug["latency_ms"] = round((time.perf_counter() - started) * 1000)
        debug["scores"] = [round(chunk.score, 4) for chunk in results]
        self._last_debug = debug
        logger.debug(
            "retrieved %d chunk(s) in %d ms (strategy=%s candidates=%d)",
            len(results),
            debug["latency_ms"],
            debug["strategy"],
            debug["candidates"],
        )
        return results

    @staticmethod
    def _empty_debug(
        top_k: int,
        min_score: float,
        strategy: str = "hybrid",
    ) -> dict[str, Any]:
        return {
            "strategy": strategy,
            "embedder": "",
            "model": "",
            "candidates": 0,
            "top_k": top_k,
            "min_score": min_score,
            "scores": [],
            "latency_ms": 0,
        }
