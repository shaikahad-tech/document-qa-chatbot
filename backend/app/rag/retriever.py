"""Hybrid retriever: dense cosine + lexical overlap, fused and deduplicated.

Score fusion is a fixed linear blend (``0.75 * dense + 0.25 * lexical``) where
the lexical side is min-max style normalised by the best lexical score in the
candidate set, so the two scales are comparable without a learned weight.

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
from .store import VectorStore
from .types import RetrievedChunk

logger = logging.getLogger(__name__)

__all__ = ["DENSE_WEIGHT", "LEXICAL_WEIGHT", "Retriever"]

DENSE_WEIGHT = 0.75
LEXICAL_WEIGHT = 0.25

#: Candidate pool multiplier: fetch this many times ``top_k`` from each side
#: before fusing, so a chunk that is strong on only one signal still surfaces.
CANDIDATE_MULTIPLIER = 4
MIN_CANDIDATES = 10
MAX_TOP_K = 50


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
        """Retrieve the best chunks for ``question``."""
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
            fused = self._fuse(text, candidates, document_ids)
        except Exception as exc:
            logger.warning("retrieval failed: %s: %s", type(exc).__name__, exc)
            debug["notes"] = [f"retrieval error: {type(exc).__name__}"]
            return self._finish(debug, [], started)

        debug["candidates"] = fused["candidate_count"]
        results = [
            chunk
            for chunk in fused["chunks"]
            if chunk.score >= min_score
        ]
        results.sort(key=lambda chunk: (-chunk.score, chunk.ordinal))
        results = results[:k]
        debug["scores"] = [round(chunk.score, 4) for chunk in results]
        return self._finish(debug, results, started)

    def last_debug(self) -> dict:
        """Diagnostics for the most recent :meth:`retrieve` call."""
        return dict(self._last_debug)

    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    def _fuse(
        self,
        question: str,
        candidates: int,
        document_ids: list[str] | None,
    ) -> dict[str, Any]:
        """Run both signals, merge by chunk id, and blend the scores."""
        query_vector = self.embedder.embed_query(question)
        dense_results: list[RetrievedChunk] = self.store.search(
            query_vector,
            top_k=candidates,
            document_ids=document_ids,
            min_score=0.0,
        )

        lexical_results: list[RetrievedChunk] = []
        if self.settings.hybrid_search:
            lexical_results = self.store.keyword_search(
                question,
                top_k=candidates,
                document_ids=document_ids,
            )

        merged: dict[str, RetrievedChunk] = {}
        for chunk in dense_results:
            # copy so a store-side object is never mutated by fusion
            merged[chunk.chunk_id] = RetrievedChunk(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                document_title=chunk.document_title,
                text=chunk.text,
                ordinal=chunk.ordinal,
                page=chunk.page,
                heading=chunk.heading,
                score=chunk.dense_score or chunk.score,
                dense_score=chunk.dense_score or chunk.score,
                lexical_score=0.0,
            )

        for chunk in lexical_results:
            existing = merged.get(chunk.chunk_id)
            if existing is None:
                merged[chunk.chunk_id] = RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    document_title=chunk.document_title,
                    text=chunk.text,
                    ordinal=chunk.ordinal,
                    page=chunk.page,
                    heading=chunk.heading,
                    score=chunk.lexical_score,
                    dense_score=0.0,
                    lexical_score=chunk.lexical_score,
                )
            else:
                existing.lexical_score = chunk.lexical_score

        best_lexical = max((chunk.lexical_score for chunk in merged.values()), default=0.0)
        for chunk in merged.values():
            if self.settings.hybrid_search:
                lexical_norm = chunk.lexical_score / best_lexical if best_lexical > 0 else 0.0
                chunk.score = DENSE_WEIGHT * chunk.dense_score + LEXICAL_WEIGHT * lexical_norm
            else:
                chunk.score = chunk.dense_score

        chunks = sorted(merged.values(), key=lambda item: (-item.score, item.ordinal))
        return {"chunks": chunks, "candidate_count": len(merged)}

    def _clamp_top_k(self, top_k: int | None) -> int:
        raw = top_k if top_k is not None else self.settings.top_k
        try:
            value = int(raw)
        except (TypeError, ValueError):
            value = self.settings.top_k
        return max(1, min(MAX_TOP_K, value))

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
