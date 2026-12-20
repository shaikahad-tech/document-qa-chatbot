"""The RAG pipeline: retrieve -> prompt -> generate -> guardrails -> persist.

Both entry points are latency-instrumented: the result carries the **total**
``latency_ms`` and a ``retrieval_ms=...`` note (plus ``generation_ms``), so the
API layer can show where the time went without a second round trip.

Side effects are explicit. ``answer(persist=True)`` (and every
``stream_answer`` call) writes the user message and the assistant message to
the store, creating a conversation when ``conversation_id`` is absent or
unknown. Everything request-scoped -- the message id, the conversation id, the
retrieval debug dict, the guardrail/timing notes and the token usage -- is
returned by the call itself (:class:`AnswerResult` for ``answer``, the ``done``
event for ``stream_answer``). The pipeline is shared by every threadpool thread,
so it holds no per-request state.

``stream_answer`` yields, in this exact order: one ``citations`` event, then
``token`` events, then a single ``done`` event. The tokens are provisional --
they are emitted before the guardrail verdict exists -- so the ``done`` event
carries the final, authoritative ``answer`` and the client replaces the
streamed body with it.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterator
from typing import Any

from ..config import Settings
from .budget import AnswerCache, budget_key, fit_contexts
from .chunker import estimate_tokens
from .generator import ExtractiveGenerator, Generator
from .guardrails import CITATION_RE, REFUSAL, enforce
from .prompt import build_prompt
from .rerank import rerank
from .retriever import Retriever
from .safety import detect_injection
from .store import VectorStore
from .types import AnswerResult, GeneratedAnswer, RetrievedChunk, Usage

logger = logging.getLogger(__name__)

__all__ = ["SNIPPET_CHARS", "RAGPipeline", "citation_payloads", "conversation_title"]

SNIPPET_CHARS = 240
DEFAULT_CONVERSATION_TITLE = "New conversation"

#: Every index inside a citation group, e.g. ``[1]``, ``[1, 2]``, ``[1,2,3]``.
_INDEX_IN_GROUP_RE = re.compile(r"-?\d{1,3}")


def citation_payloads(
    contexts: list[RetrievedChunk],
    answer: str | None = None,
) -> list[dict]:
    """Wire-format citations for ``contexts``, in ``[n]`` order.

    ``answer=None`` keeps every retrieved context: that is the ``citations``
    event of a stream, which is emitted before the answer exists. When an
    answer is supplied only the contexts it actually cited are kept (all of
    them when it cited none). One builder, one snippet length, one rule, so the
    HTTP response, the stored message and the SSE frame cannot disagree.
    """
    payloads: list[dict] = [
        {
            "index": index,
            "chunk_id": context.chunk_id,
            "document_id": context.document_id,
            "document_title": context.document_title,
            "page": context.page,
            "heading": context.heading,
            "snippet": _snippet(context.text),
            "score": round(float(context.score), 4),
        }
        for index, context in enumerate(contexts, start=1)
    ]
    if answer is None:
        return payloads
    cited_indexes = {
        int(index)
        for group in CITATION_RE.findall(answer or "")
        for index in _INDEX_IN_GROUP_RE.findall(group)
    }
    used = [payload for payload in payloads if payload["index"] in cited_indexes]
    return used or payloads


def conversation_title(question: str, limit: int = 60) -> str:
    """A readable conversation title derived from the first question."""
    collapsed = " ".join((question or "").split())
    if not collapsed:
        return DEFAULT_CONVERSATION_TITLE
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[:limit].rstrip() + "..."


class RAGPipeline:
    """Orchestrates one question end to end."""

    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        store: VectorStore,
        settings: Settings,
        fallback: Generator | None = None,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.store = store
        self.settings = settings
        #: Used when the configured generator raises; injected so it obeys the
        #: composition root instead of being constructed ad hoc per failure.
        self.fallback: Generator = fallback if fallback is not None else ExtractiveGenerator()
        self.cache = AnswerCache(getattr(settings, "answer_cache_size", 0))

    # ------------------------------------------------------------------ #
    # non-streaming
    # ------------------------------------------------------------------ #
    def answer(
        self,
        question: str,
        document_ids: list[str] | None = None,
        top_k: int | None = None,
        conversation_id: str | None = None,
        persist: bool = True,
    ) -> AnswerResult:
        """Answer ``question`` from the indexed documents."""
        started = time.perf_counter()

        clean_question = self._clean_question(question)
        if not clean_question:
            return self._finish(
                AnswerResult(
                    answer=REFUSAL,
                    grounded=False,
                    refused=True,
                    conversation_id=conversation_id or "",
                    notes=["blank question; refused"],
                ),
                started,
                retrieval_ms=0,
                generation_ms=0,
            )

        injection_flags = detect_injection(clean_question)
        if injection_flags:
            logger.warning("possible prompt injection in question: %s", ", ".join(injection_flags))

        cache_key = budget_key(
            clean_question,
            document_ids,
            self.store.corpus_version(),
            self.settings.top_k if top_k is None else top_k,
            float(self.settings.min_score),
            settings=self.settings,
        )
        cached = self.cache.get(cache_key)
        if cached is not None:
            hit = self._persist_and_build(
                clean_question,
                cached.answer,
                cached.contexts,
                conversation_id,
                persist=persist,
                usage=cached.usage,
                grounded=cached.grounded,
                refused=cached.refused,
                degraded=cached.degraded,
                notes=cached.notes,
                debug={},
            )
            return self._finish(hit, started, retrieval_ms=0, generation_ms=0)

        retrieval_started = time.perf_counter()
        contexts, debug = self._retrieve(
            clean_question, top_k=top_k, document_ids=document_ids
        )
        retrieval_ms = _elapsed_ms(retrieval_started)

        if not contexts or self._below_floor(contexts):
            notes = ["no supporting context above min_score; refused"]
            if not contexts:
                notes = ["no context retrieved; refused"]
            answer = self._persist_and_build(
                clean_question,
                REFUSAL,
                contexts,
                conversation_id,
                persist=persist,
                usage=Usage(model=self._generator_model()),
                grounded=False,
                refused=True,
                degraded=bool(getattr(self.generator, "degraded", False)),
                notes=notes,
                debug=debug,
            )
            answer.notes.extend(_injection_notes(injection_flags))
            return self._finish(answer, started, retrieval_ms=retrieval_ms, generation_ms=0)

        generation_started = time.perf_counter()
        generated = self._generate(clean_question, contexts)
        generation_ms = _elapsed_ms(generation_started)

        cleaned, grounded, notes = enforce(
            generated.text, contexts, min_score=self.settings.min_score
        )
        refused = cleaned == REFUSAL
        usage = self._resolve_usage(generated, clean_question, contexts, cleaned)

        result = self._persist_and_build(
            clean_question,
            cleaned,
            contexts,
            conversation_id,
            persist=persist,
            usage=usage,
            grounded=grounded,
            refused=refused,
            degraded=bool(generated.degraded or getattr(generated, "truncated", False)),
            notes=notes,
            debug=debug,
        )
        result.notes.extend(_injection_notes(injection_flags))
        self.cache.put(cache_key, result)
        logger.info(
            "answered in %d ms (retrieval %d ms, generation %d ms, contexts=%d, grounded=%s, "
            "degraded=%s)",
            _elapsed_ms(started),
            retrieval_ms,
            generation_ms,
            len(contexts),
            grounded,
            generated.degraded,
        )
        return self._finish(result, started, retrieval_ms=retrieval_ms, generation_ms=generation_ms)

    # ------------------------------------------------------------------ #
    # streaming
    # ------------------------------------------------------------------ #
    def stream_answer(
        self,
        question: str,
        document_ids: list[str] | None = None,
        top_k: int | None = None,
        conversation_id: str | None = None,
    ) -> Iterator[dict]:
        """Yield ``citations`` -> ``token``* -> ``done``, always ending with ``done``.

        The frame order is part of the contract: a client closes its spinner on
        the ``done`` frame, so a stream that produced no events at all -- a stub
        or injected generator, or a future early return -- still has to be
        terminated with one rather than left hanging.
        """
        started = time.perf_counter()
        completed = False
        for event in self._stream_events(
            question,
            document_ids=document_ids,
            top_k=top_k,
            conversation_id=conversation_id,
        ):
            if event.get("type") == "done":
                completed = True
            yield event
        if not completed:
            logger.warning("the answer stream produced no done frame; emitting an empty one")
            yield {
                "type": "done",
                "answer": "",
                "grounded": False,
                "refused": True,
                "degraded": False,
                "usage": Usage(model=self._generator_model()).to_dict(),
                "message_id": "",
                "conversation_id": conversation_id or "",
                "latency_ms": _elapsed_ms(started),
            }

    def _stream_events(
        self,
        question: str,
        document_ids: list[str] | None = None,
        top_k: int | None = None,
        conversation_id: str | None = None,
    ) -> Iterator[dict]:
        """The events of one streamed turn, before the ``done`` guarantee."""
        started = time.perf_counter()
        clean_question = self._clean_question(question)

        retrieval_started = time.perf_counter()
        contexts: list[RetrievedChunk] = []
        if clean_question:
            contexts, _debug = self._retrieve(
                clean_question, top_k=top_k, document_ids=document_ids
            )
        retrieval_ms = _elapsed_ms(retrieval_started)

        yield {"type": "citations", "citations": citation_payloads(contexts)}

        answer_text = ""
        notes: list[str] = []
        generation_started = time.perf_counter()

        if not clean_question or not contexts or self._below_floor(contexts):
            answer_text = REFUSAL
            notes.append(
                "no context retrieved; refused"
                if not contexts
                else "no supporting context above min_score; refused"
            )
            yield {"type": "token", "text": REFUSAL}
        else:
            try:
                for piece in self.generator.stream(clean_question, contexts):
                    if not piece:
                        continue
                    answer_text += piece
                    yield {"type": "token", "text": piece}
            except Exception as exc:
                logger.warning(
                    "generator stream failed (%s: %s); finishing extractively",
                    type(exc).__name__,
                    exc,
                )

            if not answer_text.strip():
                answer_text = self.fallback.generate(clean_question, contexts).text
                if answer_text:
                    yield {"type": "token", "text": answer_text}

        generation_ms = _elapsed_ms(generation_started)

        # The guardrail verdict is authoritative; the streamed tokens were only
        # provisional. Never append the refusal to text that is already on the
        # wire -- ``done.answer`` replaces it wholesale.
        answer_text, grounded, guardrail_notes = enforce(
            answer_text, contexts, min_score=self.settings.min_score
        )
        notes.extend(guardrail_notes)
        refused = answer_text == REFUSAL
        degraded = bool(getattr(self.generator, "degraded", False))
        usage = self._estimate_usage(clean_question, contexts, answer_text)

        resolved_conversation, message_id = self._persist(
            clean_question,
            answer_text,
            contexts,
            conversation_id,
            persist=True,
        )

        total_ms = _elapsed_ms(started)
        if notes:
            logger.debug("stream notes: %s", "; ".join(notes))
        logger.info(
            "streamed answer in %d ms (retrieval %d ms, generation %d ms, grounded=%s)",
            total_ms,
            retrieval_ms,
            generation_ms,
            grounded,
        )
        yield {
            "type": "done",
            "answer": answer_text,
            "grounded": grounded,
            "refused": refused,
            "degraded": degraded,
            "usage": usage.to_dict(),
            "message_id": message_id,
            "conversation_id": resolved_conversation,
            "latency_ms": total_ms,
        }

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _clean_question(self, question: str) -> str:
        text = (question or "").strip()
        limit = int(self.settings.max_question_chars or 0)
        if limit > 0 and len(text) > limit:
            logger.info("question truncated from %d to %d characters", len(text), limit)
            text = text[:limit].rstrip()
        return text

    def _retrieve(
        self,
        question: str,
        top_k: int | None,
        document_ids: list[str] | None,
    ) -> tuple[list[RetrievedChunk], dict[str, Any]]:
        """Retrieve and fit contexts, returning them with their debug payload.

        The debug dict belongs to *this* call. It is built from the retriever's
        configuration plus what this call returned, never read back off the
        shared retriever after the fact.
        """
        started = time.perf_counter()
        debug = self._retrieval_debug(top_k)
        try:
            candidates = self.retriever.retrieve(
                question, top_k=top_k, document_ids=document_ids
            )
        except Exception as exc:
            logger.warning("retrieval error (%s: %s)", type(exc).__name__, exc)
            debug["notes"] = [f"retrieval error: {type(exc).__name__}"]
            return [], debug

        debug["candidates"] = len(candidates)
        if not candidates:
            debug["latency_ms"] = _elapsed_ms(started)
            return [], debug

        if getattr(self.settings, "rerank_enabled", False):
            candidates = rerank(question, candidates)
        fitted, dropped = fit_contexts(
            candidates, getattr(self.settings, "context_token_budget", 0)
        )
        if dropped:
            logger.debug("token budget dropped %d context(s)", dropped)
        debug["scores"] = [round(float(context.score), 4) for context in fitted]
        debug["latency_ms"] = _elapsed_ms(started)
        return fitted, debug

    def _retrieval_debug(self, top_k: int | None) -> dict[str, Any]:
        """An empty diagnostics payload describing how this pipeline retrieves."""
        embedder = getattr(self.retriever, "embedder", None)
        return {
            "strategy": "hybrid" if getattr(self.settings, "hybrid_search", False) else "dense",
            "embedder": str(getattr(embedder, "name", "") or ""),
            "model": str(getattr(embedder, "model", "") or ""),
            "candidates": 0,
            "top_k": int(top_k if top_k is not None else self.settings.top_k),
            "min_score": float(self.settings.min_score),
            "scores": [],
            "latency_ms": 0,
            "notes": [],
        }

    def _generate(self, question: str, contexts: list[RetrievedChunk]) -> GeneratedAnswer:
        try:
            return self.generator.generate(question, contexts)
        except Exception as exc:
            logger.warning("generator error (%s: %s); using extraction", type(exc).__name__, exc)
            fallback = self.fallback.generate(question, contexts)
            return GeneratedAnswer(
                text=fallback.text,
                usage=fallback.usage,
                model=fallback.model,
                degraded=True,
            )

    def _below_floor(self, contexts: list[RetrievedChunk]) -> bool:
        """True when nothing reached the floor.

        Strictly ``<``: the retriever keeps ``score >= min_score`` and the
        guardrail floors inclusively, so a context scoring exactly ``min_score``
        is usable. With ``<=`` here it was retrieved and then refused.
        """
        best = max((context.score for context in contexts), default=0.0)
        return best < float(self.settings.min_score)

    def _generator_model(self) -> str:
        return str(getattr(self.generator, "model", "") or "")

    def _resolve_usage(
        self,
        generated: GeneratedAnswer,
        question: str,
        contexts: list[RetrievedChunk],
        answer: str,
    ) -> Usage:
        """Prefer provider usage; estimate when the provider reported nothing."""
        usage = generated.usage
        if usage and usage.total_tokens > 0:
            if not usage.model:
                usage.model = generated.model or self._generator_model()
            return usage
        return self._estimate_usage(question, contexts, answer, model=generated.model)

    def _estimate_usage(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        answer: str,
        model: str = "",
    ) -> Usage:
        """Token usage estimated from the prompt and the answer.

        Used when the provider reported nothing, and always on the streaming
        path: a streaming generator's token counts are not part of the stream
        contract, so reading them back off the shared generator would bill one
        request with another request's numbers.
        """
        prompt_tokens = estimate_tokens(build_prompt(question, contexts))
        completion_tokens = estimate_tokens(answer)
        return Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            model=model or self._generator_model(),
        )

    def _persist_and_build(
        self,
        question: str,
        answer: str,
        contexts: list[RetrievedChunk],
        conversation_id: str | None,
        *,
        persist: bool,
        usage: Usage,
        grounded: bool,
        refused: bool,
        degraded: bool,
        notes: list[str],
        debug: dict[str, Any],
    ) -> AnswerResult:
        resolved_conversation, message_id = self._persist(
            question, answer, contexts, conversation_id, persist=persist
        )
        return AnswerResult(
            answer=answer,
            contexts=list(contexts),
            usage=usage,
            grounded=grounded,
            degraded=degraded,
            latency_ms=0,  # filled in by _finish
            refused=refused,
            notes=list(notes),
            message_id=message_id,
            conversation_id=resolved_conversation,
            retrieval_debug=dict(debug),
        )

    def _persist(
        self,
        question: str,
        answer: str,
        contexts: list[RetrievedChunk],
        conversation_id: str | None,
        *,
        persist: bool,
    ) -> tuple[str, str]:
        """Write both turns to the store; returns ``(conversation_id, message_id)``.

        Store failures propagate: the API maps them to a 503, so a turn that was
        never written is never reported to the client as a success.
        """
        if not persist or self.store is None:
            return conversation_id or "", ""

        resolved = self._ensure_conversation(conversation_id, question)
        citations = citation_payloads(contexts, answer)
        self.store.add_message(resolved, "user", question)
        message_id = self.store.add_message(resolved, "assistant", answer, citations)
        return resolved, message_id

    def _ensure_conversation(self, conversation_id: str | None, question: str) -> str:
        title = conversation_title(question)
        if conversation_id:
            existing = self.store.get_conversation(conversation_id)
            if existing is not None:
                if existing.get("title") in (DEFAULT_CONVERSATION_TITLE, "", None):
                    self.store.touch_conversation_title(conversation_id, title)
                return conversation_id
            logger.info("conversation %s not found; creating a new one", conversation_id)
        return self.store.create_conversation(title)

    def _finish(
        self,
        result: AnswerResult,
        started: float,
        retrieval_ms: int,
        generation_ms: int,
    ) -> AnswerResult:
        total_ms = _elapsed_ms(started)
        result.latency_ms = total_ms
        result.notes = [
            *result.notes,
            f"retrieval_ms={retrieval_ms}",
            f"generation_ms={generation_ms}",
            f"total_ms={total_ms}",
        ]
        return result


def _injection_notes(flags: list[str]) -> list[str]:
    if not flags:
        return []
    return [f"possible prompt injection in question ({', '.join(flags)}); answered from context only"]


def _elapsed_ms(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)


def _snippet(text: str, limit: int = SNIPPET_CHARS) -> str:
    collapsed = " ".join((text or "").split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[:limit].rstrip() + "..."
