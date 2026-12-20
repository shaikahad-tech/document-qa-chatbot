"""The RAG pipeline: retrieve -> prompt -> generate -> guardrails -> persist.

Both entry points are latency-instrumented: the result carries the **total**
``latency_ms`` and a ``retrieval_ms=...`` note (plus ``generation_ms``), so the
API layer can show where the time went without a second round trip.

Side effects are explicit. ``answer(persist=True)`` (and every
``stream_answer`` call) writes the user message and the assistant message to
the store, creating a conversation when ``conversation_id`` is absent or
unknown. After a call, :attr:`RAGPipeline.last_message_id` and
:attr:`RAGPipeline.last_conversation_id` hold the ids the API needs to return
(``AnswerResult`` is a frozen contract and has no field for them).

``stream_answer`` yields, in this exact order: one ``citations`` event, then
``token`` events, then a single ``done`` event.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterator

from ..config import Settings
from .budget import AnswerCache, budget_key, fit_contexts
from .chunker import estimate_tokens
from .generator import ExtractiveGenerator, Generator
from .guardrails import REFUSAL, enforce
from .prompt import build_prompt
from .rerank import rerank
from .retriever import Retriever
from .safety import detect_injection
from .store import VectorStore
from .types import AnswerResult, GeneratedAnswer, RetrievedChunk, Usage

logger = logging.getLogger(__name__)

__all__ = ["RAGPipeline"]

SNIPPET_CHARS = 240
DEFAULT_CONVERSATION_TITLE = "New conversation"

_CITED_INDEX_RE = re.compile(r"\[(\d{1,3})\]")


class RAGPipeline:
    """Orchestrates one question end to end."""

    def __init__(
        self,
        retriever: Retriever,
        generator: Generator,
        store: VectorStore,
        settings: Settings,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.store = store
        self.settings = settings
        self.last_message_id: str = ""
        self.last_conversation_id: str = ""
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
        self.last_message_id = ""
        self.last_conversation_id = conversation_id or ""

        clean_question = self._clean_question(question)
        if not clean_question:
            return self._finish(
                AnswerResult(
                    answer=REFUSAL,
                    grounded=False,
                    refused=True,
                    notes=["blank question; refused"],
                ),
                started,
                retrieval_ms=0,
                generation_ms=0,
            )

        injection_flags = detect_injection(clean_question)
        if injection_flags:
            logger.warning("possible prompt injection in question: %s", ", ".join(injection_flags))

        cache_key = budget_key(clean_question, document_ids, self.store.count_chunks())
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
            )
            return self._finish(hit, started, retrieval_ms=0, generation_ms=0)

        retrieval_started = time.perf_counter()
        contexts = self._retrieve(clean_question, top_k=top_k, document_ids=document_ids)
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
            degraded=generated.degraded,
            notes=notes,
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
        """Yield ``citations`` -> ``token``* -> ``done`` events."""
        started = time.perf_counter()
        self.last_message_id = ""
        self.last_conversation_id = conversation_id or ""

        clean_question = self._clean_question(question)
        retrieval_started = time.perf_counter()
        contexts = (
            self._retrieve(clean_question, top_k=top_k, document_ids=document_ids)
            if clean_question
            else []
        )
        retrieval_ms = _elapsed_ms(retrieval_started)

        yield {"type": "citations", "citations": self._citation_payloads(contexts)}

        answer_text = ""
        grounded = False
        usage = Usage(model=self._generator_model())
        generation_started = time.perf_counter()

        if not clean_question or not contexts or self._below_floor(contexts):
            answer_text = REFUSAL
            grounded = False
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
                answer_text = ExtractiveGenerator().generate(clean_question, contexts).text
                if answer_text:
                    yield {"type": "token", "text": answer_text}

            cleaned, grounded, notes = enforce(
                answer_text, contexts, min_score=self.settings.min_score
            )
            if cleaned == REFUSAL and answer_text != REFUSAL:
                # Guardrails overruled the streamed text: replace it wholesale.
                yield {"type": "token", "text": f"\n\n{REFUSAL}"}
            answer_text = cleaned
            if notes:
                logger.debug("guardrail notes: %s", "; ".join(notes))

        generation_ms = _elapsed_ms(generation_started)
        usage = self._stream_usage(clean_question, contexts, answer_text, usage)

        resolved_conversation, message_id = self._persist(
            clean_question,
            answer_text,
            contexts,
            conversation_id,
            persist=True,
        )
        self.last_message_id = message_id
        self.last_conversation_id = resolved_conversation

        total_ms = _elapsed_ms(started)
        logger.info(
            "streamed answer in %d ms (retrieval %d ms, generation %d ms, grounded=%s)",
            total_ms,
            retrieval_ms,
            generation_ms,
            grounded,
        )
        yield {
            "type": "done",
            "grounded": grounded,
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
    ) -> list[RetrievedChunk]:
        try:
            candidates = self.retriever.retrieve(
                question, top_k=top_k, document_ids=document_ids
            )
        except Exception as exc:
            logger.warning("retrieval error (%s: %s)", type(exc).__name__, exc)
            return []
        if not candidates:
            return []
        if getattr(self.settings, "rerank_enabled", False):
            candidates = rerank(question, candidates)
        fitted, dropped = fit_contexts(
            candidates, getattr(self.settings, "context_token_budget", 0)
        )
        if dropped:
            logger.debug("token budget dropped %d context(s)", dropped)
        return fitted

    def _generate(self, question: str, contexts: list[RetrievedChunk]) -> GeneratedAnswer:
        try:
            return self.generator.generate(question, contexts)
        except Exception as exc:
            logger.warning("generator error (%s: %s); using extraction", type(exc).__name__, exc)
            fallback = ExtractiveGenerator().generate(question, contexts)
            return GeneratedAnswer(
                text=fallback.text,
                usage=fallback.usage,
                model=fallback.model,
                degraded=True,
            )

    def _below_floor(self, contexts: list[RetrievedChunk]) -> bool:
        best = max((context.score for context in contexts), default=0.0)
        return best <= float(self.settings.min_score)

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
        prompt_tokens = estimate_tokens(build_prompt(question, contexts))
        completion_tokens = estimate_tokens(answer)
        return Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            model=generated.model or self._generator_model(),
        )

    def _stream_usage(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        answer: str,
        fallback_usage: Usage,
    ) -> Usage:
        reported = getattr(self.generator, "last_usage", None)
        if isinstance(reported, Usage) and reported.total_tokens > 0:
            if not reported.model:
                reported.model = self._generator_model()
            return reported
        prompt_tokens = estimate_tokens(build_prompt(question, contexts))
        completion_tokens = estimate_tokens(answer)
        return Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            model=fallback_usage.model or self._generator_model(),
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
    ) -> AnswerResult:
        resolved_conversation, message_id = self._persist(
            question, answer, contexts, conversation_id, persist=persist
        )
        self.last_message_id = message_id
        self.last_conversation_id = resolved_conversation
        return AnswerResult(
            answer=answer,
            contexts=list(contexts),
            usage=usage,
            grounded=grounded,
            degraded=degraded,
            latency_ms=0,  # filled in by _finish
            refused=refused,
            notes=list(notes),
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
        """Write both turns to the store; returns ``(conversation_id, message_id)``."""
        if not persist or self.store is None:
            return conversation_id or "", ""

        resolved = self._ensure_conversation(conversation_id, question)
        if not resolved:
            return conversation_id or "", ""

        citations = self._answer_citations(answer, contexts)
        try:
            self.store.add_message(resolved, "user", question)
            message_id = self.store.add_message(resolved, "assistant", answer, citations)
        except Exception as exc:
            logger.warning("could not persist messages (%s: %s)", type(exc).__name__, exc)
            return resolved, ""
        return resolved, message_id

    def _ensure_conversation(self, conversation_id: str | None, question: str) -> str:
        title = _title_from(question)
        if conversation_id:
            existing = self.store.get_conversation(conversation_id)
            if existing is not None:
                if existing.get("title") in (DEFAULT_CONVERSATION_TITLE, "", None):
                    self.store.touch_conversation_title(conversation_id, title)
                return conversation_id
            logger.info("conversation %s not found; creating a new one", conversation_id)
        return self.store.create_conversation(title)

    def _citation_payloads(self, contexts: list[RetrievedChunk]) -> list[dict]:
        """Wire-format citations for every context, in ``[n]`` order."""
        payloads: list[dict] = []
        for index, context in enumerate(contexts, start=1):
            payloads.append(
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
            )
        return payloads

    def _answer_citations(
        self,
        answer: str,
        contexts: list[RetrievedChunk],
    ) -> list[dict]:
        """Citations the answer actually used (all of them if it cited none)."""
        payloads = self._citation_payloads(contexts)
        cited_indexes = {
            int(match) for match in _CITED_INDEX_RE.findall(answer or "")
        }
        used = [payload for payload in payloads if payload["index"] in cited_indexes]
        return used or payloads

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


def _title_from(question: str, limit: int = 60) -> str:
    collapsed = " ".join((question or "").split())
    if not collapsed:
        return DEFAULT_CONVERSATION_TITLE
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[:limit].rstrip() + "..."
