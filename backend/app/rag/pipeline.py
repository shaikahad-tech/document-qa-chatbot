"""The RAG pipeline: intent -> retrieve -> prompt -> generate -> guardrails -> persist.

``_plan`` decides what a message is (small talk, a question about a whole
document, a follow-up, a plain question) and ``_prepare`` gathers its contexts;
``answer`` and ``stream_answer`` share both.

``_prepare`` has three ways of gathering contexts, and the cheapest is the one
that reaches for similarity last. When every chunk of every document in scope
fits the context budget -- a one-page menu, a handbook -- all of it is sent, in
document order, with no similarity floor (:meth:`RAGPipeline._whole_corpus_contexts`);
an overview question picks passages from the documents themselves
(:mod:`.overview`); anything else is retrieved and ranked. Retrieval's floor is
a statement about similarity, so it is applied once, in the guardrail, and not
to the contexts of the other two paths, whose scores are not similarities.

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

import hashlib
import json
import logging
import re
import time
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from ..config import Settings
from . import overview
from .budget import AnswerCache, budget_key, fit_contexts
from .chunker import estimate_tokens
from .generator import ExtractiveGenerator, Generator, turn_options
from .guardrails import CITATION_RE, REFUSAL, enforce, strip_invalid_citations
from .intent import (
    HISTORY_MESSAGES,
    is_bare_follow_up,
    is_follow_up,
    question_chain,
    search_question,
    small_talk,
)
from .prompt import build_prompt
from .rerank import rerank
from .retriever import Retriever
from .safety import detect_injection
from .sentences import keywords
from .store import VectorStore
from .types import AnswerResult, GeneratedAnswer, RetrievedChunk, StreamOutcome, Usage

logger = logging.getLogger(__name__)

__all__ = ["SNIPPET_CHARS", "RAGPipeline", "citation_payloads", "conversation_title"]

SNIPPET_CHARS = 240
DEFAULT_CONVERSATION_TITLE = "New conversation"
#: Chunks the "send everything" path will load at most. A few hundred words is
#: one or two chunks; this bounds the cost of even asking the question, before
#: any text is read, for a corpus that was never going to fit.
MAX_WHOLE_CHUNKS = 32
#: Stored as the answer when a stream is stopped before its first word.
STOPPED_ANSWER = "Stopped before an answer was written."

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


@dataclass
class _Turn:
    """One message, understood: what it is, and what it will be answered from."""

    question: str
    conversation_id: str | None = None
    #: Looked up when the turn starts, so a chat deleted later is not recreated.
    conversation_exists: bool = False
    conversation_untitled: bool = False
    #: Asked again right after its answer: the reader wants a new one.
    repeated: bool = False
    #: What to search with: the question, plus the earlier ones it leans on.
    search: str = ""
    #: Earlier messages; empty unless the question leans on them.
    history: list[dict[str, Any]] = field(default_factory=list)
    #: ``overview.SUMMARY`` / ``overview.AUTHOR``, or ``""`` for passage retrieval.
    overview: str = ""
    #: Every chunk in scope was sent, so no similarity was computed for any of it.
    whole_corpus: bool = False
    documents: list[Mapping[str, Any]] = field(default_factory=list)
    #: A finished answer that needs no generator: small talk, or a refusal.
    reply: str | None = None
    contexts: list[RetrievedChunk] = field(default_factory=list)
    debug: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    #: What the generator said about its own stream, once it has ended.
    outcome: StreamOutcome | None = None

    @property
    def options(self) -> dict[str, Any]:
        return turn_options(self.history, self.overview, self.whole_corpus)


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

        turn = self._plan(clean_question, document_ids, conversation_id)
        cache_key = self._cache_key(turn, document_ids, top_k)
        cached = None if turn.repeated else self.cache.get(cache_key)
        if cached is not None:
            hit = self._persist_and_build(
                clean_question,
                cached.answer,
                cached.contexts,
                turn,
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
        self._prepare(turn, top_k=top_k, document_ids=document_ids)
        contexts = turn.contexts
        retrieval_ms = _elapsed_ms(retrieval_started)

        if turn.reply is not None:
            refused = turn.reply == REFUSAL
            answer = self._persist_and_build(
                clean_question,
                turn.reply,
                contexts,
                turn,
                persist=persist,
                usage=Usage(model=self._generator_model()),
                grounded=False,
                refused=refused,
                degraded=False,
                notes=turn.notes,
                debug=turn.debug,
            )
            answer.notes.extend(_injection_notes(injection_flags))
            return self._finish(answer, started, retrieval_ms=retrieval_ms, generation_ms=0)

        generation_started = time.perf_counter()
        generated = self._generate(turn)
        generation_ms = _elapsed_ms(generation_started)

        cleaned, grounded, notes = self._enforce(turn, generated.text)
        refused = cleaned == REFUSAL
        usage = self._resolve_usage(generated, turn, cleaned)

        result = self._persist_and_build(
            clean_question,
            cleaned,
            contexts,
            turn,
            persist=persist,
            usage=usage,
            grounded=grounded,
            refused=refused,
            degraded=bool(generated.degraded or getattr(generated, "truncated", False)),
            notes=notes,
            debug=turn.debug,
        )
        result.notes.extend(_injection_notes(injection_flags))
        if not result.degraded:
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
        events = self._stream_events(
            question,
            document_ids=document_ids,
            top_k=top_k,
            conversation_id=conversation_id,
        )
        for event in events:
            if event.get("type") == "done":
                completed = True
            try:
                yield event
            except GeneratorExit:
                # Closed here, not by garbage collection: closing saves the turn.
                close = getattr(events, "close", None)
                if close is not None:
                    close()
                raise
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
        turn = self._plan(clean_question, document_ids, conversation_id)
        cache_key = self._cache_key(turn, document_ids, top_k)
        cached = None if turn.repeated else self.cache.get(cache_key)
        if cached is None:
            self._prepare(turn, top_k=top_k, document_ids=document_ids)
        else:
            turn.contexts = cached.contexts
        contexts = turn.contexts
        retrieval_ms = _elapsed_ms(retrieval_started)

        answer_text = ""
        failed = False
        generation_started = time.perf_counter()
        try:
            yield {"type": "citations", "citations": citation_payloads(contexts)}

            if cached is not None:
                answer_text = cached.answer
                turn.outcome = StreamOutcome(model=cached.usage.model)
                yield {"type": "token", "text": answer_text}
            elif turn.reply is not None:
                answer_text = turn.reply
                yield {"type": "token", "text": answer_text}
            else:
                try:
                    pieces = self.generator.stream(clean_question, contexts, **turn.options)
                    for piece in _watched(pieces, turn):
                        if not piece:
                            continue
                        answer_text += piece
                        yield {"type": "token", "text": piece}
                except Exception as exc:
                    failed = True
                    logger.warning(
                        "generator stream failed (%s: %s); finishing extractively",
                        type(exc).__name__,
                        exc,
                    )

                if not answer_text.strip():
                    failed = True
                    fallback = self.fallback.generate(clean_question, contexts, **turn.options)
                    answer_text = fallback.text
                    turn.outcome = StreamOutcome(model=fallback.model, degraded=True)
                    if answer_text:
                        yield {"type": "token", "text": answer_text}
        except GeneratorExit:
            # The reader left or pressed Stop. Past this block the turn has been
            # stored, so a later close cannot save it a second time.
            self._save_stopped(turn, answer_text)
            raise

        generation_ms = _elapsed_ms(generation_started)

        # The guardrail verdict is authoritative; the streamed tokens were only
        # provisional. Never append the refusal to text that is already on the
        # wire -- ``done.answer`` replaces it wholesale.
        notes, grounded = turn.notes, False
        if cached is not None:
            grounded, notes = cached.grounded, cached.notes
        elif turn.reply is None:
            answer_text, grounded, notes = self._enforce(turn, answer_text)
        refused = answer_text == REFUSAL
        outcome = turn.outcome or StreamOutcome()
        # As in ``answer``: a cut-off answer is reported as a degraded one.
        degraded = failed or outcome.degraded or outcome.truncated
        usage = self._estimate_usage(turn, answer_text, model=outcome.model)
        if cached is None and turn.reply is None and not degraded:
            result = AnswerResult(
                answer=answer_text, contexts=contexts, usage=usage,
                grounded=grounded, refused=refused, notes=notes,
            )
            self.cache.put(cache_key, result)

        resolved_conversation, message_id = self._persist(
            clean_question,
            answer_text,
            contexts,
            turn,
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

    def _cache_key(
        self, turn: _Turn, document_ids: list[str] | None, top_k: int | None
    ) -> str:
        key = budget_key(
            turn.question,
            document_ids,
            self.store.corpus_version(),
            self.settings.top_k if top_k is None else top_k,
            float(self.settings.min_score),
            settings=self.settings,
        )
        if turn.history:
            # The answer depends on this conversation, so the key does too.
            spoken = json.dumps([[m.get("role"), m.get("content")] for m in turn.history])
            key += hashlib.sha256(spoken.encode()).hexdigest()
        return key

    def _plan(
        self,
        question: str,
        document_ids: list[str] | None,
        conversation_id: str | None,
    ) -> _Turn:
        """Work out what ``question`` is, without retrieving anything yet."""
        turn = _Turn(question, conversation_id, search=search_question([question]))
        conversation: Mapping[str, Any] | None = None
        if conversation_id and self.store is not None:
            conversation = self.store.get_conversation(conversation_id)
            if conversation is None:
                logger.info("conversation %s not found; creating a new one", conversation_id)
        if conversation is not None:
            turn.conversation_exists = True
            asked = [m["content"] for m in conversation.get("messages") or [] if m["role"] == "user"]
            turn.repeated = asked[-1:] == [question]
            turn.conversation_untitled = conversation.get("title") in (
                DEFAULT_CONVERSATION_TITLE, "", None,
            )
        if not question:
            turn.reply = REFUSAL
            turn.notes.append("blank question; refused")
            return turn
        turn.reply = small_talk(question)
        if turn.reply is not None:
            turn.notes.append("small talk; no document consulted")
            return turn

        turn.overview, turn.documents = self._overview(question, document_ids)
        if turn.overview or conversation is None or not is_follow_up(question):
            return turn
        history = (conversation.get("messages") or [])[-HISTORY_MESSAGES:]
        chain = question_chain(question, history)
        if len(chain) == 1:
            return turn
        turn.history = history
        # Two questions in a row are mostly phrasing; search with what they name.
        turn.search = keywords(search_question(chain))
        if all(map(is_bare_follow_up, chain[1:])):
            # "Tell me more" after a summary is still about the whole document.
            turn.overview, turn.documents = self._overview(chain[0], document_ids)
        return turn

    def _overview(
        self, question: str, document_ids: list[str] | None
    ) -> tuple[str, list[Mapping[str, Any]]]:
        if not overview.kind_of(question):
            return "", []
        documents = [
            document
            for document in self.store.list_documents()
            if document_ids is None or document["id"] in document_ids
        ]
        return overview.detect(question, documents)

    def _prepare(
        self, turn: _Turn, top_k: int | None, document_ids: list[str] | None
    ) -> None:
        """Fill in the turn's contexts, or its refusal when there are none to use."""
        if turn.reply is not None:
            return
        if turn.overview:
            turn.contexts, turn.debug = self._document_contexts(turn, top_k)
        else:
            whole = self._whole_corpus_contexts(document_ids)
            if whole is not None:
                turn.contexts, turn.debug = whole
                turn.whole_corpus = True
            else:
                turn.contexts, turn.debug = self._retrieve(
                    turn.search, top_k=top_k, document_ids=document_ids
                )
        if not turn.contexts:
            turn.reply = REFUSAL
            turn.notes.append("no context retrieved; refused")

    def _whole_corpus_contexts(
        self, document_ids: list[str] | None
    ) -> tuple[list[RetrievedChunk], dict[str, Any]] | None:
        """Every chunk in scope, in document order, when they all fit the prompt.

        Reaching for similarity is only worth it when the corpus does not fit.
        When it does -- a one-page menu, a handbook, anything of a few hundred
        words -- the model is given all of it, with no similarity floor and no
        refusal from retrieval: the single chunk that holds the answer cannot be
        filtered out before the model has read it.

        ``None`` means "it does not fit; retrieve instead". The cost of finding
        out is bounded twice over: the chunk *count* is read from the document
        rows first, and the text is then counted with the same estimator the
        budget uses. Vectors are never loaded on this path, which is why
        :meth:`VectorStore.chunk_page` is used rather than ``all_chunks``.

        ``score`` is ``1.0`` and not a cosine: nothing was compared to the
        question. It says what is true of these contexts -- the whole of every
        document in scope is present, so no passage was passed over. Like the
        overview path (:mod:`.overview`), this is not a similarity, so
        ``min_score`` does not apply to it.
        """
        budget = int(getattr(self.settings, "context_token_budget", 0) or 0)
        if budget <= 0 or self.store is None:
            return None
        started = time.perf_counter()
        documents = [
            document
            for document in self.store.list_documents()
            if document_ids is None or document["id"] in document_ids
        ]
        if not documents:
            return None
        if sum(int(document.get("chunk_count") or 0) for document in documents) > MAX_WHOLE_CHUNKS:
            return None

        contexts: list[RetrievedChunk] = []
        spent = 0
        for document in documents:
            rows = self.store.chunk_page(document["id"], 0, MAX_WHOLE_CHUNKS - len(contexts) + 1)
            if len(contexts) + len(rows) > MAX_WHOLE_CHUNKS:
                return None  # chunk_count was stale: the corpus is larger than it said
            for row in rows:
                spent += estimate_tokens(str(row.get("text") or ""))
                if spent > budget:
                    return None
                contexts.append(
                    RetrievedChunk(
                        chunk_id=str(row["id"]),
                        document_id=str(document["id"]),
                        document_title=str(document.get("title") or "Untitled document"),
                        text=str(row.get("text") or ""),
                        ordinal=int(row.get("ordinal") or 0),
                        page=row.get("page"),
                        heading=row.get("heading"),
                        score=1.0,
                        dense_score=1.0,
                    )
                )
        if not contexts:
            return None
        debug = self._retrieval_debug(None)
        debug["strategy"] = "whole"
        debug["candidates"] = len(contexts)
        debug["scores"] = [1.0] * len(contexts)
        debug["latency_ms"] = _elapsed_ms(started)
        debug["notes"] = [
            f"every chunk in scope fits the context budget ({spent} of {budget} tokens); "
            "all of it was sent, with no similarity floor"
        ]
        return contexts, debug

    def _document_contexts(
        self, turn: _Turn, top_k: int | None
    ) -> tuple[list[RetrievedChunk], dict[str, Any]]:
        """Contexts chosen from the documents themselves (see :mod:`.overview`)."""
        started = time.perf_counter()
        debug = self._retrieval_debug(top_k)
        debug["strategy"] = "overview"
        # A document at a time: vectors of a large corpus must not load at once.
        rows = [
            self.store.all_chunks([document["id"]])
            for document in turn.documents[: overview.MAX_DOCUMENTS]
        ]
        debug["candidates"] = sum(map(len, rows))
        contexts, _dropped = fit_contexts(
            overview.select_contexts(turn.overview, rows),
            getattr(self.settings, "context_token_budget", 0),
        )
        debug["scores"] = [round(float(context.score), 4) for context in contexts]
        debug["latency_ms"] = _elapsed_ms(started)
        return contexts, debug

    def _enforce(self, turn: _Turn, answer: str) -> tuple[str, bool, list[str]]:
        """The guardrail verdict; the similarity floor only judges similarity.

        The pipeline no longer refuses *before* generating: passages below the
        floor are handed to the generator, which says honestly whether they
        helped. The floor is applied once, here, and only as evidence about
        similarity -- the offline extractive generator has no such judgement of
        its own, and will quote a stray sentence from an unrelated book. It
        does not apply to the overview or whole-corpus contexts, whose scores
        are not similarities to the question.
        """
        floor = 0.0 if turn.overview or turn.whole_corpus else self.settings.min_score
        cleaned, grounded, notes = enforce(answer, turn.contexts, min_score=floor)
        left_out = len(turn.documents) - overview.MAX_DOCUMENTS
        if turn.overview == overview.SUMMARY and grounded and left_out > 0:
            cleaned += (
                f"\n\nThis covers {overview.MAX_DOCUMENTS} of your {len(turn.documents)} "
                "documents. Name one to summarise it on its own."
            )
        return cleaned, grounded, notes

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

    def _generate(self, turn: _Turn) -> GeneratedAnswer:
        try:
            return self.generator.generate(turn.question, turn.contexts, **turn.options)
        except Exception as exc:
            logger.warning("generator error (%s: %s); using extraction", type(exc).__name__, exc)
            fallback = self.fallback.generate(turn.question, turn.contexts, **turn.options)
            return GeneratedAnswer(
                text=fallback.text,
                usage=fallback.usage,
                model=fallback.model,
                degraded=True,
            )

    def _generator_model(self) -> str:
        return str(getattr(self.generator, "model", "") or "")

    def _resolve_usage(
        self,
        generated: GeneratedAnswer,
        turn: _Turn,
        answer: str,
    ) -> Usage:
        """Prefer provider usage; estimate when the provider reported nothing."""
        usage = generated.usage
        if usage and usage.total_tokens > 0:
            if not usage.model:
                usage.model = generated.model or self._generator_model()
            return usage
        return self._estimate_usage(turn, answer, model=generated.model)

    def _estimate_usage(
        self,
        turn: _Turn,
        answer: str,
        model: str = "",
    ) -> Usage:
        """Token usage estimated from the prompt and the answer.

        Used when the provider reported nothing, and always on the streaming
        path: a streaming generator's token counts are not part of the stream
        contract, so reading them back off the shared generator would bill one
        request with another request's numbers.
        """
        if turn.reply is not None and turn.reply != REFUSAL:
            return Usage(model=self._generator_model())  # small talk: no prompt was built
        prompt_tokens = estimate_tokens(
            build_prompt(turn.question, turn.contexts, turn.history, turn.overview)
        )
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
        turn: _Turn,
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
            question, answer, contexts, turn, persist=persist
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
        turn: _Turn,
        *,
        persist: bool,
    ) -> tuple[str, str]:
        """Write both turns to the store; returns ``(conversation_id, message_id)``.

        Store failures propagate: the API maps them to a 503, so a turn that was
        never written is never reported to the client as a success.
        """
        if not persist or self.store is None:
            return turn.conversation_id or "", ""

        conversation_id = turn.conversation_id
        if not turn.conversation_exists:
            conversation_id = self.store.create_conversation(conversation_title(question))
        message_id = self.store.add_turn(
            conversation_id, question, answer, citation_payloads(contexts, answer)
        )
        if message_id is None:
            # Deleted while the answer was being written: the reader still gets
            # the answer, but the chat they removed must not come back.
            logger.info("conversation %s was deleted mid-answer; not saved", conversation_id)
            return conversation_id, ""
        if turn.conversation_untitled:
            self.store.touch_conversation_title(conversation_id, conversation_title(question))
        return conversation_id, message_id

    def _save_stopped(self, turn: _Turn, answer: str) -> None:
        """Keep a question whose stream was closed early, with what was written."""
        cleaned, _notes = strip_invalid_citations(answer, len(turn.contexts))
        cleaned = cleaned.strip()
        try:
            self._persist(
                turn.question,
                cleaned if any(map(str.isalnum, cleaned)) else STOPPED_ANSWER,
                turn.contexts if cleaned else [],
                turn,
                persist=True,
            )
        except Exception:
            # Nobody is listening any more; raising would only hide the close.
            logger.exception("could not save a stopped answer")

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


def _watched(pieces: Iterable[str], turn: _Turn) -> Iterator[str]:
    """``pieces``, noting on ``turn`` what the generator returned at the end."""
    turn.outcome = yield from pieces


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
