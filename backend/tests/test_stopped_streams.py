"""Streams that end early, and what each stream reports about itself."""

from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest
from app.main import create_app
from app.rag.generator import GeminiGenerator
from app.rag.pipeline import STOPPED_ANSWER, RAGPipeline
from app.rag.types import StreamOutcome

QUESTION = "When is the carbon cartridge replaced?"
DOCUMENT = "The carbon cartridge is replaced every 90 days because its pores become saturated."


class _Scripted:
    name = model = "scripted"
    degraded = False

    def __init__(self, pieces=("Every 90 ", "days [1]", " [7] and more."), outcome=None) -> None:
        self.pieces, self.outcome = pieces, outcome

    def stream(self, question, contexts, **_options):
        yield from self.pieces
        return self.outcome


@pytest.fixture
def make(tmp_settings, store, retriever, ingestor):
    ingestor.ingest_bytes(DOCUMENT.encode(), "manual.txt")
    return lambda generator: RAGPipeline(retriever, generator, store, tmp_settings)


def _messages(store):
    chats = store.list_conversations()
    assert len(chats) <= 1
    if not chats:
        return []
    return [(m["role"], m["content"]) for m in store.get_conversation(chats[0]["id"])["messages"]]


@pytest.mark.parametrize(
    ("frames", "answer"), [(1, STOPPED_ANSWER), (2, "Every 90"), (4, "Every 90 days [1] and more.")]
)
def test_a_stopped_stream_keeps_the_question(make, store, frames, answer) -> None:
    events = make(_Scripted()).stream_answer(QUESTION)
    for _ in range(frames):
        next(events)
    events.close()
    events.close()
    assert _messages(store) == [("user", QUESTION), ("assistant", answer)]


def test_closing_a_finished_stream_saves_nothing_more(make, store) -> None:
    events = make(_Scripted()).stream_answer(QUESTION)
    while next(events)["type"] != "done":
        pass
    events.close()
    assert len(_messages(store)) == 2


def test_stopping_does_not_bring_a_deleted_chat_back(make, store) -> None:
    chat = store.create_conversation("Doomed")
    events = make(_Scripted()).stream_answer(QUESTION, conversation_id=chat)
    next(events)
    store.delete_conversation(chat)
    events.close()
    assert store.list_conversations() == []


def test_a_client_that_disconnects_keeps_its_question(tmp_settings) -> None:
    class _Slow(_Scripted):
        def stream(self, question, contexts, **_options):
            yield "Every 90 "
            time.sleep(0.2)
            yield "days [1]."
            time.sleep(0.2)
            yield " Never sent."

    app = create_app(settings=tmp_settings)
    body = json.dumps({"question": QUESTION}).encode()

    async def scenario() -> list:
        async with app.router.lifespan_context(app):
            container = app.state.container
            container.ingestor._inner.ingest_bytes(DOCUMENT.encode(), "manual.txt")
            container.pipeline.generator = _Slow()
            left = asyncio.Event()
            requests = iter([{"type": "http.request", "body": body, "more_body": False}])

            async def receive():
                message = next(requests, None)
                if message is None:
                    await left.wait()
                    return {"type": "http.disconnect"}
                return message

            async def send(message) -> None:
                if b"Every 90" in message.get("body", b""):
                    left.set()

            scope = {
                "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
                "http_version": "1.1", "method": "POST", "scheme": "http",
                "path": "/api/chat/stream", "raw_path": b"/api/chat/stream", "query_string": b"",
                "headers": [(b"host", b"localhost"), (b"content-type", b"application/json"),
                            (b"content-length", str(len(body)).encode())],
                "client": ("127.0.0.1", 1), "server": ("localhost", 80), "root_path": "",
            }
            await app(scope, receive, send)
            for _ in range(100):
                if _messages(container.store):
                    break
                await asyncio.sleep(0.02)
            return _messages(container.store)

    stored = asyncio.run(scenario())
    assert [role for role, _ in stored] == ["user", "assistant"]
    assert stored[1][1].startswith("Every 90") and "Never sent" not in stored[1][1]


def test_an_answer_cut_off_by_the_token_limit_is_degraded_in_done(make) -> None:
    frame = {"candidates": [{"content": {"parts": [{"text": "Half [1]"}]}, "finishReason": "MAX_TOKENS"}]}
    client = httpx.Client(transport=httpx.MockTransport(
        lambda _request: httpx.Response(200, text=f"data: {json.dumps(frame)}\n\n")
    ))
    generator = GeminiGenerator("key", model="a", client=client)
    done = list(make(generator).stream_answer(QUESTION))[-1]
    assert (done["answer"], done["degraded"], done["usage"]["model"]) == ("Half [1]", True, "a")
    assert generator.degraded is False  # the provider itself is healthy


def test_simultaneous_streams_report_their_own_outcome(make) -> None:
    generator = _Scripted(outcome=StreamOutcome(model="x", degraded=True))
    pipeline = make(generator)
    failing = pipeline.stream_answer(QUESTION)
    next(failing), next(failing)
    generator.outcome = StreamOutcome(model="y")
    healthy = pipeline.stream_answer(QUESTION)
    next(healthy), next(healthy)
    generator.degraded = True  # whatever the shared flag says
    assert list(healthy)[-1]["degraded"] is False
    generator.outcome = StreamOutcome(model="x", degraded=True)
    assert list(failing)[-1]["degraded"] is True


def test_a_repeated_question_streams_from_the_cache_until_asked_again(make) -> None:
    pipeline = make(_Scripted())
    asked = []
    stream = pipeline.generator.stream
    pipeline.generator.stream = lambda *a, **k: asked.append(1) or stream(*a, **k)

    first = list(pipeline.stream_answer(QUESTION))[-1]
    second = list(pipeline.stream_answer(QUESTION))[-1]
    assert second["answer"] == first["answer"] and len(asked) == 1
    assert second["conversation_id"] != first["conversation_id"]  # stored as its own chat

    list(pipeline.stream_answer(QUESTION, conversation_id=first["conversation_id"]))
    assert len(asked) == 2  # "Ask again" in the same chat wants a new answer
