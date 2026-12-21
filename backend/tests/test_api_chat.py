"""HTTP-level tests for chat, streaming, conversations and feedback."""

from __future__ import annotations

import contextlib
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

# Make ``backend/`` importable without relying on a conftest.py.
BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import Settings
from app.main import create_app
from app.models import MESSAGE_PAGE_DEFAULT, MESSAGE_PAGE_MAX
from app.services.fetch import FetchedFile

PARAGRAPH = (
    "Relativity is a theory of space and time published by Albert Einstein. "
    "The speed of light in a vacuum is constant for every observer. "
    "General relativity describes gravity as the curvature of spacetime caused "
    "by mass and energy, and it was published in nineteen fifteen. "
)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def make_settings(tmp_path: Path, **overrides) -> Settings:
    defaults = dict(
        offline_mode=True,
        db_path=tmp_path / "docqa.sqlite3",
        upload_dir=tmp_path / "uploads",
        samples_dir=tmp_path / "samples",
        # Never the repository's own .env: these tests write this file.
        env_path=tmp_path / ".env",
        max_upload_mb=1,
        chunk_size_words=60,
        chunk_overlap_words=10,
        embed_batch_size=4,
        min_score=0.0,
    )
    defaults.update(overrides)
    settings = Settings(**defaults)
    settings.ensure_dirs()
    return settings


@contextlib.contextmanager
def client_for(tmp_path: Path, **overrides):
    settings = make_settings(tmp_path, **overrides)
    app = create_app(settings=settings)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client, settings


def upload(client: TestClient, filename: str, text: str) -> dict:
    response = client.post(
        "/api/documents",
        files={"file": (filename, text.encode("utf-8"), "text/plain")},
    )
    assert response.status_code == 201, response.text
    return response.json()


def parse_sse(body: str) -> list:
    """Split an SSE body into decoded frames (``[DONE]`` stays a string)."""
    frames: list = []
    for block in body.split("\n\n"):
        block = block.strip()
        if not block:
            continue
        for line in block.splitlines():
            if not line.startswith("data:"):
                continue
            payload = line[len("data:") :].strip()
            frames.append(payload if payload == "[DONE]" else json.loads(payload))
    return frames


# --------------------------------------------------------------------------- #
# chat happy path
# --------------------------------------------------------------------------- #
def test_chat_answers_from_an_indexed_document(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        document = upload(client, "relativity.txt", PARAGRAPH)

        response = client.post(
            "/api/chat",
            json={"question": "Who published the theory of relativity?"},
        )

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["answer"].strip()
        assert body["conversation_id"]
        assert body["message_id"]
        assert isinstance(body["citations"], list)
        assert body["refused"] is False
        assert body["latency_ms"] >= 0
        assert isinstance(body["usage"], dict)
        for citation in body["citations"]:
            assert citation["index"] >= 1
            assert citation["document_id"] == document["id"]
            assert citation["chunk_id"]
            assert "snippet" in citation


def test_chat_can_restrict_to_a_document_id(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        document = upload(client, "relativity.txt", PARAGRAPH)

        response = client.post(
            "/api/chat",
            json={
                "question": "What is the speed of light?",
                "document_ids": [document["id"]],
                "top_k": 3,
            },
        )

        assert response.status_code == 200, response.text
        body = response.json()
        assert all(c["document_id"] == document["id"] for c in body["citations"])


def test_chat_with_debug_returns_retrieval_debug(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        upload(client, "relativity.txt", PARAGRAPH)

        response = client.post(
            "/api/chat",
            json={"question": "What is general relativity?", "include_debug": True},
        )

        assert response.status_code == 200, response.text
        debug = response.json()["debug"]
        assert debug is not None
        assert debug["strategy"]
        assert debug["top_k"] >= 1
        assert isinstance(debug["scores"], list)
        # fix 9: timing/guardrail notes are reachable through the debug payload
        assert any(note.startswith("retrieval_ms=") for note in debug["notes"])
        assert any(note.startswith("total_ms=") for note in debug["notes"])


def test_chat_reuses_an_existing_conversation(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        upload(client, "relativity.txt", PARAGRAPH)
        first = client.post("/api/chat", json={"question": "What is relativity?"}).json()

        second = client.post(
            "/api/chat",
            json={
                "question": "When was general relativity published?",
                "conversation_id": first["conversation_id"],
            },
        )

        assert second.status_code == 200, second.text
        assert second.json()["conversation_id"] == first["conversation_id"]
        assert second.json()["message_id"] != first["message_id"]

        conversation = client.get(f"/api/conversations/{first['conversation_id']}")
        assert conversation.status_code == 200
        messages = conversation.json()["messages"]
        assert len(messages) >= 4
        assert messages[0]["role"] == "user"


def test_chat_with_unknown_conversation_is_404(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        upload(client, "relativity.txt", PARAGRAPH)

        response = client.post(
            "/api/chat",
            json={"question": "Hello?", "conversation_id": "missing"},
        )

        assert response.status_code == 404
        assert response.json()["code"] == "not_found"


# --------------------------------------------------------------------------- #
# graceful refusal with an empty index
# --------------------------------------------------------------------------- #
def test_chat_without_documents_refuses_gracefully(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        response = client.post("/api/chat", json={"question": "What is relativity?"})

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["refused"] is True
        assert body["grounded"] is False
        assert "could not find" in body["answer"].lower()
        assert body["citations"] == []
        assert body["conversation_id"]
        assert "Traceback" not in response.text


def test_chat_after_deleting_every_document_refuses(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        document = upload(client, "relativity.txt", PARAGRAPH)
        assert client.delete(f"/api/documents/{document['id']}").status_code == 200

        response = client.post("/api/chat", json={"question": "What is relativity?"})

        assert response.status_code == 200, response.text
        assert response.json()["refused"] is True


def test_chat_rejects_a_blank_question(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        response = client.post("/api/chat", json={"question": "   "})

        assert response.status_code == 400
        assert response.json()["code"] == "bad_request"


def test_chat_stream_rejects_a_blank_question_with_json(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        response = client.post("/api/chat/stream", json={"question": ""})

        assert response.status_code == 400
        assert response.json()["code"] == "bad_request"


# --------------------------------------------------------------------------- #
# streaming
# --------------------------------------------------------------------------- #
def test_chat_stream_emits_sse_frames_ending_with_done(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        upload(client, "relativity.txt", PARAGRAPH)

        with client.stream(
            "POST",
            "/api/chat/stream",
            json={"question": "What does general relativity describe?"},
        ) as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            assert response.headers["cache-control"] == "no-cache"
            assert response.headers["x-accel-buffering"] == "no"
            body = "".join(response.iter_text())

        frames = parse_sse(body)
        assert frames, body
        assert frames[-1] == "[DONE]"

        events = [frame for frame in frames if frame != "[DONE]"]
        types = [event.get("type") for event in events]
        assert "token" in types
        assert types[-1] == "done"
        assert "citations" in types

        done = events[-1]
        assert done["conversation_id"]
        assert done["message_id"]
        assert "grounded" in done
        assert done["answer"]
        assert done["refused"] is False
        assert done["degraded"] is False

        tokens = "".join(e["text"] for e in events if e["type"] == "token")
        assert tokens.strip()


def test_chat_stream_without_documents_refuses(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        with client.stream(
            "POST", "/api/chat/stream", json={"question": "Anything there?"}
        ) as response:
            assert response.status_code == 200
            body = "".join(response.iter_text())

        frames = parse_sse(body)
        assert frames[-1] == "[DONE]"
        events = [frame for frame in frames if frame != "[DONE]"]
        # The contract is citations -> token* -> done on every path, including
        # the empty corpus; this branch used to start with a token.
        assert events[0]["type"] == "citations"
        assert events[0]["citations"] == []
        tokens = [event["text"] for event in events if event["type"] == "token"]
        assert len(tokens) == 1 and "could not find" in tokens[0].lower()
        assert events[-1]["type"] == "done"
        assert events[-1]["grounded"] is False
        assert events[-1]["refused"] is True
        assert events[-1]["answer"] == tokens[0]


def test_chat_stream_with_unknown_conversation_is_json_404(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        upload(client, "relativity.txt", PARAGRAPH)

        response = client.post(
            "/api/chat/stream",
            json={"question": "Hello?", "conversation_id": "missing"},
        )

        assert response.status_code == 404
        assert response.json()["code"] == "not_found"


def test_chat_stream_survives_a_pipeline_error(tmp_path: Path) -> None:
    """A broken generator still closes with error -> done -> [DONE]."""

    class ExplodingPipeline:
        def stream_answer(self, *args, **kwargs):
            yield {"type": "citations", "citations": []}
            yield {"type": "token", "text": "partial "}
            raise RuntimeError("boom")

    with client_for(tmp_path) as (client, _settings):
        upload(client, "relativity.txt", PARAGRAPH)
        client.app.state.container.pipeline = ExplodingPipeline()

        with client.stream(
            "POST", "/api/chat/stream", json={"question": "What is relativity?"}
        ) as response:
            assert response.status_code == 200
            body = "".join(response.iter_text())

        frames = parse_sse(body)
        assert frames[-1] == "[DONE]"
        events = [frame for frame in frames if frame != "[DONE]"]
        types = [event["type"] for event in events]
        # the error frame is still reported, and the frame order guarantee holds
        assert "error" in types
        assert types[-1] == "done"
        done = events[-1]
        assert done["incomplete"] is True
        assert done["message_id"] == ""
        # whatever reached the client is not silently thrown away
        assert done["answer"] == "partial "
        assert "Traceback" not in body
        assert "boom" not in body


# --------------------------------------------------------------------------- #
# injected fake container (works even when the rag stack is stubbed)
# --------------------------------------------------------------------------- #
def test_endpoints_use_the_container_from_app_state(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    app = create_app(settings=settings)

    class FakeStore:
        def __init__(self) -> None:
            self.documents: list[dict] = []

        def list_documents(self):
            return list(self.documents)

        def count_chunks(self):
            return 0

        def ping(self):
            return True

        def create_conversation(self, title="New conversation"):
            return "fake-conversation"

        def get_conversation(self, conversation_id):
            return {"id": conversation_id, "title": "Fake", "messages": []}

        def add_turn(self, conversation_id, question, answer, citations=None):
            return "fake-assistant-message"

    app.state.container = SimpleNamespace(
        settings=settings,
        store=FakeStore(),
        embedder=SimpleNamespace(name="fake-embedder"),
        retriever=SimpleNamespace(),
        generator=SimpleNamespace(model="fake-model"),
        pipeline=SimpleNamespace(),
        ingestor=SimpleNamespace(),
        health_counts=lambda: (0, 0),
    )

    with TestClient(app, raise_server_exceptions=False) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["embedder"] == "fake-embedder"
        assert health["documents"] == 0

        documents = client.get("/api/documents").json()
        assert documents == {"documents": [], "total_chunks": 0}

        chat = client.post("/api/chat", json={"question": "Anything?"})
        assert chat.status_code == 200
        assert chat.json()["conversation_id"] == "fake-conversation"
        assert chat.json()["refused"] is True


# --------------------------------------------------------------------------- #
# conversations & feedback
# --------------------------------------------------------------------------- #
def test_list_conversations(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        upload(client, "relativity.txt", PARAGRAPH)
        chat = client.post("/api/chat", json={"question": "What is relativity?"}).json()

        response = client.get("/api/conversations")

        assert response.status_code == 200
        conversations = response.json()["conversations"]
        assert len(conversations) == 1
        assert conversations[0]["id"] == chat["conversation_id"]
        assert conversations[0]["message_count"] >= 2
        assert conversations[0]["title"]


def test_get_unknown_conversation_is_404(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        response = client.get("/api/conversations/nope")

        assert response.status_code == 404
        assert response.json()["code"] == "not_found"


def test_feedback_is_accepted(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        upload(client, "relativity.txt", PARAGRAPH)
        chat = client.post("/api/chat", json={"question": "What is relativity?"}).json()

        response = client.post(
            "/api/feedback",
            json={"message_id": chat["message_id"], "rating": "up", "comment": "helpful"},
        )

        assert response.status_code == 200
        assert response.json() == {"ok": True}


def test_feedback_for_an_unknown_message_is_404(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        response = client.post(
            "/api/feedback", json={"message_id": "no-such-message", "rating": "up"}
        )

        assert response.status_code == 404
        assert response.json()["code"] == "not_found"
        assert "Traceback" not in response.text


def test_feedback_rejects_an_invalid_rating(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        response = client.post(
            "/api/feedback", json={"message_id": "whatever", "rating": "sideways"}
        )

        assert response.status_code == 422
        assert response.json()["code"] == "validation_error"


def test_unknown_api_path_is_a_json_404(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        response = client.get("/api/not-a-real-endpoint")

        assert response.status_code == 404
        body = response.json()
        assert body["code"] == "not_found"
        assert body["detail"]


# --------------------------------------------------------------------------- #
# regressions: threadpool streaming, citation parity, failed writes
# --------------------------------------------------------------------------- #
def test_concurrent_streams_do_not_block_the_event_loop(tmp_path: Path) -> None:
    """Streams run off the event loop, so two of them (and a probe) interleave.

    The conversation lookup is a SQLite read and the pipeline is blocking; if
    either ran on the loop, the second stream could not even start and
    ``/api/health`` would wait for both. (The conversation itself is created
    lazily at persist time now, so the blocking store call under test is the
    lookup of an existing conversation.)
    """

    class SlowPipeline:
        def stream_answer(self, *args, **kwargs):
            yield {"type": "citations", "citations": []}
            for index in range(3):
                time.sleep(0.2)
                yield {"type": "token", "text": f"w{index} "}
            yield {
                "type": "done",
                "answer": "w0 w1 w2 ",
                "grounded": True,
                "refused": False,
                "degraded": False,
                "usage": {},
                "message_id": "slow-message",
                "conversation_id": "slow-conversation",
                "latency_ms": 600,
            }

    class SlowStore:
        """Delegates everything but makes the conversation lookup slow."""

        def __init__(self, inner) -> None:
            self._inner = inner

        def get_conversation(self, conversation_id: str):
            time.sleep(0.6)
            return self._inner.get_conversation(conversation_id)

        def __getattr__(self, name: str):
            return getattr(self._inner, name)

    with client_for(tmp_path) as (client, _settings):
        upload(client, "relativity.txt", PARAGRAPH)
        container = client.app.state.container
        conversation_id = container.store.create_conversation("Concurrent")
        container.pipeline = SlowPipeline()
        container.store = SlowStore(container.store)

        bodies: dict[str, str] = {}

        def run_stream(name: str) -> None:
            with client.stream(
                "POST",
                "/api/chat/stream",
                json={"question": "What is relativity?", "conversation_id": conversation_id},
            ) as response:
                bodies[name] = "".join(response.iter_text())

        streamers = [threading.Thread(target=run_stream, args=(name,)) for name in ("a", "b")]
        for streamer in streamers:
            streamer.start()
        time.sleep(0.1)  # both streams are now inside the slow conversation write

        started = time.monotonic()
        health = client.get("/api/health")
        elapsed = time.monotonic() - started
        for streamer in streamers:
            streamer.join()

        assert health.status_code == 200
        assert elapsed < 0.4, f"health waited {elapsed:.2f}s for the streams"
        for name in ("a", "b"):
            frames = parse_sse(bodies[name])
            assert frames[-1] == "[DONE]"
            assert "".join(f["text"] for f in frames[:-1] if f["type"] == "token") == "w0 w1 w2 "


def test_chat_and_the_stored_message_agree_on_citations(tmp_path: Path) -> None:
    """One payload builder: the wire list and the transcript must match exactly."""
    with client_for(tmp_path) as (client, _settings):
        upload(client, "relativity.txt", PARAGRAPH * 3)

        body = client.post(
            "/api/chat", json={"question": "What does general relativity describe?"}
        ).json()
        conversation = client.get(f"/api/conversations/{body['conversation_id']}").json()
        stored = conversation["messages"][1]["citations"]

        assert body["citations"] == stored
        for citation in body["citations"]:
            assert len(citation["snippet"]) <= 243  # 240 chars + the ellipsis


def test_chat_reports_a_failed_write_as_503(tmp_path: Path) -> None:
    """A turn that could not be persisted must not be answered with a 200."""
    with client_for(tmp_path) as (client, _settings):
        upload(client, "relativity.txt", PARAGRAPH)
        container = client.app.state.container

        def boom(*args, **kwargs):
            raise RuntimeError("disk full")

        container.store.add_turn = boom

        response = client.post("/api/chat", json={"question": "What is relativity?"})

        assert response.status_code == 503
        assert response.json()["code"] == "service_unavailable"
        assert "disk full" not in response.text


# --------------------------------------------------------------------------- #
# regressions: a stream always ends with exactly one done frame
# --------------------------------------------------------------------------- #
def test_a_stream_that_yields_nothing_still_ends_with_citations_and_done(
    tmp_path: Path,
) -> None:
    """A pipeline generator that yields nothing must not leave the client hanging.

    The frame order is documented as ``citations`` -> ``token``* -> ``done`` ->
    ``[DONE]``. Nothing enforced it: an empty generator ended the stream with no
    ``done`` at all, so a client that waits for one waits for ever.
    """

    class SilentPipeline:
        def stream_answer(self, *args, **kwargs):
            yield from ()

    with client_for(tmp_path) as (client, _settings):
        upload(client, "relativity.txt", PARAGRAPH)
        client.app.state.container.pipeline = SilentPipeline()

        response = client.post("/api/chat/stream", json={"question": "What is relativity?"})

    assert response.status_code == 200
    frames = parse_sse(response.text)
    assert frames[-1] == "[DONE]"
    events = [frame for frame in frames if frame != "[DONE]"]
    assert [event["type"] for event in events] == ["citations", "done"]
    assert events[0]["citations"] == []
    assert events[0]["citations_scope"] == "retrieved"
    done = events[1]
    assert done["incomplete"] is True
    assert done["answer"] == ""
    assert done["message_id"] == ""  # nothing was persisted
    assert done["grounded"] is False


def test_the_no_documents_stream_also_ends_with_one_done_frame(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        body = client.post("/api/chat/stream", json={"question": "Anything there?"}).text

    events = [frame for frame in parse_sse(body) if frame != "[DONE]"]
    assert [event["type"] for event in events].count("done") == 1
    assert events[-1]["type"] == "done"
    assert events[-1]["citations"] == []
    assert events[-1]["citations_scope"] == "cited"
    assert "incomplete" not in events[-1]


# --------------------------------------------------------------------------- #
# regressions: no orphan conversations
# --------------------------------------------------------------------------- #
def test_a_failed_stream_leaves_no_orphan_conversation(tmp_path: Path) -> None:
    """A stream that dies before persisting must not create a conversation.

    The route used to create the conversation before the stream opened, so
    every abandoned or failed stream left a 0-message conversation in
    ``GET /api/conversations`` for ever.
    """

    class ExplodingPipeline:
        def stream_answer(self, *args, **kwargs):
            yield {"type": "citations", "citations": []}
            raise RuntimeError("boom")

    with client_for(tmp_path) as (client, _settings):
        upload(client, "relativity.txt", PARAGRAPH)
        client.app.state.container.pipeline = ExplodingPipeline()

        assert client.post("/api/chat/stream", json={"question": "Hi?"}).status_code == 200

        assert client.get("/api/conversations").json()["conversations"] == []


def test_a_completed_turn_creates_exactly_one_conversation(tmp_path: Path) -> None:
    """The conversation is created by the write that stores the first message."""
    with client_for(tmp_path) as (client, _settings):
        upload(client, "relativity.txt", PARAGRAPH)

        first = client.post("/api/chat/stream", json={"question": "What is relativity?"})
        events = [frame for frame in parse_sse(first.text) if frame != "[DONE]"]
        conversation_id = events[-1]["conversation_id"]
        assert conversation_id

        conversations = client.get("/api/conversations").json()["conversations"]
        assert [row["id"] for row in conversations] == [conversation_id]
        assert conversations[0]["message_count"] == 2

        # A second turn on the same conversation must not create another one.
        client.post(
            "/api/chat/stream",
            json={"question": "And when was it published?", "conversation_id": conversation_id},
        )
        conversations = client.get("/api/conversations").json()["conversations"]
        assert len(conversations) == 1
        assert conversations[0]["message_count"] == 4


def test_the_empty_corpus_refusal_creates_its_conversation_lazily(tmp_path: Path) -> None:
    """No documents: the refusal still gets a conversation, but only when stored."""
    with client_for(tmp_path) as (client, _settings):
        assert client.get("/api/conversations").json()["conversations"] == []

        body = client.post("/api/chat", json={"question": "Anything indexed?"}).json()

        assert body["conversation_id"]
        conversations = client.get("/api/conversations").json()["conversations"]
        assert [row["id"] for row in conversations] == [body["conversation_id"]]
        assert conversations[0]["message_count"] == 2


# --------------------------------------------------------------------------- #
# regressions: citation scope (candidates vs cited)
# --------------------------------------------------------------------------- #
def test_the_stream_labels_candidates_and_the_done_frame_carries_the_cited_list(
    tmp_path: Path,
) -> None:
    """One rule a client can rely on, on every surface that carries citations.

    The ``citations`` frame is emitted before the answer exists, so it can only
    be the *candidates*; it says so. The ``done`` frame is authoritative, so it
    carries the *cited* subset - the same list ``POST /api/chat`` returns and the
    transcript stores.
    """
    with client_for(tmp_path) as (client, _settings):
        upload(client, "relativity.txt", PARAGRAPH * 3)

        body = client.post(
            "/api/chat/stream", json={"question": "What does general relativity describe?"}
        ).text
        events = [frame for frame in parse_sse(body) if frame != "[DONE]"]
        citations_frame, done = events[0], events[-1]

        assert citations_frame["type"] == "citations"
        assert citations_frame["citations_scope"] == "retrieved"
        candidates = [citation["index"] for citation in citations_frame["citations"]]
        assert len(candidates) >= 2

        assert done["type"] == "done"
        assert done["citations_scope"] == "cited"
        cited = [citation["index"] for citation in done["citations"]]
        assert set(cited) <= set(candidates)
        # The offline extractive answer cites a subset of what it was shown.
        assert len(cited) < len(candidates)

        stored = client.get(f"/api/conversations/{done['conversation_id']}").json()
        assert done["citations"] == stored["messages"][1]["citations"]

        http_body = client.post(
            "/api/chat", json={"question": "What does general relativity describe?"}
        ).json()
        assert [c["index"] for c in http_body["citations"]] == cited


# --------------------------------------------------------------------------- #
# regressions: strict request models
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "payload",
    [
        {"question": "hi", "top_k": "5"},
        {"question": "hi", "top_k": "3.0"},
        {"question": "hi", "top_k": True},
        {"question": "hi", "top_k": 2.0},
        {"question": "hi", "include_debug": "yes"},
        {"question": "hi", "include_debug": 1},
        {"question": "hi", "document_ids": ["", ""]},
        {"question": "hi", "document_ids": ["  "]},
        {"question": 5},
        {"question": "hi", "conversation_id": ""},
        {"question": "hi", "conversation_id": 7},
    ],
)
def test_chat_rejects_coerced_request_fields(payload: dict, tmp_path: Path) -> None:
    """A wrong type is a client bug, not something to coerce silently."""
    with client_for(tmp_path) as (client, _settings):
        upload(client, "relativity.txt", PARAGRAPH)

        response = client.post("/api/chat", json=payload)

        assert response.status_code == 422, response.text
        body = response.json()
        assert body["code"] == "validation_error"
        assert body["detail"]


def test_chat_accepts_well_typed_fields(tmp_path: Path) -> None:
    """Strictness must not reject a correct request."""
    with client_for(tmp_path) as (client, _settings):
        document = upload(client, "relativity.txt", PARAGRAPH)

        response = client.post(
            "/api/chat",
            json={
                "question": "What is relativity?",
                "document_ids": [document["id"]],
                "top_k": 5,
                "include_debug": True,
            },
        )

        assert response.status_code == 200, response.text
        assert response.json()["debug"] is not None


@pytest.mark.parametrize(
    ("path", "payload"),
    [
        ("/api/feedback", {"message_id": 5, "rating": "up"}),
        ("/api/feedback", {"message_id": "m", "rating": "up", "comment": 5}),
        ("/api/documents/sample", {"name": 5}),
    ],
)
def test_other_request_models_are_strict_too(path: str, payload: dict, tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        response = client.post(path, json=payload)

        assert response.status_code == 422, response.text
        assert response.json()["code"] == "validation_error"


# --------------------------------------------------------------------------- #
# regressions: conversation history pagination
# --------------------------------------------------------------------------- #
def test_conversation_history_is_paginated(tmp_path: Path) -> None:
    """10,000 messages were 5.6 MB of JSON in one response."""
    with client_for(tmp_path) as (client, _settings):
        store = client.app.state.container.store
        conversation_id = store.create_conversation("Paged")
        ids = [
            store.add_message(
                conversation_id, "user" if index % 2 == 0 else "assistant", f"m{index}"
            )
            for index in range(250)
        ]

        default = client.get(f"/api/conversations/{conversation_id}").json()
        assert default["limit"] == MESSAGE_PAGE_DEFAULT
        assert default["offset"] == 0
        assert default["total_messages"] == 250
        assert default["has_more"] is True
        assert [message["id"] for message in default["messages"]] == ids[:MESSAGE_PAGE_DEFAULT]

        tail = client.get(
            f"/api/conversations/{conversation_id}", params={"limit": 10, "offset": 245}
        ).json()
        assert [message["id"] for message in tail["messages"]] == ids[245:]
        assert tail["has_more"] is False
        assert tail["limit"] == 10
        assert tail["offset"] == 245
        assert tail["total_messages"] == 250

        exact = client.get(
            f"/api/conversations/{conversation_id}", params={"limit": 250, "offset": 0}
        ).json()
        assert len(exact["messages"]) == 250
        assert exact["has_more"] is False


@pytest.mark.parametrize("params", [{"limit": 0}, {"limit": MESSAGE_PAGE_MAX + 1}, {"offset": -1}])
def test_conversation_pagination_is_bounded(params: dict, tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        store = client.app.state.container.store
        conversation_id = store.create_conversation("Paged")
        store.add_message(conversation_id, "user", "only one")

        response = client.get(f"/api/conversations/{conversation_id}", params=params)

        assert response.status_code == 422, response.text
        assert response.json()["code"] == "validation_error"


# --------------------------------------------------------------------------- #
# regressions: status codes are documented, and no mutating redirect
# --------------------------------------------------------------------------- #
#: Every status code each route may return, as documented in docs/API.md.
#: The general codes are asserted separately below: 404 for an unknown path or a
#: trailing slash, 405 for a wrong method, 413 for a JSON body over the cap,
#: 500 for an unhandled error.
DOCUMENTED_STATUS_CODES: dict[tuple[str, str], set[int]] = {
    ("GET", "/api/health"): {200, 503},
    ("GET", "/api/settings"): {200},
    ("PUT", "/api/settings"): {200, 400, 403, 409},
    ("GET", "/api/documents"): {200},
    ("POST", "/api/documents"): {201, 400, 413, 415},
    ("POST", "/api/documents/sample"): {200, 400, 404},
    ("GET", "/api/samples"): {200},
    ("DELETE", "/api/documents/{document_id}"): {200, 404},
    ("POST", "/api/documents/text"): {201, 400, 413, 422},
    ("POST", "/api/documents/url"): {201, 400, 413, 422},
    ("PATCH", "/api/documents/{document_id}"): {200, 404, 413, 422},
    ("GET", "/api/documents/{document_id}/file"): {200, 404},
    ("GET", "/api/search"): {200, 422},
    ("GET", "/api/documents/{document_id}/chunks"): {200, 404, 422},
    ("GET", "/api/documents/{document_id}/suggestions"): {200, 404},
    ("POST", "/api/chat"): {200, 400, 404, 413, 422, 503},
    ("POST", "/api/chat/stream"): {200, 400, 404, 413, 422},
    ("GET", "/api/conversations"): {200},
    ("GET", "/api/conversations/{conversation_id}"): {200, 404, 422},
    ("PATCH", "/api/conversations/{conversation_id}"): {200, 404, 413, 422},
    ("DELETE", "/api/conversations/{conversation_id}"): {200, 404},
    ("POST", "/api/feedback"): {200, 400, 404, 413, 422},
}

#: Enough bytes to trip the JSON body cap in app.main (1 MiB).
_OVERSIZED_JSON = {"question": "x" * (2 * 1024 * 1024)}


def _boom(*_args, **_kwargs):
    raise RuntimeError("disk on fire")


def _write_sample(settings: Settings) -> None:
    (settings.samples_dir / "demo.md").write_text(
        "# Demo\n\nA bundled sample used by the status-code walk.\n", encoding="utf-8"
    )


def _loopback(client: TestClient) -> TestClient:
    """The same app, reached from this machine: ``PUT /api/settings`` needs that."""
    return TestClient(client.app, raise_server_exceptions=False, client=("127.0.0.1", 51515))


def _p_health_ok(client: TestClient, _settings: Settings):
    return client.get("/api/health")


def _p_settings(client: TestClient, _settings: Settings):
    return client.get("/api/settings")


def _p_settings_put(client: TestClient, _settings: Settings):
    return _loopback(client).put("/api/settings", json={"llm_model": "gemini-flash-lite-latest"})


def _p_settings_blank_model(client: TestClient, _settings: Settings):
    return _loopback(client).put("/api/settings", json={"llm_model": " , "})


def _p_settings_remote(client: TestClient, _settings: Settings):
    # The default test peer is "testclient", which is not a loopback address.
    return client.put("/api/settings", json={"offline_mode": True})


def _p_settings_unwritable(client: TestClient, settings: Settings):
    settings.env_path.symlink_to(settings.env_path.with_name("elsewhere.conf"))
    return _loopback(client).put("/api/settings", json={"offline_mode": True})


def _p_health_degraded(client: TestClient, _settings: Settings):
    client.app.state.container.store = SimpleNamespace(ping=lambda: False)
    return client.get("/api/health")


def _p_documents(client: TestClient, _settings: Settings):
    return client.get("/api/documents")


def _p_upload_created(client: TestClient, _settings: Settings):
    return client.post("/api/documents", files={"file": ("a.txt", PARAGRAPH.encode(), "text/plain")})


def _p_upload_empty(client: TestClient, _settings: Settings):
    return client.post("/api/documents", files={"file": ("a.txt", b"", "text/plain")})


def _p_upload_too_large(client: TestClient, settings: Settings):
    return client.post(
        "/api/documents",
        files={"file": ("big.txt", b"x" * (settings.max_upload_bytes + 16), "text/plain")},
    )


def _p_upload_unsupported(client: TestClient, _settings: Settings):
    return client.post(
        "/api/documents", files={"file": ("a.exe", b"MZ", "application/octet-stream")}
    )


def _p_sample_indexed(client: TestClient, settings: Settings):
    _write_sample(settings)
    return client.post("/api/documents/sample", json={"name": "demo"})


def _p_sample_rejected(client: TestClient, _settings: Settings):
    return client.post("/api/documents/sample", json={"name": "../escape"})


def _p_sample_unknown(client: TestClient, _settings: Settings):
    return client.post("/api/documents/sample", json={"name": "no-such-sample"})


def _p_samples(client: TestClient, _settings: Settings):
    return client.get("/api/samples")


def _p_delete_document(client: TestClient, _settings: Settings):
    document = upload(client, "relativity.txt", PARAGRAPH)
    return client.delete(f"/api/documents/{document['id']}")


def _p_delete_unknown(client: TestClient, _settings: Settings):
    return client.delete("/api/documents/missing")


def _p_chat(client: TestClient, _settings: Settings):
    upload(client, "relativity.txt", PARAGRAPH)
    return client.post("/api/chat", json={"question": "What is relativity?"})


def _p_chat_blank(client: TestClient, _settings: Settings):
    return client.post("/api/chat", json={"question": "   "})


def _p_chat_unknown_conversation(client: TestClient, _settings: Settings):
    return client.post("/api/chat", json={"question": "Hi?", "conversation_id": "missing"})


def _p_chat_oversized(client: TestClient, _settings: Settings):
    return client.post("/api/chat", json=_OVERSIZED_JSON)


def _p_chat_invalid(client: TestClient, _settings: Settings):
    return client.post("/api/chat", json={"question": "hi", "top_k": 0})


def _p_chat_unavailable(client: TestClient, _settings: Settings):
    upload(client, "relativity.txt", PARAGRAPH)
    client.app.state.container.store.add_turn = _boom
    return client.post("/api/chat", json={"question": "What is relativity?"})


def _p_stream(client: TestClient, _settings: Settings):
    upload(client, "relativity.txt", PARAGRAPH)
    return client.post("/api/chat/stream", json={"question": "What is relativity?"})


def _p_stream_blank(client: TestClient, _settings: Settings):
    return client.post("/api/chat/stream", json={"question": "  "})


def _p_stream_unknown_conversation(client: TestClient, _settings: Settings):
    return client.post("/api/chat/stream", json={"question": "Hi?", "conversation_id": "missing"})


def _p_stream_oversized(client: TestClient, _settings: Settings):
    return client.post("/api/chat/stream", json=_OVERSIZED_JSON)


def _p_stream_invalid(client: TestClient, _settings: Settings):
    return client.post("/api/chat/stream", json={"question": "hi", "top_k": 99})


def _p_conversations(client: TestClient, _settings: Settings):
    return client.get("/api/conversations")


def _p_conversation(client: TestClient, _settings: Settings):
    upload(client, "relativity.txt", PARAGRAPH)
    conversation_id = client.post(
        "/api/chat", json={"question": "What is relativity?"}
    ).json()["conversation_id"]
    return client.get(f"/api/conversations/{conversation_id}")


def _p_conversation_unknown(client: TestClient, _settings: Settings):
    return client.get("/api/conversations/missing")


def _p_conversation_bad_page(client: TestClient, _settings: Settings):
    return client.get("/api/conversations/missing", params={"limit": 0})


def _p_feedback(client: TestClient, _settings: Settings):
    upload(client, "relativity.txt", PARAGRAPH)
    message_id = client.post(
        "/api/chat", json={"question": "What is relativity?"}
    ).json()["message_id"]
    return client.post("/api/feedback", json={"message_id": message_id, "rating": "up"})


def _p_feedback_oversized(client: TestClient, _settings: Settings):
    return client.post(
        "/api/feedback",
        json={"message_id": "m", "rating": "up", "comment": "x" * (2 * 1024 * 1024)},
    )


def _p_feedback_unavailable(client: TestClient, _settings: Settings):
    client.app.state.container.store.add_feedback = _boom
    return client.post("/api/feedback", json={"message_id": "m", "rating": "up"})


def _p_feedback_unknown_message(client: TestClient, _settings: Settings):
    return client.post("/api/feedback", json={"message_id": "missing", "rating": "up"})


def _p_feedback_invalid(client: TestClient, _settings: Settings):
    return client.post("/api/feedback", json={"message_id": "m", "rating": "sideways"})


def _indexed_document(client: TestClient) -> str:
    upload = client.post("/api/documents", files={"file": ("d.txt", b"A short note about pumps.")})
    return upload.json()["id"]


def _p_text(client: TestClient, _settings: Settings):
    return client.post("/api/documents/text", json={"text": "A note about pumps."})


def _p_text_blank(client: TestClient, _settings: Settings):
    return client.post("/api/documents/text", json={"text": "  "})


def _p_text_oversized(client: TestClient, _settings: Settings):
    return client.post("/api/documents/text", json=_OVERSIZED_JSON)


def _p_text_invalid(client: TestClient, _settings: Settings):
    return client.post("/api/documents/text", json={"text": 5})


def _p_url(client: TestClient, _settings: Settings):
    async def fetched(_url: str, _limit: int) -> FetchedFile:
        return FetchedFile(b"<h1>Pumps</h1><p>They move water.</p>", "pumps.html", "text/html")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("app.api.routes.fetch_url", fetched)
        return client.post("/api/documents/url", json={"url": "https://example.com/pumps"})


def _p_url_private(client: TestClient, _settings: Settings):
    return client.post("/api/documents/url", json={"url": "http://127.0.0.1/"})


def _p_url_oversized(client: TestClient, _settings: Settings):
    return client.post("/api/documents/url", json=_OVERSIZED_JSON)


def _p_url_invalid(client: TestClient, _settings: Settings):
    return client.post("/api/documents/url", json={})


def _p_rename_document(client: TestClient, _settings: Settings):
    return client.patch(f"/api/documents/{_indexed_document(client)}", json={"title": "Pumps"})


def _p_rename_document_unknown(client: TestClient, _settings: Settings):
    return client.patch("/api/documents/missing", json={"title": "Pumps"})


def _p_rename_document_oversized(client: TestClient, _settings: Settings):
    return client.patch("/api/documents/missing", json=_OVERSIZED_JSON)


def _p_rename_document_blank(client: TestClient, _settings: Settings):
    return client.patch("/api/documents/missing", json={"title": " "})


def _p_file(client: TestClient, _settings: Settings):
    return client.get(f"/api/documents/{_indexed_document(client)}/file")


def _p_file_unknown(client: TestClient, _settings: Settings):
    return client.get("/api/documents/missing/file")


def _p_search(client: TestClient, _settings: Settings):
    return client.get("/api/search?q=pumps")


def _p_search_blank(client: TestClient, _settings: Settings):
    return client.get("/api/search?q=%20")


def _p_chunks(client: TestClient, _settings: Settings):
    return client.get(f"/api/documents/{_indexed_document(client)}/chunks")


def _p_chunks_unknown(client: TestClient, _settings: Settings):
    return client.get("/api/documents/missing/chunks")


def _p_chunks_bad_page(client: TestClient, _settings: Settings):
    return client.get("/api/documents/missing/chunks?limit=101")


def _p_suggestions(client: TestClient, _settings: Settings):
    return client.get(f"/api/documents/{_indexed_document(client)}/suggestions")


def _p_suggestions_unknown(client: TestClient, _settings: Settings):
    return client.get("/api/documents/missing/suggestions")


def _p_rename(client: TestClient, _settings: Settings):
    conversation = client.post("/api/chat", json={"question": "hi"}).json()["conversation_id"]
    return client.patch(f"/api/conversations/{conversation}", json={"title": "Pumps"})


def _p_rename_unknown(client: TestClient, _settings: Settings):
    return client.patch("/api/conversations/missing", json={"title": "Pumps"})


def _p_rename_oversized(client: TestClient, _settings: Settings):
    return client.patch("/api/conversations/missing", json=_OVERSIZED_JSON)


def _p_rename_blank(client: TestClient, _settings: Settings):
    return client.patch("/api/conversations/missing", json={"title": "  "})


def _p_delete_conversation(client: TestClient, _settings: Settings):
    conversation = client.post("/api/chat", json={"question": "hi"}).json()["conversation_id"]
    return client.delete(f"/api/conversations/{conversation}")


def _p_delete_conversation_unknown(client: TestClient, _settings: Settings):
    return client.delete("/api/conversations/missing")


#: One reachable request per documented (route, status) pair.
STATUS_CODE_PROBES: list[tuple[tuple[str, str], int, object]] = [
    (("GET", "/api/health"), 200, _p_health_ok),
    (("GET", "/api/health"), 503, _p_health_degraded),
    (("GET", "/api/settings"), 200, _p_settings),
    (("PUT", "/api/settings"), 200, _p_settings_put),
    (("PUT", "/api/settings"), 400, _p_settings_blank_model),
    (("PUT", "/api/settings"), 403, _p_settings_remote),
    (("PUT", "/api/settings"), 409, _p_settings_unwritable),
    (("GET", "/api/documents"), 200, _p_documents),
    (("POST", "/api/documents"), 201, _p_upload_created),
    (("POST", "/api/documents"), 400, _p_upload_empty),
    (("POST", "/api/documents"), 413, _p_upload_too_large),
    (("POST", "/api/documents"), 415, _p_upload_unsupported),
    (("POST", "/api/documents/sample"), 200, _p_sample_indexed),
    (("POST", "/api/documents/sample"), 400, _p_sample_rejected),
    (("POST", "/api/documents/sample"), 404, _p_sample_unknown),
    (("GET", "/api/samples"), 200, _p_samples),
    (("DELETE", "/api/documents/{document_id}"), 200, _p_delete_document),
    (("DELETE", "/api/documents/{document_id}"), 404, _p_delete_unknown),
    (("POST", "/api/chat"), 200, _p_chat),
    (("POST", "/api/chat"), 400, _p_chat_blank),
    (("POST", "/api/chat"), 404, _p_chat_unknown_conversation),
    (("POST", "/api/chat"), 413, _p_chat_oversized),
    (("POST", "/api/chat"), 422, _p_chat_invalid),
    (("POST", "/api/chat"), 503, _p_chat_unavailable),
    (("POST", "/api/chat/stream"), 200, _p_stream),
    (("POST", "/api/chat/stream"), 400, _p_stream_blank),
    (("POST", "/api/chat/stream"), 404, _p_stream_unknown_conversation),
    (("POST", "/api/chat/stream"), 413, _p_stream_oversized),
    (("POST", "/api/chat/stream"), 422, _p_stream_invalid),
    (("GET", "/api/conversations"), 200, _p_conversations),
    (("GET", "/api/conversations/{conversation_id}"), 200, _p_conversation),
    (("GET", "/api/conversations/{conversation_id}"), 404, _p_conversation_unknown),
    (("GET", "/api/conversations/{conversation_id}"), 422, _p_conversation_bad_page),
    (("POST", "/api/documents/text"), 201, _p_text),
    (("POST", "/api/documents/text"), 400, _p_text_blank),
    (("POST", "/api/documents/text"), 413, _p_text_oversized),
    (("POST", "/api/documents/text"), 422, _p_text_invalid),
    (("POST", "/api/documents/url"), 201, _p_url),
    (("POST", "/api/documents/url"), 400, _p_url_private),
    (("POST", "/api/documents/url"), 413, _p_url_oversized),
    (("POST", "/api/documents/url"), 422, _p_url_invalid),
    (("PATCH", "/api/documents/{document_id}"), 200, _p_rename_document),
    (("PATCH", "/api/documents/{document_id}"), 404, _p_rename_document_unknown),
    (("PATCH", "/api/documents/{document_id}"), 413, _p_rename_document_oversized),
    (("PATCH", "/api/documents/{document_id}"), 422, _p_rename_document_blank),
    (("GET", "/api/documents/{document_id}/file"), 200, _p_file),
    (("GET", "/api/documents/{document_id}/file"), 404, _p_file_unknown),
    (("GET", "/api/search"), 200, _p_search),
    (("GET", "/api/search"), 422, _p_search_blank),
    (("GET", "/api/documents/{document_id}/chunks"), 200, _p_chunks),
    (("GET", "/api/documents/{document_id}/chunks"), 404, _p_chunks_unknown),
    (("GET", "/api/documents/{document_id}/chunks"), 422, _p_chunks_bad_page),
    (("GET", "/api/documents/{document_id}/suggestions"), 200, _p_suggestions),
    (("GET", "/api/documents/{document_id}/suggestions"), 404, _p_suggestions_unknown),
    (("PATCH", "/api/conversations/{conversation_id}"), 200, _p_rename),
    (("PATCH", "/api/conversations/{conversation_id}"), 404, _p_rename_unknown),
    (("PATCH", "/api/conversations/{conversation_id}"), 413, _p_rename_oversized),
    (("PATCH", "/api/conversations/{conversation_id}"), 422, _p_rename_blank),
    (("DELETE", "/api/conversations/{conversation_id}"), 200, _p_delete_conversation),
    (("DELETE", "/api/conversations/{conversation_id}"), 404, _p_delete_conversation_unknown),
    (("POST", "/api/feedback"), 200, _p_feedback),
    (("POST", "/api/feedback"), 400, _p_feedback_unavailable),
    (("POST", "/api/feedback"), 413, _p_feedback_oversized),
    (("POST", "/api/feedback"), 404, _p_feedback_unknown_message),
    (("POST", "/api/feedback"), 422, _p_feedback_invalid),
]


def test_every_documented_status_code_is_reachable(tmp_path: Path) -> None:
    """Each documented code is produced by a real request, and none is invented."""
    reached: dict[tuple[str, str], set[int]] = {}
    for index, (key, expected, probe) in enumerate(STATUS_CODE_PROBES):
        with client_for(tmp_path / f"probe-{index}") as (client, settings):
            response = probe(client, settings)
        assert response.status_code == expected, (
            f"{key[0]} {key[1]} via {probe.__name__}: expected {expected}, "
            f"got {response.status_code}: {response.text[:200]}"
        )
        assert expected in DOCUMENTED_STATUS_CODES[key], (
            f"{key[0]} {key[1]} emits {expected}, which docs/API.md does not document"
        )
        reached.setdefault(key, set()).add(expected)

    for key, documented in DOCUMENTED_STATUS_CODES.items():
        missing = documented - reached.get(key, set())
        assert not missing, f"{key[0]} {key[1]} documents {sorted(missing)} but nothing reaches it"


def test_every_api_route_is_in_the_documented_code_table(tmp_path: Path) -> None:
    """A new route cannot appear without a documented set of status codes."""
    from fastapi.routing import APIRoute

    with client_for(tmp_path) as (client, _settings):
        routes = {
            (method, route.path)
            for route in client.app.routes
            if isinstance(route, APIRoute)
            and route.path.startswith("/api")
            and route.include_in_schema
            for method in route.methods - {"HEAD"}
        }

    assert routes == set(DOCUMENTED_STATUS_CODES)


def test_health_reports_a_sick_store_with_the_health_body(tmp_path: Path) -> None:
    """The documented exception to the {detail, code} envelope."""
    with client_for(tmp_path) as (client, _settings):
        client.app.state.container.store = SimpleNamespace(ping=lambda: False)

        response = client.get("/api/health")

        assert response.status_code == 503
        body = response.json()
        assert body["status"] == "degraded"
        assert body["db"] == "error"
        assert "detail" not in body


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/api/health"),
        ("GET", "/api/documents"),
        ("POST", "/api/documents"),
        ("POST", "/api/documents/sample"),
        ("GET", "/api/samples"),
        ("DELETE", "/api/documents"),
        ("POST", "/api/chat"),
        ("POST", "/api/chat/stream"),
        ("GET", "/api/conversations"),
        ("GET", "/api/conversations/x"),
        ("POST", "/api/feedback"),
    ],
)
def test_a_trailing_slash_is_a_404_not_a_redirect(
    method: str, path: str, tmp_path: Path
) -> None:
    """``DELETE /api/documents/`` used to answer 307 to ``/api/documents``.

    A redirect on a mutating method is re-sent by every client and proxy, and it
    lands on a path the caller never asked for. The API answers 404 instead.
    """
    with client_for(tmp_path) as (client, _settings):
        response = client.request(method, path + "/", follow_redirects=False)

        assert response.status_code == 404, (method, path, response.status_code)
        assert response.json()["code"] == "not_found"


def test_the_api_root_with_a_trailing_slash_is_not_redirected(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        response = client.get("/api/", follow_redirects=False)

        assert response.status_code == 404
        assert response.json()["code"] == "not_found"


def test_a_wrong_method_is_405_with_the_envelope(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        response = client.put("/api/chat", json={"question": "hi"})

        assert response.status_code == 405
        body = response.json()
        assert body["code"] == "method_not_allowed"
        assert body["detail"]


def test_an_unhandled_error_is_a_500_with_the_envelope(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        client.app.state.container.store.list_documents = _boom

        response = client.get("/api/documents")

        assert response.status_code == 500
        body = response.json()
        assert body["code"] == "internal_error"
        assert "disk on fire" not in response.text
