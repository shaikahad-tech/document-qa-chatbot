"""HTTP-level tests for chat, streaming, conversations and feedback."""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

# Make ``backend/`` importable without relying on a conftest.py.
BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import Settings
from app.main import create_app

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

        assert response.status_code == 422
        assert response.json()["code"] == "validation_error"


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
        assert events[0]["type"] == "token"
        assert "could not find" in events[0]["text"].lower()
        assert events[-1]["type"] == "done"
        assert events[-1]["grounded"] is False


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
    """A broken generator must still close the stream with an error + [DONE]."""

    class ExplodingPipeline:
        def stream_answer(self, *args, **kwargs):
            yield {"type": "citations", "citations": []}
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
        assert events[-1]["type"] == "error"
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

        def create_conversation(self, title="New conversation"):
            return "fake-conversation"

        def get_conversation(self, conversation_id):
            return {"id": conversation_id, "title": "Fake", "messages": []}

        def add_message(self, conversation_id, role, content, citations=None):
            return f"fake-{role}-message"

    app.state.container = SimpleNamespace(
        settings=settings,
        store=FakeStore(),
        embedder=SimpleNamespace(name="fake-embedder"),
        retriever=SimpleNamespace(last_debug=lambda: {}),
        generator=SimpleNamespace(model="fake-model"),
        pipeline=SimpleNamespace(),
        ingestor=SimpleNamespace(),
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
