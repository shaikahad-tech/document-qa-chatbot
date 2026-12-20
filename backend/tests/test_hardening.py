"""Hardening tests: the embedding-backend contract, and the documented exposure.

Two groups.

**``embeddings.py`` (in scope, fixed here)**

1. A *refused* batch request now falls back to per-text calls. Before, only a
   batch with the wrong *number* of embeddings did; a 4xx on
   ``:batchEmbedContents`` failed the whole ingestion even though
   ``:embedContent`` works one text at a time.
2. ``FallbackEmbedder`` no longer switches the vector space mid-index. Equal
   ``dim`` on both sides keeps the vector *lengths* equal, which is not the
   same as making the vectors comparable: a hashing vector and a Gemini vector
   of the same length have no meaningful cosine. The wrapper now refuses
   (``EmbeddingError``) instead of quietly scoring noise against a real index.

**``GET /api/conversations`` (out of scope: routes.py / store.py)**

The last test pins the behaviour the security audit calls finding #1: the app
is documented as a single-user local tool, and nothing in the code enforces
even that -- every conversation, with its title (the first 60 characters of
someone's first question), is listed to any caller. The test is deliberately
strict: when owner scoping is added it must fail, and be rewritten to assert
the scoping instead.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

import pytest
from app.config import Settings
from app.main import create_app
from app.rag.embeddings import (
    EmbeddingError,
    FallbackEmbedder,
    GeminiEmbedder,
    HashingEmbedder,
)
from fastapi.testclient import TestClient


# --------------------------------------------------------------------------- #
# fakes for the Gemini transport
# --------------------------------------------------------------------------- #
class _FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None) -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.text = json.dumps(self._payload)

    def json(self) -> dict:
        return self._payload


class _FakeClient:
    """Stands in for ``httpx.Client``: records every request, answers by route."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[tuple[str, dict]] = []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append((url, json or {}))
        return self._handler(url, json or {})

    def close(self) -> None:
        return None

    def kinds(self) -> list[str]:
        return [
            "batch" if url.endswith(":batchEmbedContents") else "single" for url, _ in self.calls
        ]


def _ok(values: list[float]) -> _FakeResponse:
    return _FakeResponse(200, {"embedding": {"values": values}})


def _batch_ok(count: int, values: list[float]) -> _FakeResponse:
    return _FakeResponse(200, {"embeddings": [{"values": values} for _ in range(count)]})


# --------------------------------------------------------------------------- #
# 1. a refused batch falls back to per-text requests
# --------------------------------------------------------------------------- #
def test_a_refused_batch_falls_back_to_per_text_requests() -> None:
    """A 4xx on the batch endpoint must not fail the ingestion."""

    def refused(url: str, body: dict) -> _FakeResponse:
        if url.endswith(":batchEmbedContents"):
            return _FakeResponse(400, {"error": {"message": "request contains too many inputs"}})
        return _ok([3.0, 4.0])

    client = _FakeClient(refused)
    embedder = GeminiEmbedder(api_key="k", dim=2, batch_size=2, max_attempts=1, client=client)

    vectors = embedder.embed_documents(["alpha", "beta"])

    assert client.kinds() == ["batch", "single", "single"]
    assert len(vectors) == 2
    assert vectors[0] == pytest.approx([0.6, 0.8], abs=1e-6)
    assert vectors[1] == pytest.approx([0.6, 0.8], abs=1e-6)

    # A rate-limited batch is *not* fanned out: the same texts would be refused
    # N more times and the caller only gets a slower failure.
    def limited(url: str, body: dict) -> _FakeResponse:
        return _FakeResponse(429, {"error": {"message": "quota"}})

    limited_client = _FakeClient(limited)
    limited_embedder = GeminiEmbedder(
        api_key="k", dim=2, batch_size=2, max_attempts=1, client=limited_client
    )
    with pytest.raises(EmbeddingError) as excinfo:
        limited_embedder.embed_documents(["alpha", "beta"])
    assert excinfo.value.status == 429
    assert limited_client.kinds() == ["batch"]


# --------------------------------------------------------------------------- #
# 2. embedders name the vector space they produce
# --------------------------------------------------------------------------- #
def test_every_embedder_names_its_vector_space() -> None:
    hashing = HashingEmbedder(dim=8)
    gemini = GeminiEmbedder(api_key="k", model="gemini-embedding-001", dim=8)

    assert hashing.space == "hashing:8:3,4"
    assert gemini.space == "gemini:gemini-embedding-001:8"
    # same length, different spaces: exactly the trap the wrapper has to catch
    assert hashing.dim == gemini.dim
    assert hashing.space != gemini.space

    wrapper = FallbackEmbedder(primary=gemini, dim=8)
    assert wrapper.space == gemini.space
    assert wrapper.primary_space == gemini.space
    assert wrapper.space_changed is False


# --------------------------------------------------------------------------- #
# 3. no mid-index vector-space switch
# --------------------------------------------------------------------------- #
class _FlakyEmbedder:
    """A primary that works until ``healthy`` is cleared."""

    name = "flaky"
    model = "flaky-1"
    space = "flaky:4"

    def __init__(self, dim: int = 4) -> None:
        self.dim = dim
        self.healthy = True

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not self.healthy:
            raise EmbeddingError("provider down")
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        if not self.healthy:
            raise EmbeddingError("provider down")
        return [1.0, 0.0, 0.0, 0.0]


def test_fallback_embedder_refuses_to_switch_the_vector_space_mid_index() -> None:
    # (a) degrading before any document vector exists is a plain availability
    #     fallback: the index will only ever contain the fallback's space.
    fresh = _FlakyEmbedder()
    fresh.healthy = False
    wrapper = FallbackEmbedder(primary=fresh, fallback=HashingEmbedder(dim=4), dim=4)
    documents = wrapper.embed_documents(["alpha beta", "gamma delta"])

    assert wrapper.degraded is True
    assert wrapper.space_changed is False
    assert wrapper.space == wrapper._fallback_space
    assert [len(vector) for vector in documents] == [4, 4]
    assert len(wrapper.embed_query("alpha beta")) == 4

    # (b) degrading *after* the corpus was embedded in the primary space must
    #     not hand out vectors from the fallback's space.
    stale = _FlakyEmbedder()
    stale_wrapper = FallbackEmbedder(primary=stale, fallback=HashingEmbedder(dim=4), dim=4)
    embedded = stale_wrapper.embed_documents(["alpha beta", "gamma delta"])
    assert embedded == [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]

    stale.healthy = False
    with pytest.raises(EmbeddingError) as excinfo:
        stale_wrapper.embed_query("alpha beta")

    assert "vector space changed mid-index" in str(excinfo.value)
    assert stale_wrapper.degraded is True
    assert stale_wrapper.space_changed is True

    # ...and it stays refused, rather than answering from the wrong space once
    with pytest.raises(EmbeddingError):
        stale_wrapper.embed_query("alpha beta")
    with pytest.raises(EmbeddingError):
        stale_wrapper.embed_documents(["a new document"])


# --------------------------------------------------------------------------- #
# the documented exposure: no owner on a conversation
# --------------------------------------------------------------------------- #
def _settings(tmp_path: Path) -> Settings:
    settings = Settings(
        gemini_api_key=None,
        offline_mode=True,
        db_path=tmp_path / "db" / "docqa.sqlite3",
        upload_dir=tmp_path / "uploads",
        samples_dir=tmp_path / "samples",
        min_score=0.0,
    )
    settings.ensure_dirs()
    return settings


@contextlib.contextmanager
def _client(settings: Settings):
    application = create_app(settings=settings)
    with TestClient(application, raise_server_exceptions=False) as client:
        yield client, application


def test_conversations_are_readable_by_every_caller(tmp_path: Path) -> None:
    """KNOWN EXPOSURE (security audit, finding #1) -- pinned, not endorsed.

    The app is documented as a single-user local tool, so this is the intended
    behaviour *today*: ``GET /api/conversations`` lists every conversation and
    its title (the first 60 characters of the first question) to any caller,
    and ``GET /api/conversations/{id}`` returns the whole transcript. There is
    no session, no cookie and no owner column, so "single user" is an
    assumption about the deployment, not a property of the code.

    When owner scoping is added -- ``conversations.owner`` written from a
    signed session cookie, ``list_conversations(owner=...)`` filtered by
    ``WHERE owner = ?`` -- this test must fail, and be rewritten to assert that
    a second session sees nothing.
    """
    settings = _settings(tmp_path)
    question = "What does the handbook say about data retention?"

    with _client(settings) as (first_session, _app):
        body = first_session.post("/api/chat", json={"question": question}).json()
        conversation_id = body["conversation_id"]
        assert conversation_id

    with _client(settings) as (second_session, application):
        listing = second_session.get("/api/conversations")

        assert listing.status_code == 200
        conversations = listing.json()["conversations"]
        assert [item["id"] for item in conversations] == [conversation_id]
        assert conversations[0]["title"] == question[:60]

        transcript = second_session.get(f"/api/conversations/{conversation_id}")
        assert transcript.status_code == 200
        assert transcript.json()["messages"]

        # Nothing declares a security scheme for these routes: the exposure is
        # structural, not a missing header check on one endpoint.
        openapi = application.openapi()
        for path in ("/api/conversations", "/api/conversations/{conversation_id}"):
            assert not openapi["paths"][path]["get"].get("security")
