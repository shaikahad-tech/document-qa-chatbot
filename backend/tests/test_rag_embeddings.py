"""Unit tests for the embedding backends. No network: httpx.MockTransport only."""

from __future__ import annotations

import json
import math
from typing import Any

import httpx
import numpy as np
import pytest
from app.config import Settings
from app.rag import embeddings as embeddings_module
from app.rag.embeddings import (
    EmbeddingError,
    FallbackEmbedder,
    GeminiEmbedder,
    HashingEmbedder,
    get_embedder,
)


def _norm(vector: list[float]) -> float:
    return float(np.linalg.norm(np.asarray(vector, dtype=np.float32)))


def _mock_client(handler: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _ok(values: list[float]) -> httpx.Response:
    return httpx.Response(200, json={"embedding": {"values": values}})


def _batch_ok(count: int, values: list[float]) -> httpx.Response:
    return httpx.Response(200, json={"embeddings": [{"values": values}] * count})


# --------------------------------------------------------------------------- #
# HashingEmbedder
# --------------------------------------------------------------------------- #
def test_hashing_embedder_is_deterministic() -> None:
    embedder = HashingEmbedder(dim=64)
    first = embedder.embed_query("Relativity describes gravity as curvature.")
    second = embedder.embed_query("Relativity describes gravity as curvature.")
    assert first == second
    assert first == HashingEmbedder(dim=64).embed_query(
        "Relativity describes gravity as curvature."
    )


def test_hashing_embedder_dim_and_normalisation() -> None:
    embedder = HashingEmbedder(dim=128)
    vector = embedder.embed_query("spacetime curvature and light")
    assert len(vector) == 128
    assert _norm(vector) == pytest.approx(1.0, abs=1e-5)
    assert all(isinstance(value, float) for value in vector)


def test_hashing_embedder_batch_matches_single() -> None:
    embedder = HashingEmbedder(dim=32)
    texts = ["alpha beta", "gamma delta"]
    batched = embedder.embed_documents(texts)
    assert len(batched) == 2
    assert batched[0] == embedder.embed_query("alpha beta")
    assert embedder.embed_documents([]) == []


def test_hashing_embedder_empty_text_is_zero_vector() -> None:
    embedder = HashingEmbedder(dim=16)
    vector = embedder.embed_query("")
    assert vector == [0.0] * 16
    assert _norm(vector) == 0.0


def test_hashing_embedder_ranks_similar_text_higher() -> None:
    embedder = HashingEmbedder(dim=512)
    query = embedder.embed_query("photosynthesis light energy chloroplast")
    close = embedder.embed_query("chloroplast photosynthesis converts light energy")
    far = embedder.embed_query("quarterly revenue and stock buybacks")

    close_score = float(np.dot(query, close))
    far_score = float(np.dot(query, far))
    assert close_score > far_score


def test_hashing_embedder_rejects_bad_dim() -> None:
    with pytest.raises(ValueError):
        HashingEmbedder(dim=0)


# --------------------------------------------------------------------------- #
# GeminiEmbedder
# --------------------------------------------------------------------------- #
def test_gemini_embedder_posts_expected_body(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode())
        captured["key"] = request.headers.get("x-goog-api-key")
        return _ok([3.0, 4.0])

    embedder = GeminiEmbedder(
        api_key="test-key",
        model="gemini-embedding-001",
        dim=2,
        client=_mock_client(handler),
    )
    vector = embedder.embed_query("hello world")

    assert captured["url"].endswith("/models/gemini-embedding-001:embedContent")
    assert captured["body"]["model"] == "models/gemini-embedding-001"
    assert captured["body"]["content"]["parts"][0]["text"] == "hello world"
    assert captured["body"]["outputDimensionality"] == 2
    assert captured["key"] == "test-key"
    # [3, 4] normalised
    assert vector[0] == pytest.approx(0.6, abs=1e-6)
    assert vector[1] == pytest.approx(0.8, abs=1e-6)


def test_gemini_embedder_truncates_and_pads_to_dim() -> None:
    def truncating(request: httpx.Request) -> httpx.Response:
        return _ok([1.0, 0.0, 9.0, 9.0])

    def padding(request: httpx.Request) -> httpx.Response:
        return _ok([1.0, 0.0])

    truncated = GeminiEmbedder(api_key="k", dim=2, client=_mock_client(truncating))
    padded = GeminiEmbedder(api_key="k", dim=4, client=_mock_client(padding))

    assert len(truncated.embed_query("x")) == 2
    assert truncated.embed_query("x") == pytest.approx([1.0, 0.0], abs=1e-6)
    assert len(padded.embed_query("x")) == 4
    assert padded.embed_query("x") == pytest.approx([1.0, 0.0, 0.0, 0.0], abs=1e-6)


def test_gemini_embedder_uses_one_request_per_batch() -> None:
    """A batch of N texts must cost one HTTP call, not N."""
    calls: list[tuple[str, list[str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        if "requests" in body:
            texts = [item["content"]["parts"][0]["text"] for item in body["requests"]]
            calls.append(("batch", texts))
            return _batch_ok(len(texts), [1.0, 0.0])
        calls.append(("single", [body["content"]["parts"][0]["text"]]))
        return _ok([1.0, 0.0])

    embedder = GeminiEmbedder(
        api_key="k", dim=2, batch_size=2, client=_mock_client(handler)
    )
    vectors = embedder.embed_documents(["a", "b", "c"])

    assert calls == [("batch", ["a", "b"]), ("single", ["c"])]
    assert len(vectors) == 3


def test_gemini_embedder_falls_back_to_per_text_on_a_short_batch() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        if "requests" in body:
            return _batch_ok(1, [1.0, 0.0])  # one embedding for two texts
        calls.append(body["content"]["parts"][0]["text"])
        return _ok([1.0, 0.0])

    embedder = GeminiEmbedder(
        api_key="k", dim=2, batch_size=2, client=_mock_client(handler)
    )
    vectors = embedder.embed_documents(["a", "b"])

    assert calls == ["a", "b"]
    assert len(vectors) == 2


def test_gemini_embedder_retries_on_429(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embeddings_module.time, "sleep", lambda _seconds: None)
    statuses = [429, 200]

    def handler(request: httpx.Request) -> httpx.Response:
        status = statuses.pop(0)
        if status == 200:
            return _ok([1.0, 0.0])
        return httpx.Response(status, json={"error": {"message": "rate limited"}})

    embedder = GeminiEmbedder(api_key="k", dim=2, client=_mock_client(handler))
    vector = embedder.embed_query("retry me")

    assert vector == pytest.approx([1.0, 0.0], abs=1e-6)
    assert statuses == []  # both responses consumed


def test_gemini_embedder_retries_on_5xx(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embeddings_module.time, "sleep", lambda _seconds: None)
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) < 3:
            return httpx.Response(503, json={"error": {"message": "unavailable"}})
        return _ok([1.0, 1.0])

    embedder = GeminiEmbedder(api_key="k", dim=2, client=_mock_client(handler))
    vector = embedder.embed_query("eventually")

    assert len(attempts) == 3
    assert _norm(vector) == pytest.approx(1.0, abs=1e-6)


def test_gemini_embedder_gives_up_after_three_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(embeddings_module.time, "sleep", lambda _seconds: None)
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        return httpx.Response(500, json={"error": {"message": "boom"}})

    embedder = GeminiEmbedder(api_key="k", dim=2, client=_mock_client(handler))
    with pytest.raises(EmbeddingError):
        embedder.embed_query("doomed")

    assert len(attempts) == 3


def test_gemini_embedder_does_not_retry_on_400(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(embeddings_module.time, "sleep", lambda _seconds: None)
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        return httpx.Response(400, json={"error": {"message": "bad request"}})

    embedder = GeminiEmbedder(api_key="k", dim=2, client=_mock_client(handler))
    with pytest.raises(EmbeddingError):
        embedder.embed_query("nope")

    assert len(attempts) == 1


def test_gemini_embedder_requires_api_key() -> None:
    with pytest.raises(EmbeddingError):
        GeminiEmbedder(api_key="", dim=8)


# --------------------------------------------------------------------------- #
# FallbackEmbedder
# --------------------------------------------------------------------------- #
class _ExplodingEmbedder:
    name = "exploding"
    model = "exploding-1"

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim
        self.calls = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        raise EmbeddingError("provider down")

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        raise EmbeddingError("provider down")


class _WorkingEmbedder:
    name = "working"
    model = "working-1"

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0] + [0.0] * (self.dim - 1) for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0] + [0.0] * (self.dim - 1)


def test_fallback_embedder_switches_permanently() -> None:
    primary = _ExplodingEmbedder(dim=32)
    wrapper = FallbackEmbedder(primary=primary, dim=32)

    first = wrapper.embed_query("hello")
    assert wrapper.degraded is True
    assert len(first) == 32
    assert _norm(first) == pytest.approx(1.0, abs=1e-5)
    assert "fallback" in wrapper.name

    calls_after_first_failure = primary.calls
    second = wrapper.embed_query("hello")
    assert second == first
    # the broken primary is never called again
    assert primary.calls == calls_after_first_failure


def test_fallback_embedder_keeps_identical_dim() -> None:
    wrapper = FallbackEmbedder(primary=_ExplodingEmbedder(dim=48), dim=48)
    documents = wrapper.embed_documents(["alpha beta", "gamma"])
    assert [len(vector) for vector in documents] == [48, 48]
    assert wrapper.dim == 48


def test_fallback_embedder_uses_primary_when_healthy() -> None:
    wrapper = FallbackEmbedder(primary=_WorkingEmbedder(dim=8), dim=8)
    vector = wrapper.embed_query("hello")
    assert vector == [1.0] + [0.0] * 7
    assert wrapper.degraded is False
    assert wrapper.name == "working"


def test_fallback_embedder_handles_empty_batch() -> None:
    wrapper = FallbackEmbedder(primary=_WorkingEmbedder(dim=8), dim=8)
    assert wrapper.embed_documents([]) == []


def test_fallback_embedder_rejects_dim_mismatch() -> None:
    with pytest.raises(ValueError):
        FallbackEmbedder(
            primary=_WorkingEmbedder(dim=8),
            fallback=HashingEmbedder(dim=4),
            dim=8,
        )


# --------------------------------------------------------------------------- #
# factory
# --------------------------------------------------------------------------- #
def test_get_embedder_returns_hashing_when_offline() -> None:
    settings = Settings(gemini_api_key=None, embed_dim=32)
    embedder = get_embedder(settings)
    assert isinstance(embedder, HashingEmbedder)
    assert embedder.dim == 32


def test_get_embedder_wraps_gemini_when_enabled() -> None:
    settings = Settings(gemini_api_key="test-key", embed_dim=64, embeddings="gemini")
    embedder = get_embedder(settings)
    assert isinstance(embedder, FallbackEmbedder)
    assert embedder.dim == 64
    assert embedder.degraded is False


def test_get_embedder_ignores_key_in_offline_mode() -> None:
    settings = Settings(gemini_api_key="test-key", offline_mode=True, embed_dim=16)
    assert isinstance(get_embedder(settings), HashingEmbedder)


def test_vectors_are_unit_length_for_hashing_dim_768() -> None:
    embedder = HashingEmbedder(dim=768)
    vector = embedder.embed_query("The quick brown fox jumps over the lazy dog.")
    assert len(vector) == 768
    assert math.isclose(_norm(vector), 1.0, abs_tol=1e-5)
