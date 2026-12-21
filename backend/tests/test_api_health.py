"""Tests for health, the SPA entrypoint, static assets and error envelopes."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import sqlite3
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

from app import main as main_module
from app.config import Settings
from app.main import create_app

#: How long a cached health count may lag a write made by another process.
HEALTH_TTL_ALLOWANCE = 5.0
from app.services.container import Container, build_container

PARAGRAPH = (
    "Relativity is a theory of space and time published by Albert Einstein. "
    "The speed of light in a vacuum is constant for every observer. "
    "General relativity describes gravity as the curvature of spacetime. "
)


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


# --------------------------------------------------------------------------- #
# /api/health
# --------------------------------------------------------------------------- #
def test_health_reports_ok(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, settings):
        response = client.get("/api/health")

        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["db"] == "ok"
        assert body["version"]
        assert body["documents"] == 0
        assert body["chunks"] == 0
        assert body["gemini_enabled"] is False  # offline mode, no key
        assert body["llm_model"] == "extractive"  # the engine that answers, offline
        assert body["embed_model"] == settings.embed_model
        assert body["embedder"]


def test_health_counts_documents_and_chunks(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        uploaded = client.post(
            "/api/documents",
            files={"file": ("relativity.txt", PARAGRAPH.encode(), "text/plain")},
        ).json()

        body = client.get("/api/health").json()

        assert body["documents"] == 1
        assert body["chunks"] == uploaded["chunk_count"]
        assert body["chunks"] >= 1


def test_health_degrades_when_the_store_fails(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    app = create_app(settings=settings)

    class BrokenStore:
        def list_documents(self):
            raise RuntimeError("disk on fire")

        def count_chunks(self):
            raise RuntimeError("disk on fire")

    app.state.container = SimpleNamespace(
        settings=settings,
        store=BrokenStore(),
        embedder=SimpleNamespace(name="fake"),
        retriever=SimpleNamespace(),
        generator=SimpleNamespace(),
        pipeline=SimpleNamespace(),
        ingestor=SimpleNamespace(),
        health_counts=lambda: (0, 0),
    )

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/api/health")

        # A dead store is not a healthy service: orchestration keys on the code.
        assert response.status_code == 503
        body = response.json()
        assert body["status"] == "degraded"
        assert body["db"] == "error"
        assert "disk on fire" not in response.text


# --------------------------------------------------------------------------- #
# frontend entrypoint + static mount
# --------------------------------------------------------------------------- #
def test_root_serves_index_html_when_present(tmp_path: Path, monkeypatch) -> None:
    frontend = tmp_path / "frontend"
    frontend.mkdir()
    (frontend / "index.html").write_text("<html><body>hello</body></html>", encoding="utf-8")
    monkeypatch.setattr(main_module, "FRONTEND_DIR", frontend)

    with client_for(tmp_path) as (client, _settings):
        response = client.get("/")

        assert response.status_code == 200
        assert "hello" in response.text
        assert response.headers["content-type"].startswith("text/html")

        static = client.get("/static/index.html")
        assert static.status_code == 200
        assert "hello" in static.text


def test_root_returns_friendly_503_without_index(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(main_module, "FRONTEND_DIR", tmp_path / "missing-frontend")

    with client_for(tmp_path) as (client, _settings):
        response = client.get("/")

        assert response.status_code == 503
        assert "text/html" in response.headers["content-type"]
        assert "/api/health" in response.text
        assert "Traceback" not in response.text


# --------------------------------------------------------------------------- #
# error envelopes & middleware
# --------------------------------------------------------------------------- #
def test_validation_errors_use_the_error_response_model(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        response = client.post("/api/chat", json={"question": "ok", "top_k": 99})

        assert response.status_code == 422
        body = response.json()
        assert set(body) == {"detail", "code"}
        assert body["code"] == "validation_error"


def test_unexpected_errors_do_not_leak_stack_traces(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        def explode(*args, **kwargs):
            raise RuntimeError("secret internal detail")

        client.app.state.container.ingestor.ingest_bytes = explode

        response = client.post(
            "/api/documents",
            files={"file": ("ok.txt", PARAGRAPH.encode(), "text/plain")},
        )

        assert response.status_code == 500
        body = response.json()
        assert body["code"] == "internal_error"
        assert "secret internal detail" not in response.text
        assert "Traceback" not in response.text


def test_request_id_and_timing_are_logged(tmp_path: Path, caplog) -> None:
    with client_for(tmp_path) as (client, _settings):
        with caplog.at_level(logging.INFO):
            response = client.get("/api/health", headers={"X-Request-ID": "trace-me"})

        assert response.status_code == 200
        assert response.headers["x-request-id"] == "trace-me"

    messages = [record.getMessage() for record in caplog.records]
    assert any("/api/health" in message and "ms" in message for message in messages), messages


def test_cors_preflight_allows_dev_origin(tmp_path: Path) -> None:
    with client_for(tmp_path) as (client, _settings):
        response = client.options(
            "/api/chat",
            headers={
                "Origin": "http://localhost:8000",
                "Access-Control-Request-Method": "POST",
            },
        )

        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == "http://localhost:8000"


def test_create_app_is_independent_per_settings(tmp_path: Path) -> None:
    """No global mutable state: two apps keep separate stores."""
    with client_for(tmp_path / "a") as (client_a, _sa):
        (tmp_path / "a").mkdir(parents=True, exist_ok=True)
        client_a.post(
            "/api/documents",
            files={"file": ("one.txt", PARAGRAPH.encode(), "text/plain")},
        )
        assert client_a.get("/api/health").json()["documents"] == 1

    (tmp_path / "b").mkdir(parents=True, exist_ok=True)
    with client_for(tmp_path / "b") as (client_b, _sb):
        assert client_b.get("/api/health").json()["documents"] == 0


# --------------------------------------------------------------------------- #
# container ownership: dispose what it owns (audit #14)
# --------------------------------------------------------------------------- #
def _closer(name: str, closed: list[str]):
    """A stand-in for a resource that records its own ``close()``."""

    class Closing:
        def close(self) -> None:
            closed.append(name)

    return Closing()


def _closing_store(closed: list[str]):
    """A store stand-in: enough of the API for the health probe, plus ``close``."""

    class ClosingStore:
        def ping(self) -> bool:
            return True

        def list_documents(self) -> list[dict]:
            return []

        def count_chunks(self) -> int:
            return 0

        def close(self) -> None:
            closed.append("store")

        def health_counts(self) -> tuple[int, int]:
            return (0, 0)

    return ClosingStore()


def _container_over(tmp_path: Path, store, **overrides) -> Container:
    """A real ``Container`` around a fake store, for the unit-level probes."""
    fields = dict(
        settings=make_settings(tmp_path),
        store=store,
        embedder=SimpleNamespace(name="fake"),
        retriever=SimpleNamespace(),
        generator=SimpleNamespace(),
        pipeline=SimpleNamespace(),
        ingestor=SimpleNamespace(),
    )
    fields.update(overrides)
    return Container(**fields)


def test_container_close_releases_the_store_and_provider_clients(tmp_path: Path) -> None:
    closed: list[str] = []
    container = _container_over(
        tmp_path,
        _closer("store", closed),
        embedder=_closer("embedder", closed),
        generator=_closer("generator", closed),
    )

    container.close()

    # The store, the embedder client and the generator client are all owned.
    assert closed == ["store", "embedder", "generator"]
    container.close()  # idempotent: a second shutdown must not raise or re-close
    assert closed == ["store", "embedder", "generator"]


def test_an_injected_container_is_disposed_on_shutdown(tmp_path: Path) -> None:
    """Injection transfers ownership: shutdown closes what it was handed."""
    settings = make_settings(tmp_path)
    app = create_app(settings=settings)
    closed: list[str] = []
    app.state.container = SimpleNamespace(
        settings=settings,
        store=_closing_store(closed),
        embedder=SimpleNamespace(name="fake"),
        retriever=SimpleNamespace(),
        generator=SimpleNamespace(),
        pipeline=SimpleNamespace(),
        ingestor=SimpleNamespace(),
        health_counts=lambda: (0, 0),
    )

    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.get("/api/health").status_code == 200
        assert app.state.container is not None
        assert closed == []

    assert closed == ["store"]
    assert app.state.container is None


def test_the_container_it_built_is_disposed_on_shutdown(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    app = create_app(settings=settings)

    with TestClient(app):
        store = app.state.container.store
        assert store.count_chunks() == 0

    with pytest.raises(sqlite3.ProgrammingError):
        store.count_chunks()


# --------------------------------------------------------------------------- #
# health is cheap: cached counts behind a lock (audit #4)
# --------------------------------------------------------------------------- #
class CountingStore:
    """Records every call, so a cached probe is visible as a missing call."""

    def __init__(self, delay: float = 0.0) -> None:
        self.calls: list[str] = []
        self.delay = delay

    def list_documents(self) -> list[dict]:
        self.calls.append("list_documents")
        time.sleep(self.delay)
        return [{"id": "a"}, {"id": "b"}]

    def count_chunks(self) -> int:
        self.calls.append("count_chunks")
        return 42

    def search(self, *args, **kwargs):  # pragma: no cover - must never be called
        raise AssertionError("the health probe must not search the corpus")

    def _corpus(self):  # pragma: no cover - must never be called
        raise AssertionError("the health probe must not rebuild the corpus index")


def test_health_counts_are_cached_for_a_moment(tmp_path: Path) -> None:
    store = CountingStore()
    container = _container_over(tmp_path, store)

    assert container.health_counts() == (2, 42)
    assert container.health_counts() == (2, 42)
    assert store.calls == ["list_documents", "count_chunks"]  # one scan, two probes

    container._health_ttl = 0.0  # the window has passed
    assert container.health_counts() == (2, 42)
    assert store.calls == ["list_documents", "count_chunks", "list_documents", "count_chunks"]


def test_health_counts_are_single_flight(tmp_path: Path) -> None:
    """A burst of probes costs one scan, and they all read the same numbers."""
    store = CountingStore(delay=0.05)
    container = _container_over(tmp_path, store)
    results: list[tuple[int, int]] = []

    threads = [
        threading.Thread(target=lambda: results.append(container.health_counts()))
        for _ in range(8)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert store.calls == ["list_documents", "count_chunks"]
    assert results == [(2, 42)] * 8


def test_health_counts_report_a_dead_store(tmp_path: Path) -> None:
    """The probe's job is to see a sick store, so failures must not be swallowed."""

    class BrokenStore:
        def list_documents(self):
            raise RuntimeError("disk on fire")

        def count_chunks(self):
            raise RuntimeError("disk on fire")

    container = _container_over(tmp_path, BrokenStore())

    with pytest.raises(RuntimeError, match="disk on fire"):
        container.health_counts()


# --------------------------------------------------------------------------- #
# startup: no import-time disk writes, clear failure (audit #15, #6)
# --------------------------------------------------------------------------- #
def test_create_app_does_not_touch_the_filesystem(tmp_path: Path) -> None:
    """Building the app must not create directories; startup does, and says why."""
    blocked = tmp_path / "blocked"
    blocked.write_text("a file where a directory is expected", encoding="utf-8")
    settings = Settings(
        offline_mode=True,
        db_path=blocked / "db" / "docqa.sqlite3",
        upload_dir=blocked / "uploads",
        samples_dir=blocked / "samples",
    )

    app = create_app(settings=settings)  # no disk writes, no exception

    assert not (blocked / "db").exists()
    with pytest.raises(RuntimeError) as excinfo, TestClient(app):
        pass  # pragma: no cover - startup fails first

    message = str(excinfo.value)
    assert "cannot create the application data directories" in message
    assert f"DB_PATH={settings.db_path}" in message
    assert "Not a directory" in message


def test_a_container_that_cannot_be_built_fails_fast(tmp_path: Path, monkeypatch, caplog) -> None:
    """Contract: no degraded mode. A half-built app refuses to start, loudly."""
    settings = make_settings(tmp_path)

    def explode(_settings):
        raise RuntimeError("simulated container build failure")

    monkeypatch.setattr(main_module, "build_container", explode)
    app = create_app(settings=settings)

    with (
        caplog.at_level(logging.CRITICAL),
        pytest.raises(RuntimeError, match="simulated container build failure"),
        TestClient(app),
    ):
        pass  # pragma: no cover - startup fails first

    assert app.state.container is None  # nothing half-built is left behind
    assert any(
        "refusing to start" in record.getMessage() and record.levelno >= logging.CRITICAL
        for record in caplog.records
    ), [record.getMessage() for record in caplog.records]


# --------------------------------------------------------------------------- #
# two apps, one database (audit: shared-db verification)
# --------------------------------------------------------------------------- #
def test_two_apps_share_one_database_and_keep_the_corpus_cache_fresh(
    tmp_path: Path,
) -> None:
    settings = make_settings(tmp_path)
    app_a = create_app(settings=settings)
    app_b = create_app(settings=settings)

    with TestClient(app_a) as client_a, TestClient(app_b) as client_b:
        uploaded = client_a.post(
            "/api/documents",
            files={"file": ("relativity.txt", PARAGRAPH.encode(), "text/plain")},
        ).json()

        # B started before the upload and must see it (each instance has its own
        # store and its own corpus index, keyed on the shared generation counter).
        health = client_b.get("/api/health").json()
        assert health["documents"] == 1
        assert health["chunks"] == uploaded["chunk_count"]

        grounded = client_b.post(
            "/api/chat", json={"question": "What is the speed of light?"}
        ).json()
        assert grounded["grounded"] is True
        assert grounded["citations"]

        # ... and must not answer from a stale index once A deletes the document.
        assert client_a.delete(f"/api/documents/{uploaded['id']}").status_code == 200
        # B's health counts are cached for a moment and only B's own writes
        # invalidate them, so a cross-process delete becomes visible within the
        # TTL rather than instantly. The corpus itself is fresh immediately --
        # that is what the answer below proves.
        deadline = time.monotonic() + HEALTH_TTL_ALLOWANCE
        while time.monotonic() < deadline:
            if client_b.get("/api/health").json()["chunks"] == 0:
                break
            time.sleep(0.05)
        assert client_b.get("/api/health").json()["chunks"] == 0
        after = client_b.post(
            "/api/chat", json={"question": "What is the speed of light?"}
        ).json()
        assert after["citations"] == []
        assert after["refused"] is True


# --------------------------------------------------------------------------- #
# a disconnect is observable (audit #18)
# --------------------------------------------------------------------------- #
def test_a_client_disconnect_is_logged(caplog) -> None:
    """uvicorn cancels the response task on disconnect; that is what we log."""
    sent: list[dict] = []

    async def cancelled_app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"data: {}\n\n"})
        raise asyncio.CancelledError

    async def receive() -> dict:  # pragma: no cover - never called
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        sent.append(message)

    middleware = main_module.RequestContextMiddleware(cancelled_app)
    scope = {"type": "http", "method": "POST", "path": "/api/chat/stream",
             "headers": [], "state": {}}

    with caplog.at_level(logging.INFO), pytest.raises(asyncio.CancelledError):
        asyncio.run(middleware(scope, receive, send))

    assert sent  # the frames that did reach the client were counted
    disconnect_logs = [
        record.getMessage()
        for record in caplog.records
        if "disconnected" in record.getMessage()
    ]
    assert disconnect_logs, [record.getMessage() for record in caplog.records]
    assert "/api/chat/stream" in disconnect_logs[0]
    assert "response bytes sent" in disconnect_logs[0]


def test_a_completed_request_is_not_logged_as_a_disconnect(caplog) -> None:
    async def healthy_app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    async def receive() -> dict:  # pragma: no cover - never called
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict) -> None:
        return None

    middleware = main_module.RequestContextMiddleware(healthy_app)
    scope = {"type": "http", "method": "GET", "path": "/api/health", "headers": [],
             "state": {}}

    with caplog.at_level(logging.INFO):
        asyncio.run(middleware(scope, receive, send))

    assert not [
        record for record in caplog.records if "disconnected" in record.getMessage()
    ]


# --------------------------------------------------------------------------- #
# ingest runs off the event loop (audit #9)
# --------------------------------------------------------------------------- #
def _bulk_text(target_bytes: int) -> bytes:
    sentence = (
        "The Aurora-7 water purification unit produces up to 1200 litres of potable "
        "water each day and stores it in a 400 litre stainless-steel tank. "
    )
    block = sentence * 6 + "\n\n"
    return (block * max(1, target_bytes // len(block.encode()))).encode()


def _max_loop_lag(work, interval: float = 0.005) -> float:
    """Largest stretch the event loop could not run while ``work`` executed."""

    async def run() -> list[float]:
        samples: list[float] = []
        stop = asyncio.Event()

        async def monitor() -> None:
            while not stop.is_set():
                started = time.perf_counter()
                await asyncio.sleep(interval)
                samples.append(max(0.0, (time.perf_counter() - started - interval) * 1000))

        task = asyncio.create_task(monitor())
        await asyncio.sleep(0.02)
        await asyncio.get_running_loop().run_in_executor(None, work)
        await asyncio.sleep(0.02)
        stop.set()
        await task
        return samples

    return max(asyncio.run(run()), default=0.0)


def test_ingest_does_not_stall_the_event_loop(tmp_path: Path) -> None:
    """Chunking and embedding must not hold the GIL the loop needs (audit #9)."""
    settings = make_settings(
        tmp_path,
        max_upload_mb=5,
        max_chunks_per_document=20000,
        chunk_size_words=220,
        chunk_overlap_words=40,
    )
    container = build_container(settings)
    try:
        assert container.pool is not None, "ingest must run in a worker process"
        data = _bulk_text(1_500_000)

        lag = _max_loop_lag(lambda: container.ingestor.ingest_bytes(data, "bulk.txt"))

        assert lag < 50.0, f"the event loop stalled for {lag:.0f} ms while indexing"
        assert container.store.count_chunks() > 0
    finally:
        container.close()
