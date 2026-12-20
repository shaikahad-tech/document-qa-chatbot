"""Tests for health, the SPA entrypoint, static assets and error envelopes."""

from __future__ import annotations

import contextlib
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

# Make ``backend/`` importable without relying on a conftest.py.
BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app import main as main_module
from app.config import Settings
from app.main import create_app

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
        assert body["llm_model"] == settings.llm_model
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
