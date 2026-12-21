"""The settings endpoints: the only code here that writes a secret to disk.

Every test drives real HTTP through the real app. The provider is a stub
``httpx`` transport on ``app.state.gemini_http_client``, so nothing in this file
can reach Google, and ``env_path`` always points inside ``tmp_path``, so nothing
in this file can touch the repository's own ``.env``.
"""

from __future__ import annotations

import logging
import os
import stat
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import Settings
from app.main import create_app
from app.rag.generator import ExtractiveGenerator, GeminiGenerator
from app.services import settings as settings_service

KEY = "AIzaSyTEST-not-a-real-key-bz-CY"
HINT = "bz-CY"

ENV_TEMPLATE = """\
# Copy to .env and fill in. NEVER commit .env.

# Google AI Studio key
GEMINI_API_KEY=
LLM_MODEL=gemini-flash-lite-latest,gemini-3.1-flash-lite

# Which index searches your documents.
EMBEDDINGS=local
TOP_K=5
OFFLINE_MODE=false
"""

MODEL_LIST = {
    "models": [
        {
            "name": "models/gemini-flash-lite-latest",
            "supportedGenerationMethods": ["generateContent", "countTokens"],
        },
        {"name": "models/gemini-3-pro", "supportedGenerationMethods": ["generateContent"]},
        {"name": "models/gemini-embedding-001", "supportedGenerationMethods": ["embedContent"]},
    ]
}


# --------------------------------------------------------------------------- #
# harness
# --------------------------------------------------------------------------- #
def make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = dict(
        offline_mode=False,
        gemini_api_key=None,
        db_path=tmp_path / "docqa.sqlite3",
        upload_dir=tmp_path / "uploads",
        samples_dir=tmp_path / "samples",
        env_path=tmp_path / ".env",
        min_score=0.0,
        request_timeout=5.0,
    )
    defaults.update(overrides)
    settings = Settings(**defaults)
    settings.ensure_dirs()
    return settings


class Provider:
    """Stub Google. Records the requests it saw; never leaves the process."""

    def __init__(self, status: int = 200, payload: Any = None) -> None:
        self.status = status
        self.payload = MODEL_LIST if payload is None else payload
        self.requests: list[httpx.Request] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.status >= 300:
            return httpx.Response(self.status, json={"error": {"message": "nope"}})
        return httpx.Response(self.status, json=self.payload)

    @property
    def keys_seen(self) -> list[str]:
        return [request.headers.get("x-goog-api-key", "") for request in self.requests]

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handle))


def build(tmp_path: Path, provider: Provider | None = None, *, template: bool = True, **overrides):
    """``(TestClient from 127.0.0.1, settings)``. Caller closes the client."""
    settings = make_settings(tmp_path, **overrides)
    if template:
        (tmp_path / ".env.example").write_text(ENV_TEMPLATE, encoding="utf-8")
    app = create_app(settings=settings)
    app.state.gemini_http_client = (provider or Provider()).client()
    client = TestClient(app, raise_server_exceptions=False, client=("127.0.0.1", 51234))
    return client, settings


@pytest.fixture
def local(tmp_path: Path):
    """A loopback client, its settings and a stub provider that accepts the key."""
    provider = Provider()
    client, settings = build(tmp_path, provider)
    with client:
        yield client, settings, provider


@pytest.fixture(autouse=True)
def _no_cached_models():
    """The model cache is process-wide; no test may inherit another's."""
    settings_service.forget_models()
    yield
    settings_service.forget_models()


def env_text(settings: Settings) -> str:
    return settings.env_path.read_text(encoding="utf-8")


def env_value(settings: Settings, name: str) -> str | None:
    for line in env_text(settings).splitlines():
        if line.startswith(f"{name}="):
            return line.split("=", 1)[1]
    return None


# --------------------------------------------------------------------------- #
# GET
# --------------------------------------------------------------------------- #
def test_get_reports_the_frozen_shape_with_no_key(local) -> None:
    client, _settings, provider = local

    body = client.get("/api/settings").json()

    assert body == {
        "gemini_key_set": False,
        "gemini_key_hint": "",
        "offline_mode": False,
        "llm_model": client.app.state.container.settings.llm_model,
        "embeddings": "local",
        "models": [],
        "writable": True,
        "needs_restart": False,
    }
    # No key, so nothing to ask Google about.
    assert provider.requests == []


def test_get_lists_the_models_the_configured_key_can_use(tmp_path: Path) -> None:
    provider = Provider()
    client, _settings = build(
        tmp_path, provider, gemini_api_key=KEY, llm_model="gemini-3-pro"
    )
    with client:
        body = client.get("/api/settings").json()
        again = client.get("/api/settings").json()

    assert body["gemini_key_set"] is True
    assert body["gemini_key_hint"] == HINT
    assert body["models"] == [
        {"name": "gemini-flash-lite-latest", "selected": False},
        {"name": "gemini-3-pro", "selected": True},
    ]
    assert again["models"] == body["models"]
    # Cached: the second GET did not ask again.
    assert len(provider.requests) == 1


def test_a_model_that_answers_in_sound_or_pixels_is_never_offered(tmp_path: Path) -> None:
    """Google lists these under generateContent, but they cannot answer a question."""
    payload = {
        "models": [
            {"name": f"models/{name}", "supportedGenerationMethods": ["generateContent"]}
            for name in (
                "gemini-3-flash",
                "lyria-4",
                "gemini-3.8-flash-tts",
                "gemini-3.1-flash-image",
                "nano-banana-pro-preview",
                "gemini-transcribe-1",
                "gemini-2.5-computer-use-preview-10-2025",
            )
        ]
    }
    client, _settings = build(
        tmp_path, Provider(payload=payload), gemini_api_key=KEY, llm_model="gemini-3-flash"
    )
    with client:
        body = client.get("/api/settings").json()

    assert [option["name"] for option in body["models"]] == ["gemini-3-flash"]


def test_a_model_the_user_already_chose_stays_on_the_list(tmp_path: Path) -> None:
    """Google no longer offers it, but it is still their setting, so it still shows."""
    client, _settings = build(
        tmp_path, Provider(), gemini_api_key=KEY, llm_model="gemini-3-pro,retired-model"
    )
    with client:
        body = client.get("/api/settings").json()

    assert body["models"][-1] == {"name": "retired-model", "selected": True}
    assert [option["name"] for option in body["models"]].count("gemini-3-pro") == 1


def test_get_stays_silent_about_the_key_when_google_is_unreachable(tmp_path: Path) -> None:
    client, _settings = build(tmp_path, Provider(status=503), gemini_api_key=KEY)
    with client:
        body = client.get("/api/settings").json()

    assert (body["models"], body["gemini_key_set"]) == ([], True)


def test_get_does_not_call_google_in_offline_mode(tmp_path: Path) -> None:
    provider = Provider()
    client, _settings = build(tmp_path, provider, gemini_api_key=KEY, offline_mode=True)
    with client:
        assert client.get("/api/settings").json()["models"] == []

    assert provider.requests == []


# --------------------------------------------------------------------------- #
# PUT: the happy path
# --------------------------------------------------------------------------- #
def test_put_checks_the_key_then_saves_and_applies_it(local) -> None:
    client, settings, provider = local
    assert isinstance(client.app.state.container.generator, ExtractiveGenerator)

    response = client.put("/api/settings", json={"gemini_api_key": KEY})

    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["gemini_key_set"], body["gemini_key_hint"]) == (True, HINT)
    assert body["needs_restart"] is False
    # Google's two, then the configured fallbacks it does not list, which are
    # still this app's setting and so still belong in the picker.
    assert [model["name"] for model in body["models"]][:2] == [
        "gemini-flash-lite-latest",
        "gemini-3-pro",
    ]
    assert "gemini-3-pro" not in client.app.state.container.settings.llm_model
    # Checked against Google exactly once, with the key in a header.
    assert provider.keys_seen == [KEY]
    assert KEY not in str(provider.requests[0].url)
    # Written to .env and applied to the running process.
    assert env_value(settings, "GEMINI_API_KEY") == KEY
    container = client.app.state.container
    assert isinstance(container.generator, GeminiGenerator)
    assert container.settings.gemini_api_key == KEY
    # And the health probe tells the truth straight away.
    assert client.get("/api/health").json()["gemini_enabled"] is True


def test_the_saved_env_file_keeps_every_other_line_and_is_owner_only(local) -> None:
    client, settings, _provider = local

    client.put("/api/settings", json={"gemini_api_key": KEY, "llm_model": " a , b ,, a "})

    lines = env_text(settings).splitlines()
    assert lines[0] == "# Copy to .env and fill in. NEVER commit .env."
    assert lines[3] == f"GEMINI_API_KEY={KEY}"
    assert lines[4] == "LLM_MODEL=a,b"
    assert "TOP_K=5" in lines and "# Which index searches your documents." in lines
    mode = stat.S_IMODE(settings.env_path.stat().st_mode)
    assert mode == 0o600, oct(mode)
    assert not settings.env_path.parent.joinpath(".env.tmp").exists()
    assert [name for name in os.listdir(settings.env_path.parent) if ".tmp" in name] == []


def test_a_key_pasted_with_spaces_and_quotes_is_cleaned_up(local) -> None:
    client, settings, provider = local

    body = client.put("/api/settings", json={"gemini_api_key": f'  "{KEY}" \n'}).json()

    assert provider.keys_seen == [KEY]
    assert body["gemini_key_hint"] == HINT
    assert env_value(settings, "GEMINI_API_KEY") == KEY
    assert client.app.state.container.settings.gemini_api_key == KEY


def test_switching_the_index_reuses_the_open_database_and_the_reindex_path(
    local, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _settings, _provider = local
    client.post("/api/documents/text", json={"text": "The pump makes 1200 litres a day. " * 5})
    container = client.app.state.container
    store, calls = container.store, []

    import app.services.reindex as reindex_module

    original = reindex_module.align_vector_space
    monkeypatch.setattr(
        reindex_module,
        "align_vector_space",
        lambda target, embedder: (calls.append(target), original(target, embedder))[1],
    )

    assert client.put("/api/settings", json={"embeddings": "gemini"}).status_code == 200

    # One re-alignment, through services/reindex, on the database already open.
    assert calls == [store]
    assert client.app.state.container.store is store
    assert client.app.state.container.settings.embeddings == "gemini"
    assert client.get("/api/documents").json()["total_chunks"] >= 1


def test_clearing_the_key_leaves_the_app_answering_offline(local) -> None:
    client, settings, _provider = local
    client.put("/api/settings", json={"gemini_api_key": KEY})
    client.post("/api/documents/text", json={"text": "The carbon filter lasts 90 days. " * 4})

    body = client.put("/api/settings", json={"gemini_api_key": ""}).json()

    assert (body["gemini_key_set"], body["gemini_key_hint"], body["models"]) == (False, "", [])
    assert env_value(settings, "GEMINI_API_KEY") == ""
    assert isinstance(client.app.state.container.generator, ExtractiveGenerator)
    assert client.get("/api/health").json()["gemini_enabled"] is False
    answer = client.post("/api/chat", json={"question": "How long does the carbon filter last?"})
    assert answer.status_code == 200
    assert "90 days" in answer.json()["answer"]


def test_turning_offline_mode_on_and_off_is_applied_at_once(local) -> None:
    client, settings, _provider = local
    client.put("/api/settings", json={"gemini_api_key": KEY})

    assert client.put("/api/settings", json={"offline_mode": True}).json()["offline_mode"] is True
    assert env_value(settings, "OFFLINE_MODE") == "true"
    assert client.get("/api/health").json()["gemini_enabled"] is False

    assert client.put("/api/settings", json={"offline_mode": False}).json()["offline_mode"] is False
    assert env_value(settings, "OFFLINE_MODE") == "false"
    assert client.get("/api/health").json()["gemini_enabled"] is True


def test_an_empty_change_touches_nothing(local) -> None:
    client, settings, provider = local
    client.put("/api/settings", json={"gemini_api_key": KEY})
    before = settings.env_path.read_bytes()
    container = client.app.state.container

    response = client.put("/api/settings", json={})

    assert response.status_code == 200
    assert settings.env_path.read_bytes() == before
    assert client.app.state.container.generator is container.generator
    assert len(provider.requests) == 1


def test_setting_the_same_values_again_does_not_rebuild(local) -> None:
    client, _settings, _provider = local
    client.put("/api/settings", json={"gemini_api_key": KEY})
    generator = client.app.state.container.generator

    client.put("/api/settings", json={"gemini_api_key": KEY})

    assert client.app.state.container.generator is generator


def test_a_replaced_generator_is_not_closed_while_a_request_may_hold_it(local) -> None:
    client, _settings, _provider = local
    closed: list[str] = []
    client.app.state.container.generator.close = lambda: closed.append("generator")

    client.put("/api/settings", json={"gemini_api_key": KEY})

    # Closed later, from a timer, never inside the request that replaced it.
    assert closed == []


# --------------------------------------------------------------------------- #
# PUT: refusals
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("peer", [("203.0.113.9", 4242), None])
def test_a_write_from_anywhere_but_this_machine_is_refused(tmp_path: Path, peer) -> None:
    provider = Provider()
    settings = make_settings(tmp_path)
    app = create_app(settings=settings)
    app.state.gemini_http_client = provider.client()
    kwargs = {"client": peer} if peer else {}
    with TestClient(app, raise_server_exceptions=False, **kwargs) as client:
        response = client.put("/api/settings", json={"gemini_api_key": KEY})

        assert response.status_code == 403
        assert response.json()["code"] == "forbidden"
        assert "machine the server runs on" in response.json()["detail"]
        # Nothing was checked, written or applied.
        assert provider.requests == []
        assert not settings.env_path.exists()
        assert client.app.state.container.settings.gemini_api_key is None
        # Reading is still allowed: the body carries no secret.
        assert client.get("/api/settings").status_code == 200


def test_a_forwarded_header_cannot_fake_a_local_peer(tmp_path: Path) -> None:
    client, _settings = build(tmp_path)
    client = TestClient(client.app, raise_server_exceptions=False, client=("198.51.100.4", 9))
    with client:
        response = client.put(
            "/api/settings",
            json={"gemini_api_key": KEY},
            headers={"X-Forwarded-For": "127.0.0.1", "X-Real-IP": "127.0.0.1"},
        )

    assert response.status_code == 403


def test_ipv6_loopback_is_this_machine(tmp_path: Path) -> None:
    client, _settings = build(tmp_path)
    for host in ("::1", "::ffff:127.0.0.1"):
        with TestClient(client.app, raise_server_exceptions=False, client=(host, 7)) as peer:
            assert peer.put("/api/settings", json={}).status_code == 200, host


def test_a_key_google_rejects_changes_nothing(tmp_path: Path) -> None:
    provider = Provider(status=403)
    client, settings = build(tmp_path, provider)
    with client:
        response = client.put("/api/settings", json={"gemini_api_key": KEY})

        assert response.status_code == 400
        detail = response.json()["detail"]
        assert "did not accept that API key" in detail
        assert "aistudio.google.com" in detail
        assert not settings.env_path.exists()
        assert client.app.state.container.settings.gemini_api_key is None
        assert isinstance(client.app.state.container.generator, ExtractiveGenerator)


@pytest.mark.parametrize(
    ("status", "payload", "expected"),
    [
        (429, None, "over its quota"),
        (500, None, "could not check that API key"),
        (200, {"models": []}, "no models that can answer"),
        (200, {"models": [{"name": "models/x", "supportedGenerationMethods": ["embedContent"]}]},
         "no models that can answer"),
    ],
)
def test_every_rejection_is_explained_in_plain_words(
    tmp_path: Path, status: int, payload: Any, expected: str
) -> None:
    client, settings = build(tmp_path, Provider(status=status, payload=payload))
    with client:
        response = client.put("/api/settings", json={"gemini_api_key": KEY})

    assert response.status_code == 400
    assert expected in response.json()["detail"]
    assert not settings.env_path.exists()


def test_a_provider_that_cannot_be_reached_is_not_a_crash(tmp_path: Path) -> None:
    def explode(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError(f"no route to host while sending key {KEY}")

    settings = make_settings(tmp_path)
    app = create_app(settings=settings)
    app.state.gemini_http_client = httpx.Client(transport=httpx.MockTransport(explode))
    with TestClient(app, raise_server_exceptions=False, client=("127.0.0.1", 1)) as client:
        response = client.put("/api/settings", json={"gemini_api_key": KEY})

    assert response.status_code == 400
    assert "Could not reach Google" in response.json()["detail"]
    # The transport put the key in its own message; it must not come back out.
    assert KEY not in response.text


def test_an_unwritable_env_file_is_a_409_and_shows_in_get(tmp_path: Path) -> None:
    locked = tmp_path / "locked"
    locked.mkdir()
    provider = Provider()
    client, settings = build(
        tmp_path, provider, template=False, env_path=locked / ".env"
    )
    locked.chmod(0o500)
    try:
        with client:
            response = client.put("/api/settings", json={"gemini_api_key": KEY})

            assert response.status_code == 409
            assert response.json()["code"] == "conflict"
            assert "cannot be written" in response.json()["detail"]
            assert client.get("/api/settings").json()["writable"] is False
            assert not settings.env_path.exists()
            assert client.app.state.container.settings.gemini_api_key is None
    finally:
        locked.chmod(0o700)


def test_a_symlinked_env_file_is_never_followed(tmp_path: Path) -> None:
    target = tmp_path / "somewhere-else.conf"
    target.write_text("KEEP=me\n", encoding="utf-8")
    link = tmp_path / "link.env"
    link.symlink_to(target)
    client, _settings = build(tmp_path, env_path=link)
    with client:
        response = client.put("/api/settings", json={"gemini_api_key": KEY})

        assert response.status_code == 409
        assert client.get("/api/settings").json()["writable"] is False
    assert target.read_text(encoding="utf-8") == "KEEP=me\n"


def test_a_model_list_that_names_nothing_is_a_400(local) -> None:
    client, settings, _provider = local

    response = client.put("/api/settings", json={"llm_model": " , ,"})

    assert response.status_code == 400
    assert "Name at least one model" in response.json()["detail"]
    assert not settings.env_path.exists()


@pytest.mark.parametrize(
    "body",
    [
        {"embeddings": "sqlite"},
        {"offline_mode": "yes"},
        {"gemini_api_key": 42},
        {"gemini_api_key": "x" * 401},
        {"surprise": True},
    ],
)
def test_a_body_the_contract_does_not_allow_is_a_422(local, body: dict) -> None:
    client, settings, _provider = local

    response = client.put("/api/settings", json=body)

    assert response.status_code == 422, response.text
    assert response.json()["code"] == "validation_error"
    assert not settings.env_path.exists()


# --------------------------------------------------------------------------- #
# the key never leaves the process
# --------------------------------------------------------------------------- #
def test_no_response_log_line_or_schema_ever_carries_the_key(
    local, caplog: pytest.LogCaptureFixture
) -> None:
    client, settings, _provider = local
    with caplog.at_level(logging.DEBUG):
        put = client.put("/api/settings", json={"gemini_api_key": KEY})
        get = client.get("/api/settings")
        health = client.get("/api/health")
        rejected = client.put("/api/settings", json={"gemini_api_key": "x" * 401})
        chat = client.post("/api/chat", json={"question": "what is this?"})

    for response in (put, get, health, rejected, chat):
        assert KEY not in response.text, response.url
        assert KEY[:-5] not in response.text
    assert HINT in get.text  # the hint, and only the hint
    for record in caplog.records:
        assert KEY not in record.getMessage()
        assert KEY not in str(record.args or ())
    schema = client.app.openapi()
    assert KEY not in str(schema)
    assert "gemini_api_key" not in str(schema["components"]["schemas"]["SettingsResponse"])
    # The .env file is the one and only place it is written.
    assert env_value(settings, "GEMINI_API_KEY") == KEY


def test_the_key_is_not_in_the_exception_text_of_a_failed_apply(
    local, monkeypatch: pytest.MonkeyPatch
) -> None:
    client, _settings, _provider = local

    def boom(_container: Any, _settings: Any) -> bool:
        raise RuntimeError(f"rebuild failed with key {KEY}")

    monkeypatch.setattr(settings_service, "apply_runtime_settings", boom)
    monkeypatch.setattr("app.api.routes.settings_service.apply_runtime_settings", boom)

    response = client.put("/api/settings", json={"gemini_api_key": KEY})

    assert response.status_code == 500
    assert KEY not in response.text
    assert response.json() == {"detail": "Internal server error.", "code": "internal_error"}


# --------------------------------------------------------------------------- #
# the .env writer on its own
# --------------------------------------------------------------------------- #
def test_write_env_creates_the_file_from_the_example_when_it_is_missing(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    (tmp_path / ".env.example").write_text(ENV_TEMPLATE, encoding="utf-8")

    settings_service.write_env(path, {"GEMINI_API_KEY": KEY})

    assert f"GEMINI_API_KEY={KEY}" in path.read_text(encoding="utf-8")
    assert "# Which index searches your documents." in path.read_text(encoding="utf-8")


def test_write_env_appends_a_setting_the_file_does_not_have_yet(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text("# head\nTOP_K=5\n", encoding="utf-8")

    settings_service.write_env(path, {"EMBEDDINGS": "gemini"})

    assert path.read_text(encoding="utf-8") == "# head\nTOP_K=5\n\nEMBEDDINGS=gemini\n"


def test_write_env_rewrites_an_exported_or_indented_line_in_place(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text("export GEMINI_API_KEY=old\n#GEMINI_API_KEY=commented\n", encoding="utf-8")

    settings_service.write_env(path, {"GEMINI_API_KEY": KEY})

    assert path.read_text(encoding="utf-8") == (
        f"export GEMINI_API_KEY={KEY}\n#GEMINI_API_KEY=commented\n"
    )


def test_write_env_quotes_a_value_that_would_not_survive_a_bare_line(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text("TITLE=\n", encoding="utf-8")

    settings_service.write_env(path, {"TITLE": 'a b"c'})

    assert path.read_text(encoding="utf-8") == 'TITLE="a b\\"c"\n'


def test_key_hint_shows_five_characters_and_nothing_else() -> None:
    assert settings_service.key_hint(KEY) == HINT
    assert settings_service.key_hint("  'abc'  ") == "abc"
    assert settings_service.key_hint(None) == ""
    assert settings_service.key_hint("   ") == ""
