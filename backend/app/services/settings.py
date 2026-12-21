"""Owner-editable runtime settings: check a key, persist it, apply it live.

This is the only code in the project that writes a secret to disk from an HTTP
request, so it keeps four promises.

**The key never leaves the process.** It is written to ``.env`` and handed to
the provider clients; nothing else. No response body, log line, error message
or OpenAPI example carries it. Callers that need to show the operator *which*
key is configured get :func:`key_hint` -- its last five characters. Every
message this module raises is passed through :func:`_scrub` first, so a key
that leaks into a third-party exception string still does not reach a client.

**A rejected key changes nothing.** :func:`list_models` asks Google once, with
the key in a header (never in the URL, which gets logged by proxies). Only a
key Google accepts is written or applied.

**The file is replaced, never edited in place.** :func:`write_env` writes a
fresh file next to the old one, mode ``0600``, and renames it over the target:
a crash mid-write leaves the previous ``.env`` intact rather than a truncated
one. Every other line keeps its text, its comments and its position. A
symlinked ``.env`` is refused outright rather than followed, so this endpoint
cannot be aimed at ``~/.ssh/authorized_keys``.

**The change takes effect without a restart.** :func:`apply_runtime_settings`
rebuilds the embedder, generator, retriever, pipeline and ingestor and swaps
them into the live container under a lock; the open database is left alone when
the path has not changed. Nothing another thread may still be using is closed:
see :func:`_retire`.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from ..rag.embeddings import GEMINI_API_BASE

logger = logging.getLogger(__name__)

__all__ = [
    "EnvNotWritable",
    "KeyRejected",
    "SettingsError",
    "answers_in_text",
    "apply_runtime_settings",
    "env_writable",
    "key_hint",
    "list_models",
    "models_for",
    "normalise_key",
    "normalise_model_list",
    "write_env",
]

#: How long a model list is reused before Google is asked again.
MODEL_CACHE_SECONDS = 600.0
#: Model lists kept at once (one per distinct key); keeps the cache bounded.
MODEL_CACHE_ENTRIES = 8
#: Longest wait for the key check: the operator is staring at a spinner.
KEY_CHECK_TIMEOUT = 10.0
#: Characters of the key shown back to the operator.
HINT_CHARS = 5
#: How long an old generator/embedder is left alive after a swap, so a request
#: that picked it up a moment ago can finish.
RETIRE_GRACE_SECONDS = 60.0

#: ``KEY=`` at the start of a line, optionally exported, optionally indented.
_ASSIGNMENT_RE = re.compile(r"^(\s*(?:export\s+)?)([A-Za-z_][A-Za-z0-9_]*)(\s*=)")
#: Characters that would need quoting if they appeared in a value.
_NEEDS_QUOTING_RE = re.compile(r"[\s\"'#$`\\]")


class SettingsError(RuntimeError):
    """A settings change that cannot be made. ``detail`` is shown to the owner."""

    status_code = 400

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class KeyRejected(SettingsError):
    """Google would not accept the key, or could not be asked."""

    status_code = 400


class EnvNotWritable(SettingsError):
    """``.env`` cannot be replaced, so the change would not survive a restart."""

    status_code = 409


# --------------------------------------------------------------------------- #
# values
# --------------------------------------------------------------------------- #
def normalise_key(raw: str | None) -> str:
    """Strip whitespace and one layer of matching quotes off a pasted key.

    Copying a key out of a config file or a chat message brings along spaces,
    newlines and sometimes the surrounding quotes. A key with a stray space is
    rejected by Google with a message the owner cannot act on, so clean it up
    here instead of handing the mess to the provider.
    """
    value = (raw or "").strip()
    while len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        value = value[1:-1].strip()
    return "".join(value.split())


def key_hint(key: str | None) -> str:
    """The last few characters of ``key``, or ``""``. Never more than that."""
    cleaned = normalise_key(key)
    return cleaned[-HINT_CHARS:] if cleaned else ""


def normalise_model_list(raw: str | None) -> str:
    """``"a , b ,, a"`` -> ``"a,b"``. Raises when it names no model at all."""
    names = [name.strip() for name in (raw or "").split(",")]
    unique = list(dict.fromkeys(name for name in names if name))
    if not unique:
        raise SettingsError("Name at least one model, for example gemini-flash-lite-latest.")
    for name in unique:
        if _NEEDS_QUOTING_RE.search(name):
            raise SettingsError(f"{name!r} is not a model name.")
    return ",".join(unique)


def _scrub(text: str, *secrets: str) -> str:
    """``text`` with every non-empty secret replaced, for messages and logs."""
    cleaned = text
    for secret in secrets:
        if secret and len(secret) > 4:
            cleaned = cleaned.replace(secret, "***")
    return cleaned


# --------------------------------------------------------------------------- #
# .env
# --------------------------------------------------------------------------- #
def env_writable(path: Path) -> bool:
    """True when :func:`write_env` could replace ``path``.

    Replacing means creating a temporary file in the parent directory and
    renaming it over the target, so the *directory* has to be writable too --
    a writable file in a read-only directory cannot be replaced atomically.
    """
    try:
        if path.is_symlink():
            return False
        parent = path.parent
        if not parent.is_dir() or not os.access(parent, os.W_OK | os.X_OK):
            return False
        return not path.exists() or os.access(path, os.W_OK)
    except OSError:  # pragma: no cover - unreadable parent
        return False


def _format_value(value: str) -> str:
    """A value as it should appear after ``KEY=`` in a dotenv file."""
    if value and _NEEDS_QUOTING_RE.search(value):
        escaped = value.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    return value


def _starting_lines(path: Path, template: Path) -> list[str]:
    """The lines to start from: the current file, or the shipped example."""
    for candidate in (path, template):
        try:
            if candidate.is_file():
                return candidate.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
    return []


def write_env(path: Path, updates: dict[str, str], template: Path | None = None) -> None:
    """Set ``updates`` in the dotenv file at ``path``, atomically.

    Each key whose line already exists is rewritten in place; the rest are
    appended. Comments, blank lines, unrelated settings and their order survive
    untouched -- the file is the operator's, and this endpoint owns four lines
    of it. When ``path`` does not exist it is seeded from ``template``
    (``.env.example`` by default) so a fresh install keeps its documentation.

    Raises :class:`EnvNotWritable` rather than letting an ``OSError`` escape, so
    a full disk or a read-only mount is a 409 and not a 500.
    """
    if not updates:
        return
    if path.is_symlink():
        # Following it would let an HTTP request append ``GEMINI_API_KEY=...``
        # to whatever the link points at.
        raise EnvNotWritable(
            f"{path.name} is a symbolic link. Replace it with a regular file and try again."
        )

    remaining = dict(updates)
    lines = _starting_lines(path, template or path.with_name(path.name + ".example"))
    rewritten: list[str] = []
    for line in lines:
        match = _ASSIGNMENT_RE.match(line)
        name = match.group(2) if match else ""
        if name in remaining:
            rewritten.append(f"{match.group(1)}{name}={_format_value(remaining.pop(name))}")
        else:
            rewritten.append(line)
    if remaining:
        if rewritten and rewritten[-1].strip():
            rewritten.append("")
        rewritten.extend(f"{name}={_format_value(value)}" for name, value in remaining.items())

    body = "\n".join(rewritten) + "\n"
    handle = None
    temporary = ""
    try:
        descriptor, temporary = tempfile.mkstemp(
            dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp"
        )
        os.fchmod(descriptor, 0o600)
        handle = os.fdopen(descriptor, "w", encoding="utf-8", newline="\n")
        handle.write(body)
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        handle = None
        os.replace(temporary, path)
        temporary = ""
    except OSError as exc:
        raise EnvNotWritable(
            f"{path.name} could not be written ({exc.strerror or 'operating system error'})."
        ) from None
    finally:
        if handle is not None:  # pragma: no cover - only on a write failure
            handle.close()
        if temporary:
            with contextlib.suppress(OSError):  # pragma: no cover
                os.unlink(temporary)


# --------------------------------------------------------------------------- #
# the key check
# --------------------------------------------------------------------------- #
_CACHE_LOCK = threading.Lock()
#: ``sha256(key) -> (fetched_at, model names)``. The digest, not the key: this
#: dictionary outlives the request and nothing needs the plaintext back.
_MODEL_CACHE: dict[str, tuple[float, list[str]]] = {}


def _digest(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _cached(key: str) -> list[str] | None:
    with _CACHE_LOCK:
        entry = _MODEL_CACHE.get(_digest(key))
    if entry is None or time.monotonic() - entry[0] >= MODEL_CACHE_SECONDS:
        return None
    return list(entry[1])


def _remember(key: str, names: list[str]) -> None:
    with _CACHE_LOCK:
        if len(_MODEL_CACHE) >= MODEL_CACHE_ENTRIES:
            oldest = min(_MODEL_CACHE, key=lambda digest: _MODEL_CACHE[digest][0])
            _MODEL_CACHE.pop(oldest, None)
        _MODEL_CACHE[_digest(key)] = (time.monotonic(), list(names))


def forget_models(key: str | None = None) -> None:
    """Drop the cached model list (all of them when ``key`` is ``None``)."""
    with _CACHE_LOCK:
        if key:
            _MODEL_CACHE.pop(_digest(normalise_key(key)), None)
        else:
            _MODEL_CACHE.clear()


# Google lists speech, image and music models as supporting generateContent, but
# they answer with audio or pixels, so offering one here would break every answer.
_NOT_TEXT = ("tts", "image", "lyria", "veo", "imagen", "nano-banana", "transcribe",
             "embedding", "computer-use", "robotics", "aqa")


def answers_in_text(name: str) -> bool:
    """Whether a Google model name is one that replies with words."""
    return not any(mark in name.lower() for mark in _NOT_TEXT)


def _model_names(payload: Any) -> list[str]:
    """The models in a ``GET /v1beta/models`` body that can answer a question."""
    models = payload.get("models") if isinstance(payload, dict) else None
    names: list[str] = []
    for entry in models or []:
        if not isinstance(entry, dict):
            continue
        methods = entry.get("supportedGenerationMethods") or entry.get("supportedActions") or []
        if "generateContent" not in methods:
            continue
        name = str(entry.get("name") or "").removeprefix("models/").strip()
        if name and answers_in_text(name):
            names.append(name)
    return list(dict.fromkeys(names))


def list_models(
    api_key: str,
    *,
    base_url: str = GEMINI_API_BASE,
    timeout: float = KEY_CHECK_TIMEOUT,
    client: Any | None = None,
) -> list[str]:
    """Ask Google which models ``api_key`` may use. One request, no retries.

    Raises :class:`KeyRejected` with a sentence the owner can act on when the
    key is refused or Google cannot be reached. ``client`` is the test seam:
    the routes pass one built on a stub transport so the suite never calls out.
    """
    key = normalise_key(api_key)
    if not key:
        return []

    import httpx

    http = client
    try:
        if http is None:
            http = httpx.Client(timeout=timeout)
        try:
            response = http.get(
                f"{base_url.rstrip('/')}/models",
                params={"pageSize": 200},
                # In the header, never the query string: a URL is logged by
                # every proxy and shows up in exception strings.
                headers={"x-goog-api-key": key},
            )
        except Exception as exc:  # transport: DNS, TLS, timeout, no route
            raise KeyRejected(
                "Could not reach Google to check that key "
                f"({_scrub(type(exc).__name__, key)}). Check the connection and try again."
            ) from None

        status = response.status_code
        if status in (400, 401, 403):
            raise KeyRejected(
                "Google did not accept that API key. Copy it again from "
                "https://aistudio.google.com/apikey and make sure the Generative "
                "Language API is enabled for its project."
            )
        if status == 429:
            raise KeyRejected(
                "That API key is over its quota right now, so it could not be checked. "
                "Try again in a minute."
            )
        if status >= 300:
            raise KeyRejected(
                f"Google could not check that API key right now (HTTP {status}). "
                "Try again in a minute."
            )
        try:
            names = _model_names(response.json())
        except Exception:
            raise KeyRejected("Google's reply could not be read. Try again in a minute.") from None
        if not names:
            raise KeyRejected(
                "That API key works but has no models that can answer questions. "
                "Check the project it belongs to."
            )
        _remember(key, names)
        return names
    finally:
        if client is None and http is not None:
            # A client we built: a leaked socket per key check adds up.
            with contextlib.suppress(Exception):  # pragma: no cover
                http.close()


def models_for(
    api_key: str | None,
    *,
    base_url: str = GEMINI_API_BASE,
    timeout: float = KEY_CHECK_TIMEOUT,
    client: Any | None = None,
) -> list[str]:
    """Cached model list for ``api_key``; ``[]`` when there is none to be had.

    Never raises: this is what ``GET /api/settings`` calls, and a provider
    outage must not stop the settings page from rendering.
    """
    key = normalise_key(api_key)
    if not key:
        return []
    cached = _cached(key)
    if cached is not None:
        return cached
    try:
        return list_models(key, base_url=base_url, timeout=timeout, client=client)
    except SettingsError as exc:
        logger.info("could not list the models for the configured key: %s", exc.detail)
        return []


# --------------------------------------------------------------------------- #
# applying a change to the running process
# --------------------------------------------------------------------------- #
_APPLY_LOCK = threading.Lock()


def _retire(*resources: Any) -> None:
    """Close replaced provider clients, but only after a grace period.

    A request that read ``container.generator`` just before the swap is still
    using that object, in a worker thread this code cannot see; closing its
    HTTP client now would break an answer that was already on its way. The two
    honest options are to leave the old client to the garbage collector or to
    close it late. This closes it late -- after
    :data:`RETIRE_GRACE_SECONDS`, from a daemon timer -- because ``httpx``
    sockets are not reliably released on collection, and a key the operator
    just replaced should not stay in a live connection pool indefinitely.
    """
    targets = [resource for resource in resources if resource is not None]
    if not targets:
        return

    def shut() -> None:
        for resource in targets:
            for part in (getattr(resource, "primary", None), resource):
                close = getattr(part, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:  # pragma: no cover - best effort
                        logger.debug("a retired client did not close cleanly", exc_info=True)

    timer = threading.Timer(RETIRE_GRACE_SECONDS, shut)
    timer.daemon = True  # never hold up interpreter shutdown
    timer.start()


def apply_runtime_settings(container: Any, new_settings: Any) -> bool:
    """Rebuild the provider graph for ``new_settings`` and swap it in.

    Returns True when something changed. Serialised by a module lock so two
    concurrent ``PUT``s cannot interleave half-built graphs. The database is
    not reopened (the path cannot change here), so conversations, documents and
    vectors are untouched; a switch between vector spaces goes through
    ``services.reindex`` inside the rebuild, which re-embeds the stored chunk
    text in place.
    """
    from .container import rebuild_container

    with _APPLY_LOCK:
        if container.settings == new_settings:
            return False
        retired = rebuild_container(container, new_settings)
    _retire(*retired)
    return True
