"""FastAPI application factory, middleware and entrypoint.

Run with ``uvicorn backend.app.main:app --reload`` from the repository root.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException as StarletteHTTPException

from .api.routes import ERROR_CODES
from .api.routes import router as api_router
from .config import PROJECT_ROOT, Settings
from .config import settings as default_settings
from .models import API_VERSION, ErrorResponse
from .services.container import Container, build_container

logger = logging.getLogger(__name__)

#: Resolved at import time, read inside ``create_app`` so tests can redirect it.
FRONTEND_DIR: Path = Path(PROJECT_ROOT) / "frontend"

CORS_ORIGINS = [
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

REQUEST_ID_HEADER = "X-Request-ID"

#: Cap for JSON request bodies (uploads are capped separately).
MAX_JSON_BODY_BYTES = 1 * 1024 * 1024
#: How long a client may stall mid-body before the request is abandoned.
#: A slowloris that sends 62 of 124 declared bytes held a worker indefinitely.
BODY_READ_TIMEOUT_SECONDS = 60.0

MISSING_INDEX_HTML = """<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Document Q&amp;A - frontend missing</title>
    <style>
      body { font-family: system-ui, -apple-system, "Segoe UI", sans-serif; margin: 0;
             min-height: 100vh; display: grid; place-items: center;
             background: #f6f7f9; color: #1f2933; }
      main { max-width: 34rem; padding: 2.5rem; background: #fff;
             border-radius: 14px; box-shadow: 0 8px 30px rgba(15, 23, 42, .08); }
      h1 { margin: 0 0 .75rem; font-size: 1.35rem; }
      p { line-height: 1.6; margin: .5rem 0; }
      code { background: #f1f5f9; padding: .15rem .35rem; border-radius: 5px; }
      a { color: #1d4ed8; }
    </style>
  </head>
  <body>
    <main>
      <h1>The web interface is not available</h1>
      <p>The API is running, but <code>frontend/index.html</code> was not found on this
         deployment, so there is no page to show here.</p>
      <p>The HTTP API is unaffected: see <a href="/api/health">/api/health</a> and the
         interactive docs at <a href="/docs">/docs</a>.</p>
    </main>
  </body>
</html>
"""


class _RevalidatedStaticFiles(StaticFiles):
    """Static files the browser must revalidate (a cheap 304), so an update shows up."""

    def file_response(self, *args: Any, **kwargs: Any) -> Response:
        response = super().file_response(*args, **kwargs)
        response.headers["Cache-Control"] = "no-cache"
        return response


class _BodyTooLarge(Exception):
    """Raised from the receive wrapper when a body exceeds its cap."""


async def _too_slow(scope: dict, receive: Callable, send: Callable) -> None:
    response = JSONResponse(
        status_code=408,
        content=ErrorResponse(
            detail="The request body was not received in time.", code="request_timeout"
        ).model_dump(),
    )
    await response(scope, receive, send)


async def _too_large(scope: dict, receive: Callable, send: Callable) -> None:
    response = JSONResponse(
        status_code=413,
        content=ErrorResponse(
            detail="The request body is too large.", code="payload_too_large"
        ).model_dump(),
    )
    await response(scope, receive, send)


class RequestContextMiddleware:
    """Request id + timing, logged (never printed).

    Raw ASGI rather than ``BaseHTTPMiddleware`` so ``text/event-stream``
    responses are not buffered.
    """

    def __init__(self, app: Callable) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        incoming = dict(scope.get("headers") or []).get(b"x-request-id", b"")
        request_id = incoming.decode("latin-1").strip()[:64] or uuid.uuid4().hex[:12]
        state = scope.setdefault("state", {})
        if isinstance(state, dict):
            state["request_id"] = request_id

        status: dict[str, Any] = {}

        async def send_wrapper(message: dict) -> None:
            if message.get("type") == "http.response.start":
                status["code"] = message.get("status")
                headers = list(message.get("headers") or [])
                headers.append((REQUEST_ID_HEADER.lower().encode(), request_id.encode()))
                message["headers"] = headers
            elif message.get("type") == "http.response.body":
                # Only used to make an abandoned stream observable: how much of
                # the answer did the client actually receive?
                status["sent"] = status.get("sent", 0) + len(message.get("body") or b"")
            await send(message)

        # A JSON body has no natural cap; the upload route enforces its own.
        # The declared Content-Length is checked first, then the bytes actually
        # received: a chunked request declares nothing and used to sail past.
        path = scope.get("path", "")
        effective_receive = receive
        if path.startswith("/api/") and path != "/api/documents":
            length = dict(scope.get("headers") or []).get(b"content-length", b"")
            try:
                declared = int(length or 0)
            except ValueError:
                declared = 0
            if declared > MAX_JSON_BODY_BYTES:
                await _too_large(scope, receive, send)
                return

            received = 0

            async def guarded_receive() -> dict:
                nonlocal received
                message = await receive()
                if message.get("type") == "http.request":
                    received += len(message.get("body") or b"")
                    if received > MAX_JSON_BODY_BYTES:
                        raise _BodyTooLarge
                return message

            effective_receive = guarded_receive

        if path.startswith("/api/"):
            limited_receive = effective_receive
            body_done = False

            async def timed_receive() -> dict:
                nonlocal body_done
                # Once the body is in, a receive only waits for the client to
                # hang up: timing that cut off every answer slower than this.
                async with asyncio.timeout(None if body_done else BODY_READ_TIMEOUT_SECONDS):
                    message = await limited_receive()
                body_done = not message.get("more_body")
                return message

            effective_receive = timed_receive

        started = time.perf_counter()
        try:
            await self.app(scope, effective_receive, send_wrapper)
        except _BodyTooLarge:
            await _too_large(scope, receive, send_wrapper)
        except TimeoutError:
            logger.warning("client stalled mid-body on %r; abandoning", scope.get("path"))
            if status.get("code") is None:
                await _too_slow(scope, receive, send_wrapper)
        except asyncio.CancelledError:
            # uvicorn cancels the response task when the client goes away, so a
            # disconnect surfaces here as a cancellation -- the stream
            # generator's ``GeneratorExit`` branch never runs, which is why
            # abandoned streams used to be invisible in the logs.
            logger.info(
                "client disconnected: %s %r after %.1f ms (%d response bytes sent; "
                "client went away or the server is shutting down) id=%s",
                scope.get("method"),
                scope.get("path"),
                (time.perf_counter() - started) * 1000,
                status.get("sent", 0),
                request_id,
            )
            raise
        except Exception:
            logger.exception(
                "request failed id=%s method=%s path=%r duration_ms=%.1f",
                request_id,
                scope.get("method"),
                scope.get("path"),
                (time.perf_counter() - started) * 1000,
            )
            raise
        logger.info(
            "%s %r -> %s (%.1f ms) id=%s",
            scope.get("method"),
            scope.get("path"),
            status.get("code", "?"),
            (time.perf_counter() - started) * 1000,
            request_id,
        )


def _ensure_directories(app_settings: Settings) -> None:
    """Create the data directories, or fail with a message an operator can act on."""
    try:
        app_settings.ensure_dirs()
    except OSError as exc:
        raise RuntimeError(
            "cannot create the application data directories "
            f"(DB_PATH={app_settings.db_path}, UPLOAD_DIR={app_settings.upload_dir}, "
            f"SAMPLES_DIR={app_settings.samples_dir}): {exc}"
        ) from exc


def _dispose(container: Container | None) -> None:
    """Release whatever the container holds, best effort.

    ``Container.close`` owns the whole graph (store, provider clients, ingest
    worker pool). A duck-typed container -- the ones tests inject -- only has to
    offer a store, so fall back to closing that.
    """
    if container is None:
        return
    close = getattr(container, "close", None)
    if callable(close):
        close()
        return
    store_close = getattr(getattr(container, "store", None), "close", None)
    if callable(store_close):
        store_close()


def _lifespan(app_settings: Settings):
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Directory creation happens here, not in ``create_app``: importing the
        # module must not touch the filesystem, and a bad DB_PATH has to fail
        # as a startup error an operator can read rather than an import
        # traceback that looks like a packaging bug.
        _ensure_directories(app_settings)

        if getattr(app.state, "container", None) is None:
            try:
                app.state.container = build_container(app_settings)
            except Exception:
                # Fail fast, loudly: a process that is up but cannot answer is
                # worse for orchestration than one that exits and is restarted.
                logger.critical(
                    "the application container could not be built "
                    "(db=%s offline=%s); refusing to start",
                    app_settings.db_path,
                    app_settings.offline_mode,
                    exc_info=True,
                )
                app.state.container = None
                raise
        # A crash mid-ingest leaves a blob in UPLOAD_DIR that no document row
        # names. Reclaim those once, at startup; the sweep is fail-closed (it
        # deletes nothing if it cannot read the database) and skips files newer
        # than its grace period.
        ingestor = getattr(app.state.container, "ingestor", None)
        sweep = getattr(ingestor, "sweep_orphaned_uploads", None)
        if callable(sweep):
            try:
                removed = sweep()
                if removed:
                    logger.info("reclaimed %d orphaned upload(s) at startup", removed)
            except Exception:
                logger.warning("the orphaned-upload sweep failed", exc_info=True)

        logger.info(
            "startup complete (offline=%s db=%s)",
            app_settings.offline_mode,
            app_settings.db_path,
        )
        try:
            yield
        finally:
            # The container is ours whether we built it or it was injected on
            # ``app.state``: injection transfers ownership (see
            # ``services.container``). ``Container.close`` is idempotent.
            _dispose(getattr(app.state, "container", None))
            app.state.container = None
            logger.info("shutdown complete")

    return lifespan


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application. Injected settings keep tests hermetic."""
    cfg = settings or default_settings

    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=getattr(logging, cfg.log_level.upper(), logging.INFO),
            format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        )

    app = FastAPI(
        title="Document Q&A",
        # A 307 on a mutating DELETE is a redirect the client may replay; the
        # API answers 404 for a trailing slash instead.
        redirect_slashes=False,
        version=API_VERSION,
        description="Upload documents and ask grounded questions about them.",
        lifespan=_lifespan(cfg),
    )
    app.state.settings = cfg
    app.state.container = None
    # The HTTP client ``PUT /api/settings`` checks an API key with. ``None``
    # means "build one per check"; the test suite puts a client on a stub
    # transport here so no test can reach Google by accident.
    app.state.gemini_http_client = None

    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(CORS_ORIGINS),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[REQUEST_ID_HEADER],
    )

    # -- every failure is an ErrorResponse, never a traceback ---------------- #
    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException):
        code = getattr(exc, "code", None) or ERROR_CODES.get(exc.status_code, "error")
        detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(detail=detail, code=code).model_dump(),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError):
        detail = "Invalid request payload."
        errors = exc.errors()
        if errors:
            first = errors[0]
            location = ".".join(
                str(part) for part in first.get("loc", ()) if part != "body"
            )
            detail = f"Invalid request: {location or 'body'}: {first.get('msg', 'invalid value')}"
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(detail=detail, code="validation_error").model_dump(),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception):
        logger.exception("unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(
                detail="Internal server error.", code="internal_error"
            ).model_dump(),
        )

    app.include_router(api_router)

    # -- static assets + SPA entrypoint ------------------------------------- #
    frontend_dir = Path(FRONTEND_DIR)
    if frontend_dir.is_dir():
        app.mount("/static", _RevalidatedStaticFiles(directory=str(frontend_dir)), name="static")
    else:
        logger.warning("frontend directory not found at %s", frontend_dir)

    @app.get("/", include_in_schema=False)
    async def index():
        index_file = Path(FRONTEND_DIR) / "index.html"
        if index_file.is_file():
            return FileResponse(
                index_file, media_type="text/html", headers={"Cache-Control": "no-cache"}
            )
        return HTMLResponse(MISSING_INDEX_HTML, status_code=503)

    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover - manual runner
    import uvicorn

    uvicorn.run(
        "backend.app.main:app",
        host=default_settings.host,
        port=default_settings.port,
        log_level=default_settings.log_level.lower(),
    )
