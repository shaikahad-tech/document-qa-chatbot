"""Composition root.

`build_container` is the single place where concrete implementations are wired
together. Tests build a container with fakes; the API resolves it from
`request.app.state.container`.

**Ownership.** A container owns everything it builds, and whoever holds one
owns it: :meth:`Container.close` releases the store connection, the provider
clients (embedder, generator) and the ingest worker pool. ``app.main``'s
lifespan closes the container on shutdown whether it built it itself or had one
injected on ``app.state`` -- injection transfers ownership. A test that injects
a container therefore must not use it after the app has shut down.
"""

from __future__ import annotations

import concurrent.futures
import logging
import multiprocessing
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from fastapi import Request

from ..config import Settings
from ..config import settings as default_settings

logger = logging.getLogger(__name__)

#: How long ``/api/health`` may serve cached document/chunk counts. The probe
#: shares the worker pool with chat, so a full scan per probe can queue behind a
#: slow answer; refreshing at most once per window keeps the probe cheap.
HEALTH_CACHE_SECONDS = 2.0

#: Worker processes that index uploads. One keeps peak memory bounded (each
#: worker holds the whole document it is chunking); uploads queue behind each
#: other instead of doubling the memory of the process doing the embedding.
INGEST_WORKERS = 1


def _close_quietly(label: str, resource: Any) -> None:
    """Call ``resource.close()`` if it has one; shutdown never raises."""
    close = getattr(resource, "close", None)
    if not callable(close):
        return
    try:
        close()
    except Exception:  # pragma: no cover - shutdown must not raise
        logger.warning("could not close the %s", label, exc_info=True)


# --------------------------------------------------------------------------- #
# ingest in a worker process
# --------------------------------------------------------------------------- #
#: Per-worker ingestor, built on first use. A worker process is forked once and
#: then serves many uploads, so the store connection and the provider client are
#: created once rather than per document. Each container owns its own pool, so a
#: worker only ever sees one ``Settings``.
_WORKER_INGESTOR: Any = None


def _worker_ingestor(settings: Settings) -> Any:
    global _WORKER_INGESTOR
    if _WORKER_INGESTOR is None:
        from ..rag.embeddings import get_embedder
        from ..rag.store import VectorStore
        from .ingest import Ingestor

        store = VectorStore(settings.db_path)
        store.init_schema()
        _WORKER_INGESTOR = Ingestor(
            store=store, embedder=get_embedder(settings), settings=settings
        )
    return _WORKER_INGESTOR


def _ingest_in_worker(
    settings: Settings,
    data: bytes,
    filename: str,
    mime: str | None,
    source: str,
) -> dict[str, Any]:
    """Ingest one upload inside a worker **process** and return the document row.

    Module level so it can be pickled to the pool. The worker opens its own
    store on the same database: the parent's corpus index is keyed on the
    store's generation counter, so it invalidates itself on the next search.
    """
    return _worker_ingestor(settings).ingest_bytes(data, filename, mime, source)


class _PooledIngestor:
    """An ingestor whose CPU-bound ``ingest_bytes`` runs in a worker process.

    Chunking and embedding are pure-Python work: on the shared anyio threadpool
    they hold the GIL for the whole document -- and the garbage-collector pauses
    they trigger are not interruptible at all -- so indexing a 7 MB upload
    stalled the event loop for up to ~130 ms at a stretch (audit #9), freezing
    every in-flight SSE frame and health probe. A worker process has its own
    GIL, so the loop keeps running while a document is indexed.

    Everything else (``ingest_file``, ``ingest_sample``, ``list_samples``) is
    delegated to the in-process ingestor: those paths read one local file, are
    bounded by the bundled sample size and are not on the upload hot path.
    """

    def __init__(
        self,
        inner: Any,
        settings: Settings,
        pool: concurrent.futures.ProcessPoolExecutor,
    ) -> None:
        self._inner = inner
        self._settings = settings
        self._pool = pool

    def ingest_bytes(
        self,
        data: bytes,
        filename: str,
        mime: str | None = None,
        source: str = "upload",
    ) -> dict[str, Any]:
        """Index ``data`` off-process; blocking, call it from a thread."""
        future = self._pool.submit(
            _ingest_in_worker, self._settings, data, filename, mime, source
        )
        return future.result()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _build_ingest_pool() -> concurrent.futures.ProcessPoolExecutor | None:
    """A one-worker pool for ingest, or ``None`` when no usable start method exists."""
    for method in ("forkserver", "fork"):
        try:
            context = multiprocessing.get_context(method)
        except ValueError:  # pragma: no cover - platforms without it
            continue
        return concurrent.futures.ProcessPoolExecutor(
            max_workers=INGEST_WORKERS, mp_context=context
        )
    logger.warning("no process start method available: ingest stays on the threadpool")
    return None


# --------------------------------------------------------------------------- #
# the container
# --------------------------------------------------------------------------- #
@dataclass
class Container:
    """Everything the API layer needs, built once at startup."""

    settings: Settings
    store: Any  # app.rag.store.VectorStore
    embedder: Any  # app.rag.embeddings.Embedder
    retriever: Any  # app.rag.retriever.Retriever
    generator: Any  # app.rag.generator.Generator
    pipeline: Any  # app.rag.pipeline.RAGPipeline
    ingestor: Any  # app.services.ingest.Ingestor (or _PooledIngestor)
    #: Owned resources, released by :meth:`close`.
    pool: concurrent.futures.ProcessPoolExecutor | None = None
    #: Guards the health counts below; makes the refresh single-flight.
    _health_lock: threading.Lock = field(
        default_factory=threading.Lock, repr=False, compare=False
    )
    #: ``(refreshed_at, documents, chunks)``, or ``None`` before the first probe.
    _health_cache: tuple[float, int, int] | None = field(
        default=None, repr=False, compare=False
    )
    _health_ttl: float = field(default=HEALTH_CACHE_SECONDS, repr=False, compare=False)
    #: Set by :meth:`close` so a second shutdown is a no-op.
    _closed: bool = field(default=False, repr=False, compare=False)

    # ------------------------------------------------------------------ #
    # health
    # ------------------------------------------------------------------ #
    def health_counts(self) -> tuple[int, int]:
        """``(documents, chunks)`` for the health probe, cached for a moment.

        Three rules keep the probe cheap enough to answer while chat is busy:
        it never touches the corpus index (a liveness probe must not trigger an
        index rebuild), it refreshes at most once per ``_health_ttl``, and
        the refresh is single-flight -- concurrent probes wait on the lock and
        then read the numbers the one scan produced. Store failures propagate:
        the probe's job is to report on a sick store, so it must see them.
        """
        with self._health_lock:
            cached = self._health_cache
            if cached is not None and time.monotonic() - cached[0] < self._health_ttl:
                return cached[1], cached[2]
            documents = len(self.store.list_documents())
            chunks = self.store.count_chunks()
            self._health_cache = (time.monotonic(), documents, chunks)
            return documents, chunks

    def invalidate_health(self) -> None:
        """Drop the cached counts after a write.

        The cache is what keeps the probe cheap; this is what keeps it honest.
        Without it a monitor reads a stale count for up to ``_health_ttl``
        seconds after an ingest or a delete.
        """
        with self._health_lock:
            self._health_cache = None

    # ------------------------------------------------------------------ #
    # shutdown
    # ------------------------------------------------------------------ #
    def close(self) -> None:
        """Release everything this container owns. Idempotent."""
        if self._closed:
            return
        self._closed = True
        pool, self.pool = self.pool, None
        if pool is not None:
            # Do not wait: a shutdown must not block on a document being
            # indexed, and the worker is disposable.
            pool.shutdown(wait=False, cancel_futures=True)
        _close_quietly("document store", self.store)
        _close_quietly("embedder", self.embedder)
        _close_quietly("generator", self.generator)


def build_container(settings: Settings | None = None) -> Container:
    """Wire the application graph. Imports are local so partial builds work."""
    cfg = settings or default_settings
    cfg.ensure_dirs()

    from ..rag.embeddings import get_embedder
    from ..rag.generator import get_generator
    from ..rag.pipeline import RAGPipeline
    from ..rag.retriever import Retriever
    from ..rag.store import VectorStore
    from ..services.ingest import Ingestor

    store = VectorStore(cfg.db_path)
    store.init_schema()

    embedder = get_embedder(cfg)
    retriever = Retriever(embedder=embedder, store=store, settings=cfg)
    generator = get_generator(cfg)
    pipeline = RAGPipeline(
        retriever=retriever,
        generator=generator,
        store=store,
        settings=cfg,
    )
    ingestor: Any = Ingestor(
        store=store,
        embedder=embedder,
        settings=cfg,
    )
    pool = _build_ingest_pool()
    if pool is not None:
        ingestor = _PooledIngestor(ingestor, cfg, pool)

    logger.info(
        "container ready (embedder=%s llm=%s gemini=%s ingest=%s)",
        getattr(embedder, "name", "?"),
        cfg.llm_model,
        cfg.gemini_enabled,
        "process pool" if pool is not None else "threadpool",
    )
    return Container(
        settings=cfg,
        store=store,
        embedder=embedder,
        retriever=retriever,
        generator=generator,
        pipeline=pipeline,
        ingestor=ingestor,
        pool=pool,
    )


def get_container(request: Request) -> Container:
    """FastAPI dependency."""
    container = getattr(request.app.state, "container", None)
    if container is None:  # pragma: no cover - defensive
        raise RuntimeError("container not initialised")
    return container
