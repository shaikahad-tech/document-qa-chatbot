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
import dataclasses
import logging
import multiprocessing
import threading
import time
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from typing import Any

from fastapi import Request

from ..config import Settings
from ..config import settings as default_settings
from .ingest import IngestionError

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
_WORKER_STORE: Any = None
#: The settings ``_WORKER_INGESTOR`` was built for. ``PUT /api/settings`` can
#: change the embedder while the pool is warm, and a worker that kept its first
#: ingestor would go on indexing uploads with the embedder the owner replaced --
#: writing vectors into a space the searcher no longer uses.
_WORKER_SETTINGS: Settings | None = None


def _worker_ingestor(settings: Settings) -> Any:
    global _WORKER_INGESTOR, _WORKER_SETTINGS, _WORKER_STORE
    if _WORKER_INGESTOR is not None and settings != _WORKER_SETTINGS:
        logger.info("the ingest worker is rebuilding: its settings changed")
        _close_quietly("worker ingestor", _WORKER_INGESTOR)
        _close_quietly("worker store", _WORKER_STORE)
        _WORKER_INGESTOR = _WORKER_STORE = _WORKER_SETTINGS = None
    if _WORKER_INGESTOR is None:
        from ..rag.embeddings import get_embedder
        from ..rag.store import VectorStore
        from .ingest import Ingestor

        store = VectorStore(settings.store_location)
        store.init_schema()
        _WORKER_STORE = store
        _WORKER_INGESTOR = Ingestor(
            store=store, embedder=get_embedder(settings), settings=settings
        )
        _WORKER_SETTINGS = settings
    return _WORKER_INGESTOR


def _ingest_in_worker(
    settings: Settings,
    data: bytes,
    filename: str,
    mime: str | None,
    source: str,
    title: str | None,
) -> dict[str, Any]:
    """Ingest one upload inside a worker **process** and return the document row.

    Module level so it can be pickled to the pool. The worker opens its own
    store on the same database: the parent's corpus index is keyed on the
    store's generation counter, so it invalidates itself on the next search.
    """
    return _worker_ingestor(settings).ingest_bytes(data, filename, mime, source, title)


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
        self._pool_lock = threading.Lock()

    def ingest_bytes(
        self,
        data: bytes,
        filename: str,
        mime: str | None = None,
        source: str = "upload",
        title: str | None = None,
    ) -> dict[str, Any]:
        """Index ``data`` off-process; blocking, call it from a thread.

        A pool whose worker died (the OS reclaimed its memory, say) refuses all
        further work, so it is replaced and the upload tried once more.
        """
        for _ in range(2):
            pool = self._pool
            try:
                return pool.submit(
                    _ingest_in_worker, self._settings, data, filename, mime, source, title
                ).result()
            except BrokenProcessPool:
                logger.warning("the ingest worker died; starting a new one")
                with self._pool_lock:
                    if self._pool is pool:
                        self._pool = _build_ingest_pool() or pool
        raise IngestionError("The document could not be indexed: the indexing process crashed.")

    def close(self) -> None:
        """Stop the current pool (a replacement is not the one the container holds)."""
        self._pool.shutdown(wait=False, cancel_futures=True)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _build_ingest_pool() -> concurrent.futures.ProcessPoolExecutor | None:
    """A one-worker pool for ingest, or ``None`` when no usable start method exists."""
    for method in ("forkserver", "fork"):
        try:
            context = multiprocessing.get_context(method)
        except ValueError:  # pragma: no cover - platforms without it
            continue
        try:
            return concurrent.futures.ProcessPoolExecutor(
                max_workers=INGEST_WORKERS, mp_context=context
            )
        except (OSError, NotImplementedError) as exc:
            # A start method can exist and still be unusable. Serverless hosts
            # mount no /dev/shm, so POSIX semaphores are not implemented and
            # building the pool's queue fails with errno 38 - which used to
            # take the whole application down at startup, before it served a
            # single request. Ingest on the threadpool is the right answer
            # there: one request, one worker, nothing to parallelise.
            logger.info("the %s start method is not usable here: %s", method, exc)
    logger.warning("no usable process start method: ingest stays on the threadpool")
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
    #: Why the search index does not match the configured embedder, if it does not.
    index_error: str = ""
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
        _close_quietly("ingestor", self.ingestor)
        _close_quietly("document store", self.store)
        _close_quietly("embedder", self.embedder)
        _close_quietly("generator", self.generator)


def _aligned_embedder(cfg: Settings, store: Any) -> tuple[Settings, Any, str]:
    """``(settings for the embedder, embedder, index_error)`` for ``cfg``.

    Building the embedder and bringing the stored vectors into its space is one
    step, not two: an embedder whose space does not match the index finds
    nothing. Shared by the first build and by every later ``PUT /api/settings``
    so the re-embed always goes through ``services.reindex`` -- there is one
    implementation of "change the vector space", and this calls it.
    """
    from ..rag.embeddings import get_embedder
    from ..services.reindex import align_vector_space

    # The ingest worker builds its own embedder, so it gets the same settings.
    embedding_cfg = cfg
    embedder = get_embedder(cfg)
    index_error = ""
    try:
        align_vector_space(store, embedder)
    except Exception:
        logger.exception("could not re-embed the library; the old vectors are unchanged")
        index_error = "The search index could not be rebuilt for the current embedding model."
        local_cfg = dataclasses.replace(cfg, embeddings="local")
        local = get_embedder(local_cfg)
        if store.vector_space() == local.space:
            # The provider is down but the old index is a local one: keep using it.
            embedding_cfg, embedder = local_cfg, local
    return embedding_cfg, embedder, index_error


def build_container(settings: Settings | None = None) -> Container:
    """Wire the application graph. Imports are local so partial builds work."""
    cfg = settings or default_settings
    cfg.ensure_dirs()

    from ..rag.generator import get_generator
    from ..rag.pipeline import RAGPipeline
    from ..rag.retriever import Retriever
    from ..rag.store import VectorStore
    from ..services.ingest import Ingestor

    store = VectorStore(cfg.store_location)
    store.init_schema()

    embedding_cfg, embedder, index_error = _aligned_embedder(cfg, store)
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
        ingestor = _PooledIngestor(ingestor, embedding_cfg, pool)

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
        index_error=index_error,
    )


def rebuild_container(container: Container, cfg: Settings) -> tuple[Any, ...]:
    """Re-wire ``container`` for ``cfg`` in place; return the replaced clients.

    Called by ``services.settings`` while it holds its lock, so this never runs
    twice at once. Three things make it safe to do under live traffic:

    * **The store is reused.** The database path cannot change here, so the
      open connection, the conversations and the documents stay exactly as they
      are; only the vectors may be rewritten, by ``services.reindex``.
    * **Nothing is closed.** The replaced embedder and generator are handed
      back for the caller to retire once in-flight requests have finished -- a
      request that read ``container.generator`` a microsecond ago still holds
      it.
    * **The swap is one assignment at a time, pipeline last.** Every request
      reads the attribute it needs once; whichever side of the swap it lands on
      it gets a consistent object, because each new object carries its own
      settings, retriever and generator. ``pipeline`` goes last so a chat turn
      never sees a new pipeline over an old retriever.
    """
    from ..rag.generator import get_generator
    from ..rag.pipeline import RAGPipeline
    from ..rag.retriever import Retriever
    from ..services.ingest import Ingestor

    cfg.ensure_dirs()
    store = container.store
    embedding_cfg, embedder, index_error = _aligned_embedder(cfg, store)
    retriever = Retriever(embedder=embedder, store=store, settings=cfg)
    generator = get_generator(cfg)
    pipeline = RAGPipeline(retriever=retriever, generator=generator, store=store, settings=cfg)
    ingestor: Any = Ingestor(store=store, embedder=embedder, settings=cfg)
    if container.pool is not None:
        # The same pool: its workers rebuild themselves when they are handed
        # settings they have not seen (see ``_worker_ingestor``).
        ingestor = _PooledIngestor(ingestor, embedding_cfg, container.pool)

    replaced = (container.embedder, container.generator)
    container.settings = cfg
    container.embedder = embedder
    container.retriever = retriever
    container.ingestor = ingestor
    container.index_error = index_error
    container.generator = generator
    container.pipeline = pipeline
    container.invalidate_health()
    logger.info(
        "settings applied (embedder=%s llm=%s gemini=%s)",
        getattr(embedder, "name", "?"),
        cfg.llm_model,
        cfg.gemini_enabled,
    )
    return replaced


def get_container(request: Request) -> Container:
    """FastAPI dependency."""
    container = getattr(request.app.state, "container", None)
    if container is None:  # pragma: no cover - defensive
        raise RuntimeError("container not initialised")
    return container
