"""Composition root.

`build_container` is the single place where concrete implementations are wired
together. Tests build a container with fakes; the API resolves it from
`request.app.state.container`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from fastapi import Request

from ..config import Settings
from ..config import settings as default_settings

logger = logging.getLogger(__name__)


@dataclass
class Container:
    """Everything the API layer needs, built once at startup."""

    settings: Settings
    store: Any  # app.rag.store.VectorStore
    embedder: Any  # app.rag.embeddings.Embedder
    retriever: Any  # app.rag.retriever.Retriever
    generator: Any  # app.rag.generator.Generator
    pipeline: Any  # app.rag.pipeline.RAGPipeline
    ingestor: Any  # app.services.ingest.Ingestor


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
    ingestor = Ingestor(
        store=store,
        embedder=embedder,
        settings=cfg,
    )

    logger.info(
        "container ready (embedder=%s llm=%s gemini=%s)",
        getattr(embedder, "name", "?"),
        cfg.llm_model,
        cfg.gemini_enabled,
    )
    return Container(
        settings=cfg,
        store=store,
        embedder=embedder,
        retriever=retriever,
        generator=generator,
        pipeline=pipeline,
        ingestor=ingestor,
    )


def get_container(request: Request) -> Container:
    """FastAPI dependency."""
    container = getattr(request.app.state, "container", None)
    if container is None:  # pragma: no cover - defensive
        raise RuntimeError("container not initialised")
    return container
