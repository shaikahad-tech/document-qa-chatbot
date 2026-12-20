"""Shared fixtures for the document QA backend test suite.

Import path
-----------
Tests live in ``backend/tests`` but the application is imported as a top-level
``app`` package (``from app.rag.prompt import SYSTEM_PROMPT``). pytest is
normally run from the repository root, so ``backend/`` is prepended to
``sys.path`` here -- before any application module is imported -- and the
repository root is appended so that helper scripts under ``scripts/`` are
importable from tests too.

Everything in this module is offline: ``Settings.offline_mode`` is forced on
and ``gemini_api_key`` is ``None``, which makes ``gemini_enabled`` false. The
container therefore wires ``HashingEmbedder`` + ``ExtractiveGenerator`` and no
test in the default run touches the network. Tests that need the real provider
must carry the ``live`` marker (see ``pytest_collection_modifyitems``).
"""

from __future__ import annotations

import inspect
import os
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = Path(__file__).resolve().parents[1]

for _path in (str(BACKEND_DIR), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)


# --------------------------------------------------------------------------- #
# markers
# --------------------------------------------------------------------------- #
def _mark_expression(config: pytest.Config) -> str:
    """The ``-m`` expression the user passed, if any (pytest >= 7 API)."""
    option = getattr(config.option, "markexpr", "") or ""
    return option.strip()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip ``live`` tests unless GEMINI_API_KEY is set *and* ``-m live`` is used."""
    has_key = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    live_requested = "live" in _mark_expression(config)
    if has_key and live_requested:
        return

    if not has_key:
        reason = "live test: GEMINI_API_KEY is not set"
    else:
        reason = "live test: pass `-m live` to run tests that call the Gemini API"

    skip_live = pytest.mark.skip(reason=reason)
    for item in items:
        if "live" in item.keywords:
            item.add_marker(skip_live)


# --------------------------------------------------------------------------- #
# constructor helpers
# --------------------------------------------------------------------------- #
# The frozen contract fixes the *behaviour* of the offline implementations but
# not their constructor signatures. These helpers keep the harness usable
# whichever reasonable signature the owners of app/rag settle on, without ever
# passing an argument into the wrong parameter slot.
def _make_hashing_embedder(settings):
    from app.rag.embeddings import HashingEmbedder

    params = list(inspect.signature(HashingEmbedder.__init__).parameters)[1:]
    if not params:
        return HashingEmbedder()
    if "settings" in params:
        return HashingEmbedder(settings=settings)
    if "dim" in params:
        return HashingEmbedder(dim=settings.embed_dim)
    if "dimension" in params:
        return HashingEmbedder(dimension=settings.embed_dim)
    raise TypeError(f"unsupported HashingEmbedder signature: {params}")


def _make_extractive_generator(settings):
    from app.rag.generator import ExtractiveGenerator

    params = list(inspect.signature(ExtractiveGenerator.__init__).parameters)[1:]
    if not params:
        return ExtractiveGenerator()
    if "settings" in params:
        return ExtractiveGenerator(settings=settings)
    return ExtractiveGenerator()


# --------------------------------------------------------------------------- #
# core fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture
def tmp_settings(tmp_path: Path):
    """Fully isolated, fully offline settings pointing at ``tmp_path``."""
    from app.config import Settings

    cfg = Settings(
        gemini_api_key=None,
        offline_mode=True,
        db_path=tmp_path / "db" / "docqa.sqlite3",
        upload_dir=tmp_path / "uploads",
        samples_dir=tmp_path / "samples",
        top_k=5,
        # The hashing embedder is deterministic but deliberately coarse; a
        # non-zero score floor would turn "no relevant chunk" into "refusal"
        # for reasons that have nothing to do with the code under test.
        min_score=0.0,
    )
    cfg.ensure_dirs()
    return cfg


@pytest.fixture
def store(tmp_settings):
    """A migrated :class:`app.rag.store.VectorStore` in the temporary db."""
    from app.rag.store import VectorStore

    vector_store = VectorStore(tmp_settings.db_path)
    vector_store.init_schema()
    return vector_store


@pytest.fixture
def embedder(tmp_settings):
    """Deterministic offline embedder (``HashingEmbedder``)."""
    return _make_hashing_embedder(tmp_settings)


@pytest.fixture
def retriever(tmp_settings, store, embedder):
    from app.rag.retriever import Retriever

    return Retriever(embedder, store, tmp_settings)


@pytest.fixture
def generator(tmp_settings):
    """Offline extractive generator (``ExtractiveGenerator``)."""
    return _make_extractive_generator(tmp_settings)


@pytest.fixture
def pipeline(tmp_settings, store, retriever, generator):
    from app.rag.pipeline import RAGPipeline

    return RAGPipeline(retriever, generator, store, tmp_settings)


@pytest.fixture
def ingestor(tmp_settings, store, embedder):
    """Ingestor wired to the same store/embedder as the other fixtures."""
    from app.services.ingest import Ingestor

    return Ingestor(store, embedder, tmp_settings)


@pytest.fixture
def client(tmp_settings):
    """HTTP client over ``create_app(settings=tmp_settings)``.

    Used as a context manager so the ASGI lifespan runs and the container is
    built on ``app.state``.
    """
    from app.main import create_app
    from fastapi.testclient import TestClient

    application = create_app(settings=tmp_settings)
    with TestClient(application) as test_client:
        yield test_client


# --------------------------------------------------------------------------- #
# sample document
# --------------------------------------------------------------------------- #
SAMPLE_TEXT = """\
Aurora-7 Field Manual

Overview

The Aurora-7 is a compact solar-powered water purification unit built for
rural schools and small clinics. It produces up to 1,200 litres of potable
water each day and stores the treated water in a 400 litre stainless-steel
tank. The unit draws 60 watts from its photovoltaic panel and keeps running
for six hours on its internal battery after sunset. Installation requires a
flat concrete pad of at least two square metres and a clearance of one metre
on every side for ventilation. The shipping crate contains the unit, the
photovoltaic panel, a spare fuse, and a printed copy of this manual.

Filtration stages

Water passes through three stages before it reaches the storage tank. The
first stage is a stainless-steel mesh screen that removes leaves, sand and
other coarse debris. The second stage is the carbon block cartridge, which
must be replaced every 90 days because its pores become saturated with
dissolved organic matter. The third stage is an ultraviolet lamp rated for
8,000 hours of continuous operation. Field technicians write the lamp hours
into the service log after every visit so that the replacement date can be
predicted before the lamp fails.

Status lights

The control panel shows a single status light. A green status light means the
unit is purifying water normally. An amber status light indicates that the
sediment filter is clogged and that the flow rate has fallen below 400 litres
per hour. A red status light means the ultraviolet lamp has failed, and no
water may be drawn from the outlet until a technician has replaced the lamp.

Maintenance schedule

The mesh screen is rinsed with clean water every week. The carbon block
cartridge is replaced every 90 days, and the ultraviolet lamp every two
years. The battery is inspected once a year and replaced after five years or
after 900 charge cycles, whichever comes first. A full service visit takes
about forty minutes and is logged in the maintenance register together with
the serial number of every part that was exchanged.
"""


@pytest.fixture
def sample_text() -> str:
    """A ~400 word, multi-section document used by the end-to-end tests."""
    return SAMPLE_TEXT
