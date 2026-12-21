"""Vercel entry point: the same ASGI app, imported from a serverless function.

Vercel serves this module for every path (see ``vercel.json``), so FastAPI does
its own routing exactly as it does under uvicorn locally. Nothing is
Vercel-specific here beyond the import path fix-up; the differences that matter
live in configuration:

* ``DATABASE_URL`` points the store at Neon, because a function has no writable
  disk and a SQLite file would be lost on every cold start.
* ``UPLOAD_DIR`` points at ``/tmp``, the one writable location. Original-file
  downloads therefore only survive while an instance stays warm; the library,
  the chunks and every answer live in Postgres and survive everything.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# The function's working directory is the repository root, but it is not on
# sys.path the way `python -m uvicorn` puts it there.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

os.environ.setdefault("UPLOAD_DIR", "/tmp/docqa-uploads")

from backend.app.main import app

__all__ = ["app"]
