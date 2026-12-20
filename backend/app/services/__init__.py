"""Application services.

``container`` is the composition root and ``ingest`` owns document ingestion.
Neither is imported here, so importing this package stays cheap and cannot
trigger a circular import through ``app.rag``.
"""

from __future__ import annotations

__all__ = ["container", "ingest"]
