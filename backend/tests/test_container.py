"""How the container copes with hosts that cannot do what it prefers."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

def test_a_host_without_semaphores_falls_back_to_the_threadpool(monkeypatch) -> None:
    """Serverless hosts mount no /dev/shm, so the pool's queue cannot be built.

    This used to raise out of ``build_container`` and kill the process at
    startup, before the app answered anything.
    """
    import concurrent.futures

    from backend.app.services import container as container_module

    def no_semaphores(*args: object, **kwargs: object) -> None:
        raise OSError(38, "Function not implemented")

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", no_semaphores)

    assert container_module._build_ingest_pool() is None
