"""Application configuration.

Everything is driven by environment variables so the same image runs in dev,
CI and production. `.env` is loaded if present (never committed).
"""

from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # python-dotenv is a soft dependency: config must work without it
    from dotenv import load_dotenv

    load_dotenv(override=False)
except Exception:  # pragma: no cover - dotenv is optional at runtime
    pass


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


#: Schemes that name a managed database rather than a file on disk.
_PG_SCHEMES = ("postgres://", "postgresql://")


def _resolve(path_str: str) -> Path:
    path = Path(path_str)
    return path if path.is_absolute() else PROJECT_ROOT / path





#: Fast models first: one of them starts a short answer in about a second.
DEFAULT_MODELS = "gemini-flash-lite-latest,gemini-3.1-flash-lite,gemini-3-flash-preview"


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings."""

    gemini_api_key: str | None = None
    #: Comma-separated, tried in order: each model has its own free quota.
    llm_model: str = DEFAULT_MODELS
    embed_model: str = "gemini-embedding-001"
    embed_dim: int = 768
    #: ``local`` searches with the on-device index even when Gemini writes the
    #: answers; ``gemini`` spends embedding quota on every upload and question.
    embeddings: str = "local"

    chunk_size_words: int = 220
    chunk_overlap_words: int = 40
    top_k: int = 5
    min_score: float = 0.15
    hybrid_search: bool = True
    rerank_enabled: bool = True
    context_token_budget: int = 6000
    answer_cache_size: int = 128

    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"

    db_path: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "docqa.sqlite3")
    upload_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "uploads")
    #: A managed Postgres, used instead of ``db_path`` when set. Serverless
    #: hosts have no writable disk, so a SQLite file cannot live there.
    database_url: str = ""
    max_upload_mb: int = 10
    max_chunks_per_document: int = 4000
    max_extracted_chars: int = 8_000_000

    offline_mode: bool = False
    request_timeout: float = 60.0
    #: The file ``PUT /api/settings`` rewrites so a change survives a restart.
    env_path: Path = field(default_factory=lambda: PROJECT_ROOT / ".env")
    embed_batch_size: int = 32
    max_question_chars: int = 4000

    @property
    def gemini_enabled(self) -> bool:
        """True when we may call the Gemini API."""
        return bool(self.gemini_api_key) and not self.offline_mode

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or None,
            llm_model=_env_str("LLM_MODEL", DEFAULT_MODELS),
            embed_model=_env_str("EMBED_MODEL", "gemini-embedding-001"),
            embed_dim=_env_int("EMBED_DIM", 768),
            embeddings=_env_str("EMBEDDINGS", "local").lower(),
            chunk_size_words=_env_int("CHUNK_SIZE_WORDS", 220),
            chunk_overlap_words=_env_int("CHUNK_OVERLAP_WORDS", 40),
            top_k=_env_int("TOP_K", 5),
            min_score=_env_float("MIN_SCORE", 0.15),
            hybrid_search=_env_bool("HYBRID_SEARCH", True),
            rerank_enabled=_env_bool("RERANK_ENABLED", True),
            context_token_budget=_env_int("CONTEXT_TOKEN_BUDGET", 6000),
            answer_cache_size=_env_int("ANSWER_CACHE_SIZE", 128),
            host=_env_str("HOST", "127.0.0.1"),
            port=_env_int("PORT", 8000),
            log_level=_env_str("LOG_LEVEL", "INFO").upper(),
            db_path=_resolve(_env_str("DB_PATH", "data/docqa.sqlite3")),
            database_url=_env_str("DATABASE_URL", ""),
            upload_dir=_resolve(_env_str("UPLOAD_DIR", "data/uploads")),
            max_upload_mb=_env_int("MAX_UPLOAD_MB", 10),
            max_chunks_per_document=_env_int("MAX_CHUNKS_PER_DOCUMENT", 4000),
            max_extracted_chars=_env_int("MAX_EXTRACTED_CHARS", 8_000_000),
            offline_mode=_env_bool("OFFLINE_MODE", False),
            request_timeout=_env_float("REQUEST_TIMEOUT", 60.0),
            env_path=_resolve(_env_str("ENV_FILE", ".env")),
            embed_batch_size=_env_int("EMBED_BATCH_SIZE", 32),
            max_question_chars=_env_int("MAX_QUESTION_CHARS", 4000),
        )

    def __post_init__(self) -> None:
        """Reject an unknown embedder, and chunking that cannot make progress.

        ``overlap >= size`` makes the chunker step one word at a time: a 10,000
        word page produced 9,781 chunks (215x the text) before any cap caught
        it. Fail at settings load so a bad env var never reaches the chunker.
        """
        if self.embeddings not in ("local", "gemini"):
            raise ValueError(f"EMBEDDINGS must be 'local' or 'gemini', got {self.embeddings!r}")
        if self.chunk_size_words < 1:
            raise ValueError(f"CHUNK_SIZE_WORDS must be positive, got {self.chunk_size_words}")
        if self.chunk_overlap_words >= self.chunk_size_words:
            raise ValueError(
                f"CHUNK_OVERLAP_WORDS ({self.chunk_overlap_words}) must be smaller than "
                f"CHUNK_SIZE_WORDS ({self.chunk_size_words})"
            )
        if self.chunk_overlap_words < 0:
            raise ValueError(f"CHUNK_OVERLAP_WORDS must not be negative, got {self.chunk_overlap_words}")

    @property
    def uses_postgres(self) -> bool:
        """Whether the store runs on a managed server rather than a local file."""
        return self.database_url.startswith(_PG_SCHEMES)

    @property
    def store_label(self) -> str:
        """The store's location for a log line, with any password removed.

        A connection string carries credentials, and startup lines end up in
        hosting dashboards and bug reports.
        """
        if not self.uses_postgres:
            return str(self.db_path)
        scheme, _, rest = self.database_url.partition("://")
        host = rest.rpartition("@")[2] if "@" in rest else rest
        return f"{scheme}://{host}"

    @property
    def store_location(self) -> str:
        """What to hand :class:`VectorStore`: a connection string or a file path."""
        return self.database_url or str(self.db_path)

    def ensure_dirs(self) -> None:
        if self.uses_postgres:
            # A managed database has no parent directory, and a serverless host
            # has no writable disk: uploads live in the database there, so a
            # failure to make the directory is not fatal.
            with contextlib.suppress(OSError):
                self.upload_dir.mkdir(parents=True, exist_ok=True)
            return
        for directory in (self.db_path.parent, self.upload_dir):
            directory.mkdir(parents=True, exist_ok=True)


settings = Settings.from_env()
