"""Embedding backends.

Three implementations, all satisfying the :class:`Embedder` protocol and all
guaranteeing **L2-normalised vectors of exactly ``dim`` floats**:

``GeminiEmbedder``
    Calls ``POST /v1beta/models/{model}:embedContent`` over httpx, one text per
    request (that is what the endpoint accepts), sequential batches, retry with
    exponential backoff on 429 and 5xx.

``HashingEmbedder``
    Deterministic, dependency-free, no network. Hashes word and character
    n-gram features into ``dim`` buckets with sublinear term-frequency
    weighting, so it works in CI and offline and still ranks lexically
    similar text highly.

``FallbackEmbedder``
    Wraps ``GeminiEmbedder`` and permanently degrades to ``HashingEmbedder``
    after the first failure. The hashing fallback is constructed with the
    **same** ``dim`` as the primary, but equal dimensionality is *not* what
    makes two vectors comparable: hashing buckets and Gemini embeddings are
    two unrelated vector spaces that happen to share a length, so a cosine
    between one of each is meaningless. Every embedder therefore names its
    space (:attr:`GeminiEmbedder.space`, :attr:`HashingEmbedder.space`), and
    the wrapper refuses to emit vectors from a second space once it has
    already handed out vectors from the first: a mid-index switch is a silent
    corruption, an ``EmbeddingError`` is not (re-ingest to recover).
"""

from __future__ import annotations

import hashlib
import logging
import math
import time
from collections.abc import Iterable
from typing import Any, Protocol, runtime_checkable

import numpy as np

from ..config import Settings
from .sentences import STOPWORDS
from .types import WORD_RE

logger = logging.getLogger(__name__)

__all__ = [
    "Embedder",
    "EmbeddingError",
    "FallbackEmbedder",
    "GeminiEmbedder",
    "HashingEmbedder",
    "get_embedder",
]

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"

#: HTTP statuses worth retrying: rate limiting and transient server errors.
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

MAX_ATTEMPTS = 3
BACKOFF_BASE_SECONDS = 0.5



class EmbeddingError(RuntimeError):
    """Raised when an embedding provider fails permanently.

    ``status`` is the HTTP status that ended the attempt loop, when there was
    one: ``400``-class refusals are the signal that a *batch* request is not
    acceptable and the same texts must be sent one at a time.
    """

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


@runtime_checkable
class Embedder(Protocol):
    """Anything that can turn text into fixed-length, L2-normalised vectors."""

    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document chunks."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query."""
        ...


# --------------------------------------------------------------------------- #
# vector helpers
# --------------------------------------------------------------------------- #
def _fit_dim(vector: np.ndarray, dim: int) -> np.ndarray:
    """Truncate or zero-pad ``vector`` to exactly ``dim`` float32 entries."""
    flat = np.asarray(vector, dtype=np.float32).ravel()
    if flat.size == dim:
        return flat
    if flat.size > dim:
        return flat[:dim].copy()
    padded = np.zeros(dim, dtype=np.float32)
    padded[: flat.size] = flat
    return padded


def _l2_normalise(vector: np.ndarray) -> np.ndarray:
    """Scale ``vector`` to unit length; all-zero vectors stay zero."""
    norm = float(np.linalg.norm(vector))
    if norm == 0.0 or not math.isfinite(norm):
        return np.zeros_like(vector, dtype=np.float32)
    return (vector / norm).astype(np.float32)


def _prepare(vector: Iterable[float] | np.ndarray, dim: int) -> list[float]:
    """Fit + normalise + convert to a plain ``list[float]``."""
    fitted = _fit_dim(np.asarray(list(vector), dtype=np.float32), dim)
    return [float(value) for value in _l2_normalise(fitted)]


def _backoff_seconds(attempt: int) -> float:
    """Exponential backoff: 0.5s, 1s, 2s ..."""
    return BACKOFF_BASE_SECONDS * (2**attempt)


def _space_of(embedder: Any, default: str) -> str:
    """The vector space ``embedder`` produces, or ``default`` when unnamed."""
    space = getattr(embedder, "space", "")
    return str(space) if space else default


def _is_client_refusal(exc: EmbeddingError) -> bool:
    """True when the provider rejected the request itself (4xx, not rate limiting).

    A refused *batch* is worth retrying one text at a time; a 429 or a 5xx is
    not, because the same texts would be refused again N times over.
    """
    status = getattr(exc, "status", None)
    return status is not None and 400 <= int(status) < 500 and int(status) != 429


# --------------------------------------------------------------------------- #
# Gemini
# --------------------------------------------------------------------------- #
class GeminiEmbedder:
    """Google Gemini ``embedContent`` backend."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        dim: int = 768,
        batch_size: int = 32,
        timeout: float = 60.0,
        max_attempts: int = MAX_ATTEMPTS,
        base_url: str = GEMINI_API_BASE,
        client: Any | None = None,
    ) -> None:
        if not api_key:
            raise EmbeddingError("GeminiEmbedder requires an API key")
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._api_key = api_key
        self.model = model
        self.dim = int(dim)
        self.name = "gemini"
        self.batch_size = max(1, int(batch_size))
        self.timeout = float(timeout)
        self.max_attempts = max(1, int(max_attempts))
        self.base_url = base_url.rstrip("/")
        self._client = client
        self._owns_client = client is None

    @property
    def space(self) -> str:
        """Identity of the vector space: changing it invalidates every stored vector."""
        return f"gemini:{self.model}:{self.dim}"

    # -- protocol ---------------------------------------------------------- #
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed ``texts`` using one ``batchEmbedContents`` call per batch.

        The per-text endpoint costs one round trip per chunk, which dominates
        ingestion time on a book-sized document (~0.5 s per chunk). The batch
        endpoint returns the same vectors in a single request.
        """
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            vectors.extend(self._embed_batch(texts[start : start + self.batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        return self._embed_one(text)

    # -- internals --------------------------------------------------------- #
    @property
    def _endpoint(self) -> str:
        return f"{self.base_url}/models/{self.model}:embedContent"

    @property
    def _batch_endpoint(self) -> str:
        return f"{self.base_url}/models/{self.model}:batchEmbedContents"

    def _body(self, text: str) -> dict[str, Any]:
        return {
            "model": f"models/{self.model}",
            "content": {"parts": [{"text": text or " "}]},
            "outputDimensionality": self.dim,
        }

    def _embed_one(self, text: str) -> list[float]:
        payload = self._request(self._body(text))
        values = _extract_values(payload)
        if values is None:
            raise EmbeddingError("embedContent response contained no embedding values")
        return _prepare(values, self.dim)

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed one batch; falls back to per-text calls if the batch is refused."""
        if len(texts) == 1:
            return [self._embed_one(texts[0])]
        try:
            payload = self._request(
                {"requests": [self._body(text) for text in texts]},
                endpoint=self._batch_endpoint,
            )
        except EmbeddingError as exc:
            if not _is_client_refusal(exc):
                raise
            # The batch endpoint refused the request itself (too many requests
            # in one body, an unsupported model, a payload the API will not
            # accept). The per-text endpoint still works, and returning
            # nothing would fail an ingestion that has an obvious way out.
            logger.warning(
                "batchEmbedContents refused (%s); falling back to per-text requests for %d "
                "text(s)",
                exc,
                len(texts),
            )
            return [self._embed_one(text) for text in texts]
        embeddings = payload.get("embeddings") if isinstance(payload, dict) else None
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            logger.warning(
                "batchEmbedContents returned %s embeddings for %d texts; "
                "falling back to per-text requests",
                len(embeddings) if isinstance(embeddings, list) else "no",
                len(texts),
            )
            return [self._embed_one(text) for text in texts]
        return [
            _prepare(item["values"], self.dim)
            if isinstance(item, dict) and isinstance(item.get("values"), list)
            else self._embed_one(text)
            for item, text in zip(embeddings, texts, strict=True)
        ]

    def _request(
        self, body: dict[str, Any], endpoint: str | None = None
    ) -> dict[str, Any]:
        """POST one embedding request, retrying transient failures."""
        target = endpoint or self._endpoint
        headers = {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }
        last_error: str = "unknown error"
        last_status: int | None = None
        for attempt in range(self.max_attempts):
            try:
                client = self._ensure_client()
                response = client.post(
                    target, json=body, headers=headers, timeout=self.timeout
                )
            except Exception as exc:
                last_error = f"transport error: {exc}"
                logger.warning(
                    "embedding transport error (attempt %d/%d): %s",
                    attempt + 1,
                    self.max_attempts,
                    exc,
                )
                if attempt + 1 >= self.max_attempts:
                    break
                time.sleep(_backoff_seconds(attempt))
                continue

            status = int(getattr(response, "status_code", 0))
            if status == 200:
                try:
                    return response.json()
                except ValueError as exc:
                    raise EmbeddingError(f"invalid JSON from embedContent: {exc}") from exc

            last_error = f"HTTP {status}: {_truncate(getattr(response, 'text', ''))}"
            last_status = status or None
            if status in RETRYABLE_STATUS and attempt + 1 < self.max_attempts:
                delay = _backoff_seconds(attempt)
                logger.warning(
                    "embedding request failed with %s, retrying in %.1fs (attempt %d/%d)",
                    status,
                    delay,
                    attempt + 1,
                    self.max_attempts,
                )
                time.sleep(delay)
                continue
            break

        raise EmbeddingError(f"embedContent failed: {last_error}", status=last_status)

    def _ensure_client(self) -> Any:
        if self._client is None:
            import httpx

            self._client = httpx.Client(timeout=self.timeout)
            self._owns_client = True
        return self._client

    def close(self) -> None:
        """Close the underlying httpx client when we created it."""
        client = self._client
        self._client = None
        if client is not None and self._owns_client:
            try:
                client.close()
            except Exception as exc:
                logger.debug("error closing embedding client: %s", exc)


def _extract_values(payload: dict[str, Any]) -> list[float] | None:
    """Pull ``embedding.values`` out of an embedContent response."""
    if not isinstance(payload, dict):
        return None
    embedding = payload.get("embedding")
    if isinstance(embedding, dict):
        values = embedding.get("values")
        if isinstance(values, list):
            return [float(value) for value in values]
    # batchEmbedContents shape, tolerated for forward compatibility
    embeddings = payload.get("embeddings")
    if isinstance(embeddings, list) and embeddings:
        first = embeddings[0]
        if isinstance(first, dict) and isinstance(first.get("values"), list):
            return [float(value) for value in first["values"]]
    return None


def _truncate(text: str, limit: int = 300) -> str:
    text = (text or "").strip().replace("\n", " ")
    return text[:limit]


# --------------------------------------------------------------------------- #
# Hashing (offline)
# --------------------------------------------------------------------------- #
class HashingEmbedder:
    """Deterministic offline embedder based on signed feature hashing.

    Features per token: the token itself (weight 1.0) and the character
    n-grams of ``#token#`` (weight 0.35 each), which gives partial credit for
    morphological variants ("retrieval"/"retrieve"). Bucket counts are mapped
    through ``log1p`` (sublinear tf), then the vector is L2-normalised.
    """

    name = "hashing"

    def __init__(self, dim: int = 256, ngram_sizes: tuple[int, ...] = (3, 4)) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = int(dim)
        self.ngram_sizes = tuple(sorted(int(size) for size in ngram_sizes))
        self._token_weight = 1.0
        self._ngram_weight = 0.35

    @property
    def space(self) -> str:
        """Identity of the vector space: hashing buckets, not embeddings."""
        grams = ",".join(str(size) for size in self.ngram_sizes)
        return f"hashing:{self.dim}:{grams}"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        # Function words match every long passage; left in, they rank a big
        # document above the short one that has the answer.
        words = WORD_RE.findall((text or "").lower())
        return self._vector(" ".join(word for word in words if word not in STOPWORDS) or text)

    # -- internals --------------------------------------------------------- #
    def _vector(self, text: str) -> list[float]:
        buckets = np.zeros(self.dim, dtype=np.float64)
        tokens = WORD_RE.findall((text or "").lower())
        if not tokens:
            return [0.0] * self.dim

        for token in tokens:
            index, sign = self._bucket(token)
            buckets[index] += sign * self._token_weight
            for size in self.ngram_sizes:
                for gram in _char_ngrams(token, size):
                    gram_index, gram_sign = self._bucket(gram)
                    buckets[gram_index] += gram_sign * self._ngram_weight

        weighted = np.sign(buckets) * np.log1p(np.abs(buckets))
        return [float(value) for value in _l2_normalise(weighted.astype(np.float32))]

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest[:4], "little") % self.dim
        sign = 1.0 if digest[4] & 1 else -1.0
        return index, sign


def _char_ngrams(token: str, size: int) -> list[str]:
    """Character n-grams of a padded token, e.g. ``#cat#`` -> ``#ca``, ``cat``..."""
    if size <= 0:
        return []
    padded = f"#{token}#"
    if len(padded) <= size:
        return [padded]
    return [padded[i : i + size] for i in range(len(padded) - size + 1)]


# --------------------------------------------------------------------------- #
# Fallback wrapper
# --------------------------------------------------------------------------- #
class FallbackEmbedder:
    """Use Gemini, degrade permanently to hashing on the first failure.

    ``dim`` is identical on both sides by construction, but that only keeps the
    *lengths* equal: the two backends occupy unrelated vector spaces, so a
    query vector from one is not comparable with a document vector from the
    other. The wrapper therefore tracks which space it has handed out document
    vectors in, and once that is the primary's space it refuses (with
    :class:`EmbeddingError`) to hand out vectors from the fallback's space:
    a cosine across the two spaces is noise, and noise in a retrieval index is
    worse than an error that says to re-ingest.

    Degrading *before* any document vector exists (the usual case: the key is
    missing or the provider is down at start-up) stays a plain availability
    fallback, because then the index only ever contains one space.

    The record is per process; a switch across a restart is handled by
    ``services.reindex``, which compares ``space`` with the one in the database.
    """

    def __init__(
        self,
        primary: Embedder,
        fallback: Embedder | None = None,
        dim: int | None = None,
    ) -> None:
        self._primary = primary
        target_dim = int(dim if dim is not None else getattr(primary, "dim", 0))
        if target_dim <= 0:
            raise ValueError("FallbackEmbedder needs a positive dim")
        self.dim = target_dim
        self._fallback = fallback or HashingEmbedder(dim=target_dim)
        if getattr(self._fallback, "dim", target_dim) != target_dim:
            raise ValueError("fallback embedder must have the same dim as the primary")
        self._primary_space = _space_of(
            primary, f"{getattr(primary, 'name', 'primary')}:{target_dim}"
        )
        self._fallback_space = _space_of(
            self._fallback, f"{getattr(self._fallback, 'name', 'fallback')}:{target_dim}"
        )
        #: The space document vectors have been handed out in, if any.
        self._document_space: str | None = None
        self._space_changed = False
        self._degraded = False
        self._warned = False
        self.model = getattr(primary, "model", "")

    @property
    def space(self) -> str:
        """The vector space vectors are being produced in right now."""
        return self._fallback_space if self._degraded else self._primary_space

    @property
    def primary(self) -> Embedder:
        """The wrapped provider, for work that must fail rather than degrade."""
        return self._primary

    @property
    def primary_space(self) -> str:
        return self._primary_space

    @property
    def space_changed(self) -> bool:
        """True once the fallback would emit vectors into a foreign index."""
        return self._space_changed

    @property
    def name(self) -> str:
        """Primary name, annotated once we have degraded (reported by ``/health``)."""
        primary_name = str(getattr(self._primary, "name", "gemini"))
        return f"{primary_name}+hashing(fallback)" if self._degraded else primary_name

    @property
    def degraded(self) -> bool:
        return self._degraded

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self._reject_a_space_switch()
        if self._degraded:
            vectors = self._fallback.embed_documents(texts)
            self._note_document_space(self._fallback_space)
            return vectors
        try:
            vectors = self._coerce(self._primary.embed_documents(texts), len(texts))
        except Exception as exc:
            self._degrade(exc)
            self._reject_a_space_switch()
            vectors = self._fallback.embed_documents(texts)
            self._note_document_space(self._fallback_space)
            return vectors
        self._note_document_space(self._primary_space)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        self._reject_a_space_switch()
        if self._degraded:
            return self._fallback.embed_query(text)
        try:
            return self._coerce([self._primary.embed_query(text)], 1)[0]
        except Exception as exc:
            self._degrade(exc)
            self._reject_a_space_switch()
            return self._fallback.embed_query(text)

    # -- internals --------------------------------------------------------- #
    def _note_document_space(self, space: str) -> None:
        if self._document_space is None:
            self._document_space = space

    def _reject_a_space_switch(self) -> None:
        """Refuse to mix vector spaces inside one index."""
        if not self._space_changed:
            return
        raise EmbeddingError(
            "vector space changed mid-index: the documents in this index were embedded "
            f"in {self._document_space!r}, but this embedder now produces "
            f"{self._fallback_space!r}. Re-ingest the corpus (or restore the provider) "
            "before embedding or querying again."
        )

    def _coerce(self, vectors: list[list[float]], expected: int) -> list[list[float]]:
        """Guarantee count and dimensionality even if the provider misbehaves."""
        if len(vectors) != expected:
            raise EmbeddingError(
                f"provider returned {len(vectors)} vectors for {expected} inputs"
            )
        return [_prepare(vector, self.dim) for vector in vectors]

    def _degrade(self, exc: Exception) -> None:
        self._degraded = True
        if self._document_space == self._primary_space:
            # Document vectors from the primary space are already in the index;
            # the fallback cannot answer for them without corrupting scores.
            self._space_changed = True
            logger.error(
                "embedding provider failed after the corpus was embedded in %r; the "
                "hashing fallback (%r) is a different vector space, so it will not be "
                "used: re-ingest the corpus to continue (%s: %s)",
                self._primary_space,
                self._fallback_space,
                type(exc).__name__,
                exc,
            )
            self._warned = True
            return
        if not self._warned:
            self._warned = True
            logger.warning(
                "Gemini embeddings unavailable (%s: %s); falling back to the offline "
                "hashing embedder with dim=%d",
                type(exc).__name__,
                exc,
                self.dim,
            )


# --------------------------------------------------------------------------- #
# factory
# --------------------------------------------------------------------------- #
def get_embedder(settings: Settings) -> Embedder:
    """Return the embedder the application should use for this configuration."""
    if settings.gemini_enabled and settings.embeddings == "gemini":
        primary = GeminiEmbedder(
            api_key=settings.gemini_api_key or "",
            model=settings.embed_model,
            dim=settings.embed_dim,
            batch_size=settings.embed_batch_size,
            timeout=settings.request_timeout,
        )
        return FallbackEmbedder(
            primary=primary,
            fallback=HashingEmbedder(dim=settings.embed_dim),
            dim=settings.embed_dim,
        )
    return HashingEmbedder(dim=settings.embed_dim)
