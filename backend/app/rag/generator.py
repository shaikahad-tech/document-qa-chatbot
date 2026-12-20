"""Answer generators: Gemini over REST, plus a genuinely useful offline one.

``GeminiGenerator`` speaks the Gemini REST API directly with httpx:

* ``:generateContent`` for :meth:`GeminiGenerator.generate`
* ``:streamGenerateContent?alt=sse`` for :meth:`GeminiGenerator.stream`

``ExtractiveGenerator`` is not a stub: it selects the best sentences from the
retrieved context by query-term overlap, prefixes each with the ``[n]`` marker
of the context it came from, and refuses when nothing overlaps. It is what the
engine falls back to when there is no API key or the provider fails, so the
product keeps working (honestly, extractively) offline.

Neither generator raises on provider errors: the Gemini one degrades to the
extractive one and flags ``GeneratedAnswer.degraded``.
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Iterator
from typing import Any, Protocol, runtime_checkable

from ..config import Settings
from .embeddings import GEMINI_API_BASE, RETRYABLE_STATUS
from .guardrails import REFUSAL
from .prompt import build_messages
from .types import GeneratedAnswer, RetrievedChunk, Usage

logger = logging.getLogger(__name__)

__all__ = [
    "ExtractiveGenerator",
    "GeminiGenerator",
    "Generator",
    "ProviderError",
    "get_generator",
]

MAX_ATTEMPTS = 3
BACKOFF_BASE_SECONDS = 0.5
TEMPERATURE = 0.2
MAX_OUTPUT_TOKENS = 1024

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
#: A sentence is only "complete" if it ends with terminal punctuation.
_SENTENCE_END_RE = re.compile(r"[.!?][\"'\)\]]?$")
_WHITESPACE_RE = re.compile(r"\s+")

STOPWORDS: frozenset[str] = frozenset(
    ["a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by", "can", "cannot", "could", "did", "do", "does", "doing", "don't", "down", "during", "each", "few", "for", "from", "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you", "your", "yours", "yourself", "yourselves"]
)


class ProviderError(RuntimeError):
    """A Gemini call failed. ``status`` is the HTTP status, if there was one."""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status

    @property
    def retryable(self) -> bool:
        if self.status is None:
            return True  # transport-level problem: assume transient
        return self.status in RETRYABLE_STATUS


@runtime_checkable
class Generator(Protocol):
    """Anything that can turn a question + contexts into an answer."""

    name: str
    model: str

    def generate(self, question: str, contexts: list[RetrievedChunk]) -> GeneratedAnswer:
        """Return the whole answer in one shot."""
        ...

    def stream(self, question: str, contexts: list[RetrievedChunk]) -> Iterator[str]:
        """Yield the answer in pieces."""
        ...


# --------------------------------------------------------------------------- #
# offline extractive generator
# --------------------------------------------------------------------------- #
class ExtractiveGenerator:
    """Pick the best supporting sentences straight out of the context."""

    name = "extractive"

    def __init__(self, max_sentences: int = 3, max_words: int = 180) -> None:
        self.max_sentences = max(1, int(max_sentences))
        self.max_words = max(20, int(max_words))
        self.model = "extractive"

    def generate(self, question: str, contexts: list[RetrievedChunk]) -> GeneratedAnswer:
        """Return the top supporting sentences, each with its ``[n]`` marker."""
        text = self._compose(question, contexts)
        usage = Usage(
            prompt_tokens=_estimate(question),
            completion_tokens=_estimate(text),
            total_tokens=_estimate(question) + _estimate(text),
            model=self.model,
        )
        return GeneratedAnswer(text=text, usage=usage, model=self.model, degraded=False)

    def stream(self, question: str, contexts: list[RetrievedChunk]) -> Iterator[str]:
        """Stream the same answer word by word."""
        answer = self._compose(question, contexts)
        for index, word in enumerate(answer.split(" ")):
            yield word if index == 0 else f" {word}"

    # -- internals --------------------------------------------------------- #
    def _compose(self, question: str, contexts: list[RetrievedChunk]) -> str:
        selected = self._select(question, contexts)
        if not selected:
            logger.info("extractive generator found no supporting sentence; refusing")
            return REFUSAL
        lines = [f"- [{index}] {sentence}" for index, sentence in selected]
        answer = "\n".join(lines)
        return _truncate_words(answer, self.max_words)

    def _select(
        self,
        question: str,
        contexts: list[RetrievedChunk],
    ) -> list[tuple[int, str]]:
        """Score every sentence against the question and keep the best few."""
        query_terms = _terms(question)
        if not query_terms:
            return []

        scored: list[tuple[float, int, int, str]] = []
        seen: set[str] = set()
        for context_index, context in enumerate(contexts, start=1):
            for position, sentence in enumerate(_sentences(context.text)):
                fingerprint = _WHITESPACE_RE.sub(" ", sentence.lower()).strip()
                if fingerprint in seen:
                    continue
                sentence_terms = _terms(sentence)
                if not sentence_terms:
                    continue
                overlap = query_terms & sentence_terms
                if not overlap:
                    continue
                coverage = len(overlap) / len(query_terms)
                density = len(overlap) / (len(sentence_terms) ** 0.5)
                score = coverage + 0.15 * density
                seen.add(fingerprint)
                scored.append((score, context_index, position, sentence))

        if not scored:
            return []
        scored.sort(key=lambda item: (-item[0], item[1], item[2]))
        return [(item[1], item[3]) for item in scored[: self.max_sentences]]


def _sentences(text: str) -> list[str]:
    """Split into sentences, preferring ones that were not cut by a chunk edge.

    Chunk boundaries slice sentences in half, and a fragment like "The speed of"
    is useless as a quotation. Complete sentences are used when any exist; a
    chunk that is a single unterminated fragment is still usable, so it is
    returned as-is rather than being silently dropped.
    """
    cleaned = _WHITESPACE_RE.sub(" ", (text or "").replace("\n", " ")).strip()
    if not cleaned:
        return []
    parts = [part.strip() for part in _SENTENCE_RE.split(cleaned) if part.strip()]
    complete = [
        part
        for part in parts
        if _SENTENCE_END_RE.search(part)
        and len(part.split()) >= 3
        # a lowercase opener means the chunk started mid-sentence
        and (part[0].isupper() or part[0].isdigit())
    ]
    return complete or parts


def _terms(text: str) -> set[str]:
    """Content terms of ``text`` (stopwords removed, falls back to all terms)."""
    tokens = _TOKEN_RE.findall((text or "").lower())
    content = {token for token in tokens if token not in STOPWORDS and len(token) > 1}
    return content or set(tokens)


def _truncate_words(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]).rstrip(",;:") + " ..."


def _estimate(text: str) -> int:
    if not text:
        return 0
    return max(1, len(text) // 4)


# --------------------------------------------------------------------------- #
# Gemini
# --------------------------------------------------------------------------- #
class GeminiGenerator:
    """Gemini REST backend with automatic degradation to extraction."""

    name = "gemini"

    def __init__(
        self,
        api_key: str | None,
        model: str = "gemini-flash-latest",
        timeout: float = 60.0,
        max_attempts: int = MAX_ATTEMPTS,
        base_url: str = GEMINI_API_BASE,
        client: Any | None = None,
        fallback: Generator | None = None,
    ) -> None:
        self._api_key = (api_key or "").strip()
        self.model = model
        self.timeout = float(timeout)
        self.max_attempts = max(1, int(max_attempts))
        self.base_url = base_url.rstrip("/")
        self._client = client
        self._owns_client = client is None
        self._fallback: Generator = fallback or ExtractiveGenerator()
        self.degraded = False
        self.last_usage = Usage(model=model)

    @property
    def enabled(self) -> bool:
        """True when we have a key and may call the provider."""
        return bool(self._api_key)

    # -- public API -------------------------------------------------------- #
    def generate(self, question: str, contexts: list[RetrievedChunk]) -> GeneratedAnswer:
        """Non-streaming completion."""
        if not self.enabled:
            logger.debug("no Gemini API key; using the extractive generator")
            return self._delegate(question, contexts, reason="no API key")

        body = self._body(build_messages(question, contexts))
        try:
            payload = self._post(body)
        except ProviderError as exc:
            return self._delegate(question, contexts, reason=f"{type(exc).__name__}: {exc}")
        except Exception as exc:
            return self._delegate(question, contexts, reason=f"{type(exc).__name__}: {exc}")

        text = _extract_text(payload)
        if not text.strip():
            return self._delegate(question, contexts, reason="empty completion")

        usage = _extract_usage(payload, self.model)
        self.last_usage = usage
        return GeneratedAnswer(text=text, usage=usage, model=self.model, degraded=False)

    def stream(self, question: str, contexts: list[RetrievedChunk]) -> Iterator[str]:
        """Stream answer deltas. Falls back to extraction on provider failure."""
        if not self.enabled:
            yield from self._fallback.stream(question, contexts)
            return

        body = self._body(build_messages(question, contexts), stream=True)
        headers = self._headers()
        yielded_any = False

        for attempt in range(self.max_attempts):
            try:
                client = self._ensure_client()
                with client.stream(
                    "POST",
                    self._endpoint(stream=True),
                    json=body,
                    headers=headers,
                    timeout=self.timeout,
                ) as response:
                    status = int(getattr(response, "status_code", 0))
                    if status != 200:
                        response.read()
                        raise ProviderError(
                            f"streamGenerateContent returned HTTP {status}", status=status
                        )
                    for payload in _iter_sse(response.iter_lines()):
                        usage = _extract_usage(payload, self.model, allow_empty=True)
                        if usage is not None:
                            self.last_usage = usage
                        text = _extract_text(payload)
                        if text:
                            yielded_any = True
                            yield text
                return
            except Exception as exc:
                retryable = not isinstance(exc, ProviderError) or exc.retryable
                if yielded_any:
                    logger.warning(
                        "streaming failed after partial output (%s: %s); stopping",
                        type(exc).__name__,
                        exc,
                    )
                    return
                if retryable and attempt + 1 < self.max_attempts:
                    delay = BACKOFF_BASE_SECONDS * (2**attempt)
                    logger.warning(
                        "stream request failed (%s), retrying in %.1fs (attempt %d/%d)",
                        exc,
                        delay,
                        attempt + 1,
                        self.max_attempts,
                    )
                    time.sleep(delay)
                    continue
                logger.warning(
                    "streaming unavailable (%s: %s); degrading to the extractive generator",
                    type(exc).__name__,
                    exc,
                )
                break

        self.degraded = True
        yield from self._fallback.stream(question, contexts)

    def close(self) -> None:
        """Close the httpx client if we created it."""
        client = self._client
        self._client = None
        if client is not None and self._owns_client:
            try:
                client.close()
            except Exception as exc:
                logger.debug("error closing generator client: %s", exc)

    # -- internals --------------------------------------------------------- #
    def _delegate(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        reason: str,
    ) -> GeneratedAnswer:
        """Run the extractive fallback and flag the answer as degraded."""
        if not self.degraded:
            logger.warning("Gemini generation unavailable (%s); using extraction", reason)
        self.degraded = True
        fallback = self._fallback.generate(question, contexts)
        return GeneratedAnswer(
            text=fallback.text,
            usage=Usage(
                prompt_tokens=fallback.usage.prompt_tokens,
                completion_tokens=fallback.usage.completion_tokens,
                total_tokens=fallback.usage.total_tokens,
                model=fallback.model,
            ),
            model=fallback.model,
            degraded=True,
        )

    def _headers(self) -> dict[str, str]:
        return {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }

    def _endpoint(self, stream: bool = False) -> str:
        suffix = ":streamGenerateContent?alt=sse" if stream else ":generateContent"
        return f"{self.base_url}/models/{self.model}{suffix}"

    def _body(self, messages: list[dict], stream: bool = False) -> dict[str, Any]:
        """Translate role/content messages into a Gemini request body."""
        system_parts: list[dict[str, str]] = []
        contents: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role", "user")
            content = str(message.get("content", ""))
            if role == "system":
                system_parts.append({"text": content})
                continue
            contents.append(
                {
                    "role": "model" if role == "assistant" else "user",
                    "parts": [{"text": content}],
                }
            )
        body: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": TEMPERATURE,
                "maxOutputTokens": MAX_OUTPUT_TOKENS,
            },
        }
        if system_parts:
            body["systemInstruction"] = {"parts": system_parts}
        return body

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        """POST ``:generateContent`` with retry on 429/5xx."""
        last_error = "unknown error"
        for attempt in range(self.max_attempts):
            try:
                client = self._ensure_client()
                response = client.post(
                    self._endpoint(stream=False),
                    json=body,
                    headers=self._headers(),
                    timeout=self.timeout,
                )
            except Exception as exc:
                last_error = f"transport error: {exc}"
                if attempt + 1 < self.max_attempts:
                    time.sleep(BACKOFF_BASE_SECONDS * (2**attempt))
                    continue
                raise ProviderError(last_error) from exc

            status = int(getattr(response, "status_code", 0))
            if status == 200:
                try:
                    return response.json()
                except ValueError as exc:
                    raise ProviderError(f"invalid JSON from generateContent: {exc}") from exc

            last_error = f"HTTP {status}: {_truncate(getattr(response, 'text', ''))}"
            if status in RETRYABLE_STATUS and attempt + 1 < self.max_attempts:
                delay = BACKOFF_BASE_SECONDS * (2**attempt)
                logger.warning(
                    "generateContent failed with %s, retrying in %.1fs (attempt %d/%d)",
                    status,
                    delay,
                    attempt + 1,
                    self.max_attempts,
                )
                time.sleep(delay)
                continue
            raise ProviderError(last_error, status=status)

        raise ProviderError(last_error)

    def _ensure_client(self) -> Any:
        if self._client is None:
            import httpx

            self._client = httpx.Client(timeout=self.timeout)
            self._owns_client = True
        return self._client


# --------------------------------------------------------------------------- #
# response parsing
# --------------------------------------------------------------------------- #
def _extract_text(payload: dict[str, Any]) -> str:
    """Join the text parts of the first candidate."""
    if not isinstance(payload, dict):
        return ""
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return ""
    first = candidates[0]
    if not isinstance(first, dict):
        return ""
    content = first.get("content")
    if not isinstance(content, dict):
        return ""
    parts = content.get("parts")
    if not isinstance(parts, list):
        return ""
    pieces: list[str] = []
    for part in parts:
        if not isinstance(part, dict):
            continue
        if part.get("thought"):
            continue
        text = part.get("text")
        if isinstance(text, str):
            pieces.append(text)
    return "".join(pieces)


def _extract_usage(
    payload: dict[str, Any],
    model: str,
    allow_empty: bool = False,
) -> Usage | None:
    """Parse ``usageMetadata`` into a :class:`Usage`."""
    metadata = payload.get("usageMetadata") if isinstance(payload, dict) else None
    if not isinstance(metadata, dict):
        return None if allow_empty else Usage(model=model)
    prompt_tokens = int(metadata.get("promptTokenCount") or 0)
    completion_tokens = int(metadata.get("candidatesTokenCount") or 0)
    total_tokens = int(metadata.get("totalTokenCount") or 0) or (
        prompt_tokens + completion_tokens
    )
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        model=model,
    )


def _iter_sse(lines: Any) -> Iterator[dict[str, Any]]:
    """Yield JSON payloads from an SSE line stream."""
    for line in lines:
        if isinstance(line, bytes):
            line = line.decode("utf-8", errors="replace")
        stripped = str(line).strip()
        if not stripped or stripped.startswith(":"):
            continue
        if not stripped.startswith("data:"):
            continue
        payload = stripped[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            parsed = json.loads(payload)
        except json.JSONDecodeError:
            logger.debug("skipping unparsable SSE payload: %s", _truncate(payload, 120))
            continue
        if isinstance(parsed, dict):
            yield parsed


def _truncate(text: str, limit: int = 300) -> str:
    return (text or "").strip().replace("\n", " ")[:limit]


# --------------------------------------------------------------------------- #
# factory
# --------------------------------------------------------------------------- #
def get_generator(settings: Settings) -> Generator:
    """Return the generator for this configuration."""
    if settings.gemini_enabled:
        return GeminiGenerator(
            api_key=settings.gemini_api_key,
            model=settings.llm_model,
            timeout=settings.request_timeout,
        )
    return ExtractiveGenerator()
