"""Core datatypes shared by the ingestion and retrieval layers.

Plain dataclasses on purpose: they cross module boundaries and must stay
cheap to construct inside tight loops (thousands of chunks per document).
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

#: One word in any script, shared by the embedder, word search and answerer so they
#: all see the same words. Vowel signs and accents are combining marks, which
#: ``\\w`` leaves out: without them a Hindi word falls apart into consonants.
#: shortcut: Chinese, Japanese and Thai have no spaces, so a phrase counts as one
#: word; use a real segmenter if those languages matter.
_MARKS = "".join(
    char for char in map(chr, range(0x300, 0x10000)) if unicodedata.category(char)[0] == "M"
)
WORD_RE = re.compile(rf"(?:[^\W_]|[{_MARKS}\u200c\u200d])+")


@dataclass
class Page:
    """One logical unit of a source document (a PDF page, an HTML section...)."""

    text: str
    number: int | None = None
    heading: str | None = None


@dataclass
class Chunk:
    """A retrievable slice of a document."""

    text: str
    ordinal: int
    page: int | None = None
    heading: str | None = None
    id: str | None = None
    document_id: str | None = None


@dataclass
class RetrievedChunk:
    """A chunk plus its relevance score and provenance."""

    chunk_id: str
    document_id: str
    document_title: str
    text: str
    ordinal: int = 0
    page: int | None = None
    heading: str | None = None
    #: Dense cosine similarity. This is the value ``MIN_SCORE`` filters on.
    score: float = 0.0
    dense_score: float = 0.0
    lexical_score: float = 0.0
    #: Dense/lexical blend used for *ordering* only; never compared to a floor.
    rank_score: float = 0.0
    #: Second-stage rerank score (see rag/rerank.py).
    rerank_score: float = 0.0


@dataclass
class Usage:
    """Token accounting returned by the LLM provider (best effort).

    ``prompt_tokens`` / ``completion_tokens`` / ``total_tokens`` are the billed
    headline numbers. The rest is what the provider reports *inside* them and
    what was previously dropped on the floor:

    * ``cached_tokens`` -- the part of the prompt served from the provider's
      context cache (``cachedContentTokenCount``); billed at a lower rate, so
      without it a cache-hit rate cannot be computed;
    * ``reasoning_tokens`` -- thinking tokens (``thoughtsTokenCount``), billed
      as output but not part of the visible answer;
    * ``prompt_tokens_details`` -- the per-modality split
      (``promptTokensDetails``), keyed by modality name.
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: str = ""
    cached_tokens: int = 0
    reasoning_tokens: int = 0
    prompt_tokens_details: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        # Deliberately the four keys the API contract pins (see
        # ``test_stream_done_event_contract``): ``cached_tokens`` /
        # ``reasoning_tokens`` / ``prompt_tokens_details`` are attributes for
        # whoever needs the breakdown (cost, cache-hit rate), not extra wire
        # fields. Adding them here would change the documented ``done.usage``
        # shape for every client.
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "model": self.model,
        }


@dataclass
class GeneratedAnswer:
    """Raw model output before guardrails.

    ``degraded`` means the provider could not be used and the extractive
    generator answered instead. ``truncated`` is separate on purpose: the
    provider did answer, but the answer it produced is incomplete (it hit
    ``maxOutputTokens``, the stream dropped mid-answer, or the extractive
    word budget cut a sentence). ``finish_reason`` is the provider's own
    verdict (``STOP``, ``MAX_TOKENS``, ``SAFETY``, ...), kept so a caller can
    tell *why* an answer is short without parsing the text.
    """

    text: str
    usage: Usage = field(default_factory=Usage)
    model: str = ""
    degraded: bool = False
    truncated: bool = False
    finish_reason: str = ""


@dataclass(frozen=True)
class StreamOutcome:
    """How one streamed answer ended: the *return value* of ``Generator.stream``.

    Returned rather than stored on the generator, which every request shares.
    """

    model: str = ""
    degraded: bool = False
    truncated: bool = False


@dataclass
class AnswerResult:
    """What the pipeline hands back to the API layer.

    Everything request-scoped lives here -- including the ids the API must
    return and the retrieval diagnostics -- because the pipeline itself is
    shared by every threadpool thread and must stay stateless.
    """

    answer: str
    contexts: list[RetrievedChunk] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    grounded: bool = True
    degraded: bool = False
    latency_ms: int = 0
    refused: bool = False
    notes: list[str] = field(default_factory=list)
    message_id: str = ""
    conversation_id: str = ""
    retrieval_debug: dict[str, Any] = field(default_factory=dict)
