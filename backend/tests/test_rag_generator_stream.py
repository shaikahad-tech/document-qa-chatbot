"""Gemini generator: streaming, ``finishReason``, usage and retry behaviour.

Every test here pins one finding of ``guardrail-audit.md`` (7-21, generator
layer) and fails on the generator as it was audited:

* a stream that ends with no text returned nothing and claimed to be healthy;
* a mid-stream drop returned a fragment as a complete, grounded answer;
* ``finishReason`` was never read, so a ``MAX_TOKENS`` truncation looked like a
  finished answer;
* ``self.degraded`` was sticky, so one transient failure tainted every later
  streamed answer;
* ``Retry-After`` was ignored, so a rate-limited key was re-hit after 0.5s;
* usage dropped ``cachedContentTokenCount`` / ``thoughtsTokenCount`` /
  ``promptTokensDetails``;
* ``close()`` orphaned an injected client and rebuilt a real one.

Offline throughout: ``httpx.MockTransport``, no API key, no network.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from app.rag import generator as generator_module
from app.rag.generator import (
    RETRY_AFTER_CAP_SECONDS,
    ExtractiveGenerator,
    GeminiGenerator,
)
from app.rag.guardrails import REFUSAL
from app.rag.types import RetrievedChunk

QUESTION = "What does special relativity say about the speed of light?"

CONTEXT_TEXT = (
    "Special relativity states that the speed of light in vacuum is the same for "
    "all observers, independent of the motion of source and observer."
)

SSE_HEADERS = {"content-type": "text/event-stream"}

GOOD_SSE = (
    'data: {"candidates":[{"content":{"parts":[{"text":"Light "}]}}]}\n\n'
    'data: {"candidates":[{"content":{"parts":[{"text":"is constant [1]."}]}}],'
    '"usageMetadata":{"promptTokenCount":8,"candidatesTokenCount":4,'
    '"totalTokenCount":12}}\n\n'
)


def _context(score: float = 0.9, index: int = 0) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"chunk-{index}",
        document_id="doc-1",
        document_title="Relativity",
        text=CONTEXT_TEXT,
        ordinal=index,
        page=12,
        heading="Special relativity",
        score=score,
        dense_score=score,
        lexical_score=0.5,
    )


def _generator(handler: Any) -> GeminiGenerator:
    """A GeminiGenerator wired to a mock transport (no key, no network)."""
    return GeminiGenerator(
        api_key="test-key",
        model="gemini-test",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )


def _sse(handler_body: str) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=handler_body, headers=SSE_HEADERS)

    return handler


def _json(payload: dict[str, Any]) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    return handler


@pytest.fixture(autouse=True)
def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Record retry delays instead of waiting them out."""
    slept: list[float] = []
    monkeypatch.setattr(generator_module.time, "sleep", lambda seconds: slept.append(seconds))
    return slept


# --------------------------------------------------------------------------- #
# finding 7 — a stream that ends with no text is a failure, not an answer
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "body",
    [
        pytest.param(": keep-alive\n\n", id="only-comments"),
        pytest.param("", id="empty-body"),
        pytest.param("data: [DONE]\n\n", id="done-only"),
        pytest.param('data: {"candidates":[{"content":{"parts":[]}}]}\n\n', id="no-parts"),
        pytest.param('data: {"candidates":[{"content":{}}]}\n\n', id="no-content"),
        pytest.param(
            'data: {"candidates":[{"finishReason":"SAFETY"}]}\n\n',
            id="safety-no-parts",
        ),
        pytest.param(
            '{"candidates":[{"content":{"parts":[{"text":"no data prefix"}]}}]}\n\n',
            id="bare-json-no-data-prefix",
        ),
        pytest.param("data: {not json\n\n", id="unparsable-frame"),
    ],
)
def test_a_stream_with_no_text_falls_back_and_is_degraded(body: str) -> None:
    """Only comments / empty / ``[DONE]`` / no ``parts`` -> nothing was streamed.

    The contract is "on failure the Gemini generator falls back to
    ``ExtractiveGenerator``"; an empty answer reported ``degraded=False``
    before, so any caller other than ``pipeline.stream_answer`` (which patches
    it with its own fallback) got a blank answer marked healthy.
    """
    generator = _generator(_sse(body))
    contexts = [_context()]

    streamed = "".join(generator.stream(QUESTION, contexts))

    assert generator.degraded is True
    assert streamed.strip()
    assert streamed == "".join(ExtractiveGenerator().stream(QUESTION, contexts))


# --------------------------------------------------------------------------- #
# finding 8 — a mid-stream drop must not be served as a complete answer
# --------------------------------------------------------------------------- #
def test_a_mid_stream_drop_is_flagged_as_truncated() -> None:
    """One good frame then ``httpx.ReadTimeout`` used to give 'Light is ' as complete."""

    class DroppingStream(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            yield b'data: {"candidates":[{"content":{"parts":[{"text":"Light is "}]}}]}\n\n'
            raise httpx.ReadTimeout("connection dropped")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, stream=DroppingStream(), headers=SSE_HEADERS)

    generator = _generator(handler)

    streamed = "".join(generator.stream(QUESTION, [_context()]))

    assert streamed == "Light is "
    # the pipeline reads these attributes to mark the ``done`` frame
    assert generator.truncated is True
    assert generator.degraded is True


# --------------------------------------------------------------------------- #
# finding 9 — finishReason / promptFeedback must be inspected
# --------------------------------------------------------------------------- #
def test_a_max_tokens_answer_is_reported_as_truncated() -> None:
    """``maxOutputTokens=1024`` makes a mid-sentence stop routine, not exotic."""
    payload = {
        "candidates": [
            {
                "content": {"parts": [{"text": "Light is 300,"}]},
                "finishReason": "MAX_TOKENS",
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 40,
            "candidatesTokenCount": 1024,
            "totalTokenCount": 1064,
        },
    }
    generator = _generator(_json(payload))

    answer = generator.generate(QUESTION, [_context()])

    assert answer.text == "Light is 300,"
    assert answer.truncated is True
    assert answer.finish_reason == "MAX_TOKENS"
    assert answer.degraded is False
    # surfaced on the generator too, for the streaming ``done`` frame
    assert generator.truncated is True
    assert generator.finish_reason == "MAX_TOKENS"


def test_a_complete_answer_is_not_flagged_as_truncated() -> None:
    payload = {
        "candidates": [
            {
                "content": {"parts": [{"text": "Light is constant [1]."}]},
                "finishReason": "STOP",
            }
        ]
    }
    generator = _generator(_json(payload))

    answer = generator.generate(QUESTION, [_context()])

    assert answer.text == "Light is constant [1]."
    assert answer.truncated is False
    assert answer.finish_reason == "STOP"


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        pytest.param(
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Light is 300"}]},
                        "finishReason": "SAFETY",
                    }
                ]
            },
            "SAFETY",
            id="candidate-safety",
        ),
        pytest.param(
            {
                "candidates": [
                    {
                        "content": {"parts": [{"text": "Light is 300"}]},
                        "finishReason": "RECITATION",
                    }
                ]
            },
            "RECITATION",
            id="candidate-recitation",
        ),
        pytest.param(
            {"promptFeedback": {"blockReason": "SAFETY"}},
            "SAFETY",
            id="prompt-feedback-block",
        ),
        pytest.param(
            {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}},
            "PROHIBITED_CONTENT",
            id="prompt-feedback-prohibited",
        ),
    ],
)
def test_a_withheld_answer_returns_the_refusal(payload: dict[str, Any], reason: str) -> None:
    """A safety/recitation stop is not an answer, and must not be passed on as one."""
    generator = _generator(_json(payload))

    answer = generator.generate(QUESTION, [_context()])

    assert answer.text == REFUSAL
    assert answer.finish_reason == reason
    assert answer.degraded is False


# --------------------------------------------------------------------------- #
# finding 17 — ``degraded`` is per call, not sticky
# --------------------------------------------------------------------------- #
def test_degraded_is_reset_by_the_next_stream() -> None:
    """One transient 500 used to make every later streamed answer 'degraded'."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] <= 3:  # every attempt of the first call fails
            return httpx.Response(503, json={"error": {"message": "unavailable"}})
        return httpx.Response(200, text=GOOD_SSE, headers=SSE_HEADERS)

    generator = _generator(handler)
    contexts = [_context()]

    first = "".join(generator.stream(QUESTION, contexts))
    assert generator.degraded is True
    assert first  # the extractive fallback answered

    second = "".join(generator.stream(QUESTION, contexts))
    assert second == "Light is constant [1]."
    assert generator.degraded is False
    assert generator.truncated is False


def test_degraded_is_reset_by_the_next_generate() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] <= 3:
            return httpx.Response(500, json={"error": {"message": "boom"}})
        return httpx.Response(
            200, json={"candidates": [{"content": {"parts": [{"text": "ok [1]."}]}}]}
        )

    generator = _generator(handler)

    assert generator.generate(QUESTION, [_context()]).degraded is True
    assert generator.degraded is True

    answer = generator.generate(QUESTION, [_context()])
    assert answer.text == "ok [1]."
    assert answer.degraded is False
    assert generator.degraded is False


# --------------------------------------------------------------------------- #
# finding 18 — Retry-After is honoured (and capped)
# --------------------------------------------------------------------------- #
def test_retry_after_is_honoured(_no_sleep: list[float]) -> None:
    """``retry-after: 7`` used to be retried after 0.5s, re-hitting the key."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                429,
                json={"error": {"message": "rate limited"}},
                headers={"retry-after": "7"},
            )
        return httpx.Response(
            200, json={"candidates": [{"content": {"parts": [{"text": "ok [1]."}]}}]}
        )

    generator = _generator(handler)

    answer = generator.generate(QUESTION, [_context()])

    assert answer.text == "ok [1]."
    assert answer.degraded is False
    assert _no_sleep == [pytest.approx(7.0)]


def test_retry_after_is_capped(_no_sleep: list[float]) -> None:
    """A provider asking for an hour must not park the request thread for an hour."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                429,
                json={"error": {"message": "rate limited"}},
                headers={"retry-after": "3600"},
            )
        return httpx.Response(
            200, json={"candidates": [{"content": {"parts": [{"text": "ok [1]."}]}}]}
        )

    generator = _generator(handler)

    generator.generate(QUESTION, [_context()])

    assert _no_sleep == [pytest.approx(RETRY_AFTER_CAP_SECONDS)]


def test_retry_after_is_honoured_on_the_stream_path(_no_sleep: list[float]) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                429,
                json={"error": {"message": "rate limited"}},
                headers={"retry-after": "4"},
            )
        return httpx.Response(200, text=GOOD_SSE, headers=SSE_HEADERS)

    generator = _generator(handler)

    streamed = "".join(generator.stream(QUESTION, [_context()]))

    assert streamed == "Light is constant [1]."
    assert _no_sleep == [pytest.approx(4.0)]


def test_a_junk_retry_after_falls_back_to_the_backoff(_no_sleep: list[float]) -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(
                429,
                json={"error": {"message": "rate limited"}},
                headers={"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"},
            )
        return httpx.Response(
            200, json={"candidates": [{"content": {"parts": [{"text": "ok [1]."}]}}]}
        )

    generator = _generator(handler)

    generator.generate(QUESTION, [_context()])

    assert _no_sleep == [pytest.approx(0.5)]  # BACKOFF_BASE_SECONDS, unchanged


# --------------------------------------------------------------------------- #
# finding 19 — usage keeps what the provider reported inside the totals
# --------------------------------------------------------------------------- #
def test_usage_keeps_cached_and_thinking_tokens() -> None:
    """Billed as 100 prompt (60 cached) + 10 candidates + 40 thoughts, not 110."""
    payload = {
        "candidates": [{"content": {"parts": [{"text": "ok [1]."}]}, "finishReason": "STOP"}],
        "usageMetadata": {
            "promptTokenCount": 100,
            "candidatesTokenCount": 10,
            "thoughtsTokenCount": 40,
            "cachedContentTokenCount": 60,
            "promptTokensDetails": [
                {"modality": "TEXT", "tokenCount": 80},
                {"modality": "IMAGE", "tokenCount": 20},
            ],
        },
    }
    generator = _generator(_json(payload))

    usage = generator.generate(QUESTION, [_context()]).usage

    assert usage.prompt_tokens == 100
    assert usage.completion_tokens == 10
    assert usage.cached_tokens == 60
    assert usage.reasoning_tokens == 40
    assert usage.prompt_tokens_details == {"TEXT": 80, "IMAGE": 20}
    # no totalTokenCount: prompt + candidates + thoughts, i.e. what is billed
    assert usage.total_tokens == 150


def test_usage_prefers_the_provider_total() -> None:
    payload = {
        "candidates": [{"content": {"parts": [{"text": "ok [1]."}]}}],
        "usageMetadata": {
            "promptTokenCount": 100,
            "candidatesTokenCount": 10,
            "thoughtsTokenCount": 40,
            "totalTokenCount": 151,
        },
    }
    generator = _generator(_json(payload))

    usage = generator.generate(QUESTION, [_context()]).usage

    assert usage.total_tokens == 151
    assert usage.reasoning_tokens == 40


def test_a_non_numeric_usage_field_does_not_raise() -> None:
    """``int("n/a")`` used to escape ``generate()`` as a ValueError (HTTP 500)."""
    payload = {
        "candidates": [{"content": {"parts": [{"text": "hi [1]"}]}}],
        "usageMetadata": {"promptTokenCount": "n/a", "candidatesTokenCount": "3.7"},
    }
    generator = _generator(_json(payload))

    answer = generator.generate(QUESTION, [_context()])

    assert answer.text == "hi [1]"
    assert answer.usage.prompt_tokens == 0
    assert answer.usage.completion_tokens == 3


# --------------------------------------------------------------------------- #
# finding 20 — close() must not orphan an injected client
# --------------------------------------------------------------------------- #
def test_close_keeps_an_injected_client() -> None:
    """``close()`` nulled ``_client`` but left ``_owns_client`` False."""
    client = httpx.Client(
        transport=httpx.MockTransport(
            _json({"candidates": [{"content": {"parts": [{"text": "ok [1]."}]}}]})
        )
    )
    generator = GeminiGenerator(api_key="k", model="m", client=client)

    generator.close()

    assert generator._owns_client is False
    assert generator._ensure_client() is client
    # and the injected client still works afterwards
    assert generator.generate(QUESTION, [_context()]).text == "ok [1]."


def test_close_is_safe_without_a_client() -> None:
    generator = GeminiGenerator(api_key="k", model="m")

    generator.close()
    generator.close()

    assert generator._client is None
