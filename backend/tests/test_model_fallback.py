"""LLM_MODEL as an ordered list: which model is asked, skipped and reported."""

from __future__ import annotations

import json
import threading
import time

import httpx
import pytest
from app.config import Settings
from app.rag import generator as module
from app.rag.generator import MODEL_SKIP_SECONDS, GeminiGenerator, get_generator
from app.rag.prompt import SYSTEM_PROMPT
from app.rag.types import RetrievedChunk

CONTEXTS = [RetrievedChunk("c", "d", "Doc", "Light is propagated at a constant velocity.", score=0.9)]
QUESTION = "How is light propagated?"
QUOTA = (429, {"error": {"message": "You exceeded your current quota"}})
BURST = (429, {"error": {"message": "Too many requests"}})
MISSING = (404, {"error": {"message": "model not found"}})
BUSY = (503, {"error": {"message": "overloaded"}})
OK = (200, {"candidates": [{"content": {"parts": [{"text": "ok [1]."}]}}]})


class _Api:
    """Scripted replies per model; the last one repeats."""

    def __init__(self, **replies) -> None:
        self.replies = {name: list(items) for name, items in replies.items()}
        self.calls: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        model = request.url.path.split("/models/")[1].split(":")[0]
        self.calls.append(model)
        script = self.replies[model]
        status, payload = script.pop(0) if len(script) > 1 else script[0]
        if status == 200 and "stream" in request.url.path:
            return httpx.Response(200, text=f"data: {json.dumps(payload)}\n\n")
        return httpx.Response(status, json=payload)

    def generator(self) -> GeminiGenerator:
        client = httpx.Client(transport=httpx.MockTransport(self))
        return GeminiGenerator("key", model="a, b", client=client)


@pytest.fixture
def clock(monkeypatch):
    """Controls the skip window, and records the sleeps instead of sleeping."""
    state = {"now": 1000.0, "slept": []}
    monkeypatch.setattr(module.time, "monotonic", lambda: state["now"])
    monkeypatch.setattr(module.time, "sleep", state["slept"].append)
    return state


@pytest.fixture(params=["generate", "stream"])
def ask(request):
    def run(generator: GeminiGenerator) -> str:
        if request.param == "stream":
            return "".join(generator.stream(QUESTION, CONTEXTS))
        return generator.generate(QUESTION, CONTEXTS).text

    return run


@pytest.mark.parametrize("failure", [QUOTA, MISSING])
def test_an_unavailable_model_is_passed_over_for_a_while(ask, clock, failure) -> None:
    api = _Api(a=[failure], b=[OK])
    generator = api.generator()

    assert ask(generator) == ask(generator) == "ok [1]."
    assert api.calls == ["a", "b", "b"]
    assert clock["slept"] == []
    assert (generator.model, generator.degraded) == ("b", False)

    assert set(generator._lineup()) == {"b"}
    clock["now"] += MODEL_SKIP_SECONDS + 1
    assert set(generator._lineup()) == {"a", "b"}


def test_the_server_decides_how_long_to_wait(ask, clock) -> None:
    status, payload = QUOTA
    payload = {"error": {**payload["error"], "details": [{"retryDelay": "34s"}]}}
    api = _Api(a=[(status, payload), OK], b=[OK])
    generator = api.generator()
    ask(generator)
    clock["now"] += 33
    assert "a" not in generator._lineup()
    clock["now"] += 2
    assert "a" in generator._lineup()


def test_a_lone_model_is_asked_once_more_after_a_burst(ask, monkeypatch) -> None:
    monkeypatch.setattr(module, "BACKOFF_BASE_SECONDS", 0.01)
    api = _Api(a=[BURST, OK])
    client = httpx.Client(transport=httpx.MockTransport(api))
    assert ask(GeminiGenerator("key", model="a", client=client)) == "ok [1]."
    assert api.calls == ["a", "a"]


def test_a_busy_model_gives_way_at_once_and_the_winner_goes_first_next_time(ask) -> None:
    api = _Api(a=[BUSY], b=[OK])
    generator = api.generator()
    assert ask(generator) == ask(generator) == "ok [1]."
    assert api.calls == ["a", "b", "b"]


def test_a_silent_model_is_raced_by_the_next_one(ask, monkeypatch) -> None:
    monkeypatch.setattr(module, "RIVAL_AFTER_SECONDS", 0.05)
    release = threading.Event()
    api = _Api(a=[OK], b=[OK])

    def handler(request: httpx.Request) -> httpx.Response:
        if "/a:" in request.url.path:
            release.wait(5)
        return api(request)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    generator = GeminiGenerator("key", model="a, b", client=client)
    started = time.monotonic()
    assert ask(generator) == "ok [1]."
    assert time.monotonic() - started < 1
    assert (generator.model, generator.degraded) == ("b", False)
    release.set()


def test_when_nobody_answers_the_documents_are_quoted_in_time(ask, monkeypatch) -> None:
    monkeypatch.setattr(module, "RIVAL_AFTER_SECONDS", 0.02)
    monkeypatch.setattr(module, "FIRST_TEXT_SECONDS", 0.2)
    release = threading.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        release.wait(5)
        return httpx.Response(503)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    generator = GeminiGenerator("key", model="a, b", client=client)
    started = time.monotonic()
    assert "constant velocity" in ask(generator)
    assert generator.degraded and time.monotonic() - started < 1
    release.set()


def test_degraded_follows_the_last_call(ask, clock) -> None:
    api = _Api(a=[QUOTA, OK], b=[QUOTA])
    generator = api.generator()
    assert "constant velocity" in ask(generator)
    assert generator.degraded is True
    assert "constant velocity" in ask(generator)
    assert api.calls == ["a", "b"]  # nothing left to ask, so nothing was asked

    clock["now"] += MODEL_SKIP_SECONDS + 1
    assert ask(generator) == "ok [1]."
    assert (generator.model, generator.degraded) == ("a", False)


def test_a_call_in_flight_does_not_change_degraded(clock) -> None:
    entered, release = threading.Event(), threading.Event()
    api = _Api(a=[QUOTA], b=[QUOTA])
    generator = api.generator()
    generator.generate(QUESTION, CONTEXTS)
    clock["now"] += MODEL_SKIP_SECONDS + 1
    api.replies["a"] = [OK]

    def slow(model, body):
        entered.set()
        release.wait(5)
        return OK[1]

    generator._post_to = slow
    thread = threading.Thread(target=generator.generate, args=(QUESTION, CONTEXTS))
    thread.start()
    assert entered.wait(5) and generator.degraded is True
    release.set()
    thread.join(5)
    assert generator.degraded is False


def test_no_model_switch_after_text_was_streamed(clock) -> None:
    class _Dying(httpx.SyncByteStream):
        def __iter__(self):
            yield b'data: {"candidates":[{"content":{"parts":[{"text":"Half"}]}}]}\n\n'
            raise httpx.ReadError("gone")

    calls = []

    def handler(request):
        calls.append(request.url.path)
        return httpx.Response(200, stream=_Dying())

    generator = GeminiGenerator(
        "key", model="a,b", client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    assert "".join(generator.stream(QUESTION, CONTEXTS)) == "Half"
    assert len(calls) == 1 and generator.degraded and generator.truncated


def test_the_answer_names_the_model_that_wrote_it(clock) -> None:
    answer = _Api(a=[QUOTA], b=[OK]).generator().generate(QUESTION, CONTEXTS)
    assert (answer.model, answer.usage.model, answer.degraded) == ("b", "b", False)


def test_the_default_starts_with_a_fast_model() -> None:
    generator = get_generator(Settings(gemini_api_key="key"))
    assert len(generator.models) == 3
    assert generator.model == "gemini-flash-lite-latest"
    with pytest.raises(ValueError, match="model"):
        GeminiGenerator("key", model=" , ")


def test_the_prompt_rules_out_latex_and_lost_pictures() -> None:
    assert "LaTeX" in SYSTEM_PROMPT and "image009" in SYSTEM_PROMPT
