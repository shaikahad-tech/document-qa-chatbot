"""Answer generators: Gemini over REST, plus a genuinely useful offline one.

``GeminiGenerator`` speaks the Gemini REST API directly with httpx:

* ``:generateContent`` for :meth:`GeminiGenerator.generate`
* ``:streamGenerateContent?alt=sse`` for :meth:`GeminiGenerator.stream`

``ExtractiveGenerator`` is not a stub: it selects the best sentences from the
retrieved context by IDF-weighted query-term coverage, prefixes each with the
``[n]`` marker of the context it came from, and refuses when the evidence does
not support an answer. It is what the engine falls back to when there is no API
key or the provider fails, so the product keeps working (honestly,
extractively) offline.

Neither generator raises on provider errors: the Gemini one degrades to the
extractive one and flags ``GeneratedAnswer.degraded``.
"""

from __future__ import annotations

import json
import logging
import math
import queue
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from collections.abc import Generator as Generator_
from typing import Any, Protocol, runtime_checkable

from ..config import DEFAULT_MODELS, Settings
from .chunker import estimate_tokens
from .embeddings import GEMINI_API_BASE, RETRYABLE_STATUS
from .guardrails import REFUSAL
from .intent import is_bare_follow_up, question_chain, search_question
from .overview import AUTHOR, compose_author, compose_summary
from .prompt import build_messages, build_prompt
from .sentences import (
    PLACEHOLDER_RE,
    content_terms,
    drop_repeats,
    has_words,
    is_cut_off,
    is_heading,
    is_ocr_corrupt,
    is_table_scaffolding,
    question_stems,
    split_units,
    stem,
    stems,
    strip_heading,
    topic_terms,
    words,
)
from .types import GeneratedAnswer, RetrievedChunk, StreamOutcome, Usage

logger = logging.getLogger(__name__)

__all__ = [
    "ExtractiveGenerator",
    "GeminiGenerator",
    "Generator",
    "ProviderError",
    "get_generator",
    "turn_options",
]

MAX_ATTEMPTS = 2
#: A model that has not started answering by now gets a rival. Healthy models
#: start in about a second; an overloaded one may never start.
RIVAL_AFTER_SECONDS = 1.2
#: No first word from anyone by now: quote the documents instead of waiting on.
FIRST_TEXT_SECONDS = 7.0
#: Silence this long in the middle of an answer ends it.
STALL_SECONDS = 10.0
#: Requests in flight for one question at most.
MAX_RIVALS = 3
BACKOFF_BASE_SECONDS = 0.5
TEMPERATURE = 0.2
MAX_OUTPUT_TOKENS = 1024
#: Ceiling on a provider-supplied ``Retry-After``. The header is honoured (a
#: 429 asking for 7s used to be re-hit after 0.5s), but never beyond this: one
#: response must not park a request thread indefinitely.
RETRY_AFTER_CAP_SECONDS = 10.0
#: How long a model that is out of quota (or unknown to the API) is passed over
#: when the provider does not say, and the longest it can ask for.
MODEL_SKIP_SECONDS = 600.0
MODEL_SKIP_CAP_SECONDS = 86_400.0
#: Appended to a unit the word budget had to cut, so the answer says so itself
#: instead of looking like a sentence that ended there.
TRUNCATION_MARKER = "\u2026"
#: ``finishReason`` / ``promptFeedback.blockReason`` values that mean the
#: provider withheld the answer rather than producing one.
BLOCKING_FINISH_REASONS: frozenset[str] = frozenset(
    {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"}
)

#: A stated value, as opposed to a digit that happens to be lying around: a
#: number with more than one digit (``300,000``, ``99.5``, ``256``, ``1920``) or
#: a single digit attached to a unit (``8 MB``, ``3 days``). ``t = 0``,
#: ``equations (8)`` and ``mc_2`` are references, not values, and must not be
#: mistaken for the answer to "how much".
_VALUE_RE = re.compile(r"\d[\d,.]*\d|\b\d\s*[%a-z]{2,}", re.IGNORECASE)
#: Phrases that mark a question as asking for a quantity, which is when a
#: number in the sentence is evidence rather than decoration.
_QUANTITY_PHRASES: tuple[str, ...] = (
    "how much",
    "how many",
    "how long",
    "how large",
    "how far",
    "how high",
    "how often",
    "how old",
    "how quickly",
    "how big",
    "what value",
    "what rate",
    "what percentage",
    "what number",
    "what size",
    "what amount",
)
#: Nouns that ask for a value even without a "how much" phrase ("what is the
#: data retention period", "what is the largest payload size").
_VALUE_NOUNS: frozenset[str] = frozenset(
    ["amount", "cost", "count", "duration", "limit", "number", "percent", "percentage",
     "period", "price", "quota", "rate", "ratio", "size", "total", "value"]
)

# --------------------------------------------------------------------------- #
# extractive selection: tuning constants
# --------------------------------------------------------------------------- #
#: Sentences kept in one answer. 3-4 lines is what the study's oracle needs to
#: cover every answerable item, and a longer answer only adds decoys: report §5
#: shows keyword recall falling (0.667 -> 0.590) as the pool of candidate
#: sentences grows, because each extra line is a sentence that echoed one
#: question word.
MAX_ANSWER_SENTENCES = 4
#: Weight of the density term, ``matched terms / sqrt(content words)``.
DENSITY_WEIGHT = 0.10
#: What a question word is worth when the sentence only has another form of it
#: ("flashes" for "flash", "velocity" for "speed"): evidence, but less of it.
#: Any value in 0.1-0.4 gives the same golden-set results; 0.5 loses a q04 keyword.
INFLECTED_WEIGHT = 0.25
#: Additive bonus for a sentence carrying a real number when the question asks
#: for a quantity. It has to outweigh plain term coverage, because the gold
#: sentence usually paraphrases the question while the decoy echoes it: q01's
#: gold ("... a velocity _c_ = 300,000 km./sec.") shares one term with the
#: question and a question-echoing sentence shares four, so coverage alone
#: ranks the gold sixth of twenty candidates in the same context. Measured on
#: both corpora: every value in 0.20-0.75 produces identical answers, and 0.15
#: loses q01, so 0.35 is the middle of the band rather than a tuned edge.
NUMBER_BONUS = 0.35
#: Bonus for a sentence holding what a follow-up newly asks about, so "what about
#: its limits?" is not answered with the best sentences of the earlier question.
FOLLOW_UP_BONUS = 0.5
#: Multiplier for a sentence whose numbers were replaced by OCR placeholders.
OCR_PLACEHOLDER_PENALTY = 0.5
#: Multiplier for a sentence a chunk boundary cut in half. The overlapping
#: chunk usually holds all of it.
CUT_SENTENCE_PENALTY = 0.7
#: Score penalty for a second sentence taken from a context already used, so
#: the best sentence of every context is taken before a second from any one.
CONTEXT_REPEAT_PENALTY = 0.10
#: Weight of the retrieval prior: of two equally worded sentences, the one in
#: the better-ranked context is the better citation.
CONTEXT_PRIOR_WEIGHT = 0.10
#: Refusal floor on the answer's coverage of the question's content words.
#: This is the only threshold that separates the two classes. Measured over
#: three corpora (relativity, the product handbook, a short device manual):
#: every answerable item covers 0.62-1.00 of the question and every
#: unanswerable one 0.38-0.43, so 0.50 refuses with 0.12 of margin each side.
#: Exactly half is refused too: it is what one shared word gives a two-word
#: question ("Why is the sky blue?" against any sentence about the sky).
#:
#: An absolute floor on the retrieval *score* was removed on the same evidence:
#: it is an embedder- and corpus-dependent magnitude (answerable items scored
#: 0.26-0.59 across the three corpora, unanswerable 0.11-0.39 - the ranges
#: overlap completely), so any constant either refuses real answers or none.
#: "Is anything relevant at all" is already the retriever's ``min_score`` job.
MIN_ANSWER_COVERAGE = 0.50
#: Content words a question needs before its coverage is evidence. A question
#: whose only content word is generic ("how is it done?") scores 1.0 against
#: any sentence containing that word, so a one-term question can never clear
#: the floor above: nothing about the match would be specific.
MIN_QUERY_TERMS = 2
#: ... unless the question is plainly about that one word ("what is overage?").
#: The coverage floor then demands the word itself, so nothing is guessed.
_ASKS_ABOUT_ONE_WORD_RE = re.compile(
    r"^\W*(?:what (?:is|are|was|were|about)|how about|who (?:is|was)|define|explain|describe"
    r"|tell me about|can (?:i|we)|(?:is|are) there|what does .{1,40} say about)\b",
    re.IGNORECASE,
)
#: Artefacts a question can ask for. A document often names a channel
#: ("a 24x7 phone line") without ever giving its address, and no amount of
#: lexical overlap notices: h10 scores 0.539 with 0.80 coverage and is still
#: unanswerable. When the question asks for one of these, the answer must
#: actually contain one.
_ANSWER_TYPES: tuple[tuple[re.Pattern[str], re.Pattern[str], str], ...] = (
    (
        re.compile(r"\b(phone|telephone|mobile|hotline|helpline)\b", re.IGNORECASE),
        re.compile(r"\+?\d[\d\s().-]{6,}\d"),
        "a phone number",
    ),
    (
        re.compile(r"\b(e-?mail)\b", re.IGNORECASE),
        re.compile(r"[\w.+-]+@[\w-]+\.[\w.]{2,}"),
        "an email address",
    ),
    (
        re.compile(r"\b(url|web address|endpoint)\b", re.IGNORECASE),
        re.compile(r"https?://\S+"),
        "a URL",
    ),
    (
        re.compile(r"^\W*when\b|\b(what time|which day|opening hours)\b", re.IGNORECASE),
        re.compile(
            r"\b\d{1,2}([:.]\d{2})?\s*(am|pm|a\.m\.|p\.m\.|o'clock)\b|\b\d{1,2}:\d{2}\b"
            r"|\b\d+\s*(second|minute|hour|day|week|month|year|quarter)s?\b"
            r"|\b(daily|weekly|monthly|quarterly|annually|yearly|hourly|nightly|midnight|noon"
            r"|immediately|at once)\b|\b(19|20)\d{2}\b"
            r"|\b(mon|tues|wednes|thurs|fri|satur|sun)day\b|\b(january|february|march|april|may|june"
            r"|july|august|september|october|november|december)\b",
            re.IGNORECASE,
        ),
        "a time or a date",
    ),
    (
        re.compile(r"\b(how much|how many|how long|price|cost|costs|fee|rate)\b", re.IGNORECASE),
        re.compile(r"\d"),
        "a number",
    ),
)


class ProviderError(RuntimeError):
    """A Gemini call failed. ``status`` is the HTTP status, if there was one.

    ``retry_after`` carries the response's ``Retry-After`` header (seconds) so
    the retry loop can wait as long as the provider asked instead of guessing.
    ``quota`` marks a 429 that is a spent quota rather than a short burst.
    """

    def __init__(
        self,
        message: str,
        status: int | None = None,
        retry_after: float | None = None,
        quota: bool = False,
    ) -> None:
        super().__init__(message)
        self.quota = quota
        self.status = status
        self.retry_after = retry_after

    @property
    def retryable(self) -> bool:
        if self.status is None:
            return True  # transport-level problem: assume transient
        return self.status in RETRYABLE_STATUS and not self.quota

    @property
    def model_unavailable(self) -> bool:
        """True when this model will keep failing for a while: pass it over."""
        return self.quota or self.status == 404

    @property
    def another_model_may_work(self) -> bool:
        """False for a network or key problem, which every model shares."""
        return self.model_unavailable or self.status in RETRYABLE_STATUS


@runtime_checkable
class Generator(Protocol):
    """Anything that can turn a question + contexts into an answer.

    The pipeline adds two keyword arguments, and only on the turns that need
    them: ``history`` (earlier ``{"role", "content"}`` messages, when the
    question leans on them) and ``overview`` (the :mod:`.overview` kind, when
    the contexts were chosen from the document instead of by similarity).
    """

    name: str
    model: str

    def generate(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        history: Sequence[Mapping[str, Any]] = (),
        overview: str = "",
    ) -> GeneratedAnswer:
        """Return the whole answer in one shot."""
        ...

    def stream(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        history: Sequence[Mapping[str, Any]] = (),
        overview: str = "",
        whole: bool = False,
    ) -> Generator_[str, None, StreamOutcome | None]:
        """Yield the answer in pieces, then return how it went."""
        ...


def turn_options(
    history: Sequence[Mapping[str, Any]], overview: str, whole: bool = False
) -> dict[str, Any]:
    """The optional :class:`Generator` arguments this turn really needs."""
    options: dict[str, Any] = {}
    if history:
        options["history"] = history
    if overview:
        options["overview"] = overview
    if whole:
        options["whole"] = True
    return options


#: Lines of a short document to show when a short question matches no line.
WHOLE_DOCUMENT_LINES = 10


def _document_lines(contexts: list[RetrievedChunk], max_words: int) -> list[tuple[int, str]]:
    """The opening lines of a document that is small enough to show as it is.

    "What's on the menu?" has one content word, so no amount of lexical
    evidence can clear the floor below -- and refusing is absurd when the whole
    menu is in hand. Showing it is what a person would do.
    """
    lines: list[tuple[int, str]] = []
    used = 0
    for index, context in enumerate(contexts, start=1):
        for unit in split_units(context.text):
            if not has_words(unit):
                continue
            length = len(unit.split())
            if used + length > max_words or len(lines) >= WHOLE_DOCUMENT_LINES:
                return lines
            lines.append((index, unit))
            used += length
    return lines


# --------------------------------------------------------------------------- #
# offline extractive generator
# --------------------------------------------------------------------------- #
class ExtractiveGenerator:
    """Pick the best supporting sentences straight out of the context.

    Selection is IDF-weighted query coverage (a term that is rare in the
    retrieved contexts counts for more than one that is everywhere), plus a
    preference for numbers when the question asks for a quantity, plus a
    retrieval prior, minus a diversity penalty for reusing a context. Every
    selected sentence keeps the ``[n]`` marker of the context it came from, and
    nothing is ever paraphrased: the answer is a set of verbatim sentences.
    """

    name = "extractive"

    def __init__(
        self,
        max_sentences: int = MAX_ANSWER_SENTENCES,
        max_words: int = 180,
    ) -> None:
        self.max_sentences = max(1, int(max_sentences))
        self.max_words = max(20, int(max_words))
        self.model = "extractive"
        self.last_usage = Usage(model=self.model)

    def generate(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        history: Sequence[Mapping[str, Any]] = (),
        overview: str = "",
        whole: bool = False,
    ) -> GeneratedAnswer:
        """Return the top supporting sentences, each with its ``[n]`` marker."""
        text, truncated = self._compose_flagged(question, contexts, history, overview, whole)
        usage = self._usage(question, contexts, text, history, overview)
        self.last_usage = usage
        return GeneratedAnswer(
            text=text,
            usage=usage,
            model=self.model,
            degraded=False,
            truncated=truncated,
        )

    def stream(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        history: Sequence[Mapping[str, Any]] = (),
        overview: str = "",
        whole: bool = False,
    ) -> Generator_[str, None, StreamOutcome]:
        """Stream the same answer word by word."""
        answer, truncated = self._compose_flagged(question, contexts, history, overview, whole)
        self.last_usage = self._usage(question, contexts, answer, history, overview)
        for index, word in enumerate(answer.split(" ")):
            yield word if index == 0 else f" {word}"
        return StreamOutcome(model=self.model, truncated=truncated)

    # -- internals --------------------------------------------------------- #
    def _usage(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        answer: str,
        history: Sequence[Mapping[str, Any]] = (),
        overview: str = "",
    ) -> Usage:
        """Estimate tokens from the prompt that would really be sent.

        The offline path has no provider to report usage, so the prompt is
        measured with the same ``build_prompt`` the Gemini path sends. The
        earlier question-only estimate under-reported the prompt by ~50x
        (report §5).
        """
        prompt_tokens = estimate_tokens(build_prompt(question, contexts, history, overview))
        completion_tokens = estimate_tokens(answer)
        return Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            model=self.model,
        )

    def _compose(self, question: str, contexts: list[RetrievedChunk]) -> str:
        """The answer text only (see :meth:`_compose_flagged`)."""
        return self._compose_flagged(question, contexts)[0]

    def _compose_flagged(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        history: Sequence[Mapping[str, Any]] = (),
        overview: str = "",
        whole: bool = False,
    ) -> tuple[str, bool]:
        """Build the answer, plus whether the word budget cut it short."""
        # "Explain that more" wants what the last answer left out, if anything.
        shown = ""
        if history and is_bare_follow_up(question):
            shown = "\n".join(
                str(message.get("content") or "")
                for message in history
                if message.get("role") == "assistant"
            )
        if overview == AUTHOR:
            return compose_author(contexts) or REFUSAL, False
        if overview:
            text = compose_summary(contexts, shown) or compose_summary(contexts)
            return text or REFUSAL, False

        chain = question_chain(question, history)
        search = search_question(chain)
        asked: set[str] = set()
        if len(chain) > 1 and topic_terms(question):
            asked = question_stems(question)
        answer, truncated = self._extract(search, contexts, shown, asked)
        if answer == REFUSAL and shown:
            answer, truncated = self._extract(search, contexts)
        if answer == REFUSAL and whole and len(question_stems(search)) < MIN_QUERY_TERMS:
            lines = _document_lines(contexts, self.max_words)
            if lines:
                return "\n".join(f"- [{index}] {line}" for index, line in lines), False
        if asked and len(asked & stems(answer)) * 2 <= len(asked):
            # The earlier question alone must not carry "what about its price?".
            logger.info("the answer misses what the follow-up asks about; refusing")
            return REFUSAL, False
        return answer, truncated

    def _extract(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        shown: str = "",
        asked: Set[str] = frozenset(),
    ) -> tuple[str, bool]:
        """The best sentences for one self-contained question, or the refusal."""
        selected, truncated = self._select_flagged(question, contexts, shown, asked)
        if not selected:
            logger.info("extractive generator found no supporting sentence; refusing")
            return REFUSAL, False

        answer = "\n".join(f"- [{index}] {sentence}" for index, sentence in selected)
        if not answer.strip():
            # An empty answer must never be handed on as if it were grounded.
            logger.info("extractive generator composed an empty answer; refusing")
            return REFUSAL, False
        coverage = _coverage(question, " ".join(sentence for _, sentence in selected))
        # One content word is weak evidence on its own, but not when the word
        # itself is in the answer, or when the artefact asked for is there
        # ("when are you open?" answered with opening hours).
        supplied = _asks_for_a_type(question) and not _missing_answer_type(question, answer)
        if len(question_stems(question)) < MIN_QUERY_TERMS and not (
            (_ASKS_ABOUT_ONE_WORD_RE.match(question) and topic_terms(question))
            or (coverage >= 1.0 and topic_terms(question))
            or supplied
        ):
            logger.info(
                "question has fewer than %d content words; refusing instead of guessing",
                MIN_QUERY_TERMS,
            )
            return REFUSAL, False
        if coverage <= MIN_ANSWER_COVERAGE:
            logger.info(
                "answer covers %.2f of the question (<= %.2f); refusing",
                coverage,
                MIN_ANSWER_COVERAGE,
            )
            return REFUSAL, False
        missing = _missing_answer_type(question, answer)
        if missing:
            logger.info("question asks for %s and the context has none; refusing", missing)
            return REFUSAL, False
        return answer, truncated

    def _select(
        self,
        question: str,
        contexts: list[RetrievedChunk],
    ) -> list[tuple[int, str]]:
        """Score every candidate unit against the question and keep the best few."""
        return self._select_flagged(question, contexts)[0]

    def _select_flagged(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        shown: str = "",
        asked: Set[str] = frozenset(),
    ) -> tuple[list[tuple[int, str]], bool]:
        """As :meth:`_select`, also reporting whether the budget cut a unit.

        Sentences already in ``shown`` are left out; those holding the stems in
        ``asked`` are preferred.
        """
        query_terms = question_stems(question)
        if not query_terms or not contexts:
            return [], False

        candidates: list[tuple[int, int, str, set[str]]] = []
        for context_index, context in enumerate(contexts, start=1):
            units = split_units(context.text)
            for position, unit in enumerate(units):
                if is_table_scaffolding(units, position):
                    continue
                sentence = strip_heading(unit)
                if is_heading(sentence) or not has_words(sentence) or sentence in shown:
                    # "[14] Cf." and "p. 27" are fragments, not statements.
                    # They carry query terms by coincidence (a footnote number
                    # matching "14" in "carbon-14") and inflate coverage enough
                    # to defeat the refusal check.
                    continue
                terms = stems(sentence)
                if terms:
                    candidates.append((context_index, position, sentence, terms))
        if not candidates:
            return [], False

        idf = _idf(query_terms, [terms for _, _, _, terms in candidates])
        total_idf = sum(idf.values()) or 1.0
        question_words = words(question)
        wants_number = _asks_for_quantity(question)
        best_context = max(context.score for context in contexts) or 1.0

        scored: list[tuple[float, int, int, str]] = []
        for context_index, position, sentence, terms in candidates:
            matched = query_terms & terms
            if not matched:
                continue
            exact = {stem(word) for word in question_words & words(sentence)}
            score = sum(
                idf[term] * (1.0 if term in exact else INFLECTED_WEIGHT) for term in matched
            ) / total_idf
            score += DENSITY_WEIGHT * len(matched) / (len(terms) ** 0.5)
            if asked:
                score += FOLLOW_UP_BONUS * len(asked & terms) / len(asked)
            if wants_number and _has_value(sentence):
                score += NUMBER_BONUS
            if is_ocr_corrupt(sentence):
                score *= OCR_PLACEHOLDER_PENALTY
            if is_cut_off(sentence):
                score *= CUT_SENTENCE_PENALTY
            score += CONTEXT_PRIOR_WEIGHT * (contexts[context_index - 1].score / best_context)
            scored.append((score, context_index, position, sentence))
        if not scored:
            return [], False

        # Greedy: always take the best remaining sentence, charging every extra
        # sentence from a context already used. The word budget is spent here
        # rather than by truncating the answer afterwards, so a long first
        # sentence can never push the best sentence out of the answer.
        picked: list[tuple[float, int, int, str]] = []
        used: dict[int, int] = {}
        budget = self.max_words
        truncated = False
        while scored and len(picked) < self.max_sentences:
            scored.sort(
                key=lambda item: (
                    -(item[0] - CONTEXT_REPEAT_PENALTY * used.get(item[1], 0)),
                    item[1],
                    item[2],
                )
            )
            best = scored.pop(0)
            length = len(best[3].split())
            if length > budget:
                if picked or budget < 1:
                    # No room left: a later, shorter sentence may still fit.
                    continue
                # The first pick is exempt from nothing: one 5,000-word
                # sentence used to be served whole against a 180-word budget
                # (an OCR'd page or a table flattened without terminators
                # produces exactly that). Cut it on a word boundary and say so.
                best = (best[0], best[1], best[2], _truncate_words(best[3], budget))
                length = len(best[3].split())
                truncated = True
            picked.append(best)
            budget -= length
            used[best[1]] = used.get(best[1], 0) + 1

        picked.sort(key=lambda item: (item[1], item[2]))
        return drop_repeats([(item[1], item[3]) for item in picked]), truncated


def _idf(query_terms: set[str], candidates: list[set[str]]) -> dict[str, float]:
    """Inverse document frequency of each query term over the candidates."""
    total = len(candidates)
    return {
        term: math.log(1.0 + total / (1.0 + sum(1 for terms in candidates if term in terms)))
        for term in query_terms
    }


def _asks_for_quantity(question: str) -> bool:
    """True when the question expects a value as its answer."""
    lowered = (question or "").lower()
    if any(phrase in lowered for phrase in _QUANTITY_PHRASES):
        return True
    return bool(content_terms(question) & _VALUE_NOUNS)


def _truncate_words(text: str, max_words: int) -> str:
    """Cut ``text`` to ``max_words`` words on a word boundary, marking the cut.

    A hard budget with no truncation is not a budget: the first pick was
    exempt, so a 5,000-word unit produced a 30 KB "grounded" answer against
    ``max_words=180``. The ellipsis is what tells the reader (and the caller)
    that the sentence continues past what is quoted.
    """
    words = (text or "").split()
    limit = max(1, int(max_words))
    if len(words) <= limit:
        return text
    return " ".join(words[:limit]) + TRUNCATION_MARKER


def _has_value(sentence: str) -> bool:
    """True when the sentence states a value that survived OCR.

    A placeholder such as ``image048`` contains digits but no value, so
    placeholders are blanked before the test.
    """
    return bool(_VALUE_RE.search(PLACEHOLDER_RE.sub(" ", sentence)))


def _coverage(question: str, answer: str) -> float:
    """Share of the question's content words that appear in the answer.

    A word present only in another form counts half: "united ... stated" must
    not pass for "United States".
    """
    query_terms = question_stems(question)
    if not query_terms:
        return 0.0
    exact = query_terms & {stem(word) for word in words(question) & words(answer)}
    inflected = (query_terms & stems(answer)) - exact
    return (len(exact) + len(inflected) / 2) / len(query_terms)


def _asks_for_a_type(question: str) -> bool:
    """True when the question names an artefact :data:`_ANSWER_TYPES` can check."""
    return any(asks.search(question or "") for asks, _wants, _name in _ANSWER_TYPES)


def _missing_answer_type(question: str, answer: str) -> str:
    """Name the artefact the question asks for that the answer does not contain."""
    for asks, wants, description in _ANSWER_TYPES:
        if asks.search(question or "") and not wants.search(answer):
            return description
    return ""





# --------------------------------------------------------------------------- #
# Gemini
# --------------------------------------------------------------------------- #
class GeminiGenerator:
    """Gemini REST backend with automatic degradation to extraction.

    ``model`` may be a comma-separated list. The first is asked; the others step
    in when it fails or is slow (see :meth:`_race`), and the latest winner is
    asked first next time. A model that is out of quota or unknown is passed
    over for a while.
    """

    name = "gemini"

    def __init__(
        self,
        api_key: str | None,
        model: str = DEFAULT_MODELS,
        timeout: float = 60.0,
        max_attempts: int = MAX_ATTEMPTS,
        base_url: str = GEMINI_API_BASE,
        client: Any | None = None,
        fallback: Generator | None = None,
    ) -> None:
        self._api_key = (api_key or "").strip()
        names = [name.strip() for name in model.split(",") if name.strip()]
        if not names:
            raise ValueError("at least one Gemini model name is required")
        self.models: tuple[str, ...] = tuple(dict.fromkeys(names))
        #: The model that answered last or, after a failure, the next to be tried.
        self.model = self.models[0]
        #: The same models, the most recent winner first.
        self._order = list(self.models)
        #: ``model -> time.monotonic()`` until which it is passed over.
        self._skip_until: dict[str, float] = {}
        self._lock = threading.Lock()
        self.timeout = float(timeout)
        self.max_attempts = max(1, int(max_attempts))
        self.base_url = base_url.rstrip("/")
        self._client = client
        self._owns_client = client is None
        self._fallback: Generator = fallback or ExtractiveGenerator()
        #: Whether the last finished call fell back, for the health probe; a
        #: request reads its own ``GeneratedAnswer`` / ``StreamOutcome``. Written once per call, with
        #: its outcome (see :meth:`_settle`), so a call still in flight on another
        #: thread never shows a half-way value.
        self.degraded = False
        #: True when the answer handed back is incomplete (MAX_TOKENS, a stream
        #: that dropped mid-answer, a word budget that cut a sentence).
        self.truncated = False
        #: The provider's ``finishReason`` / ``promptFeedback.blockReason``.
        self.finish_reason = ""
        self.last_usage = Usage(model=self.model)

    @property
    def enabled(self) -> bool:
        """True when we have a key and may call the provider."""
        return bool(self._api_key)

    # -- public API -------------------------------------------------------- #
    def generate(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        history: Sequence[Mapping[str, Any]] = (),
        overview: str = "",
        whole: bool = False,
    ) -> GeneratedAnswer:
        """Non-streaming completion."""
        self.truncated = False
        self.finish_reason = ""
        if not self.enabled:
            logger.debug("no Gemini API key; using the extractive generator")
            return self._delegate(question, contexts, history, overview, whole, reason="no API key")

        body = self._body(build_messages(question, contexts, history, overview))
        try:
            model, payload = next(self._race(lambda name: iter([self._post_to(name, body)])))
            # Parsed inside the ``try``: a non-numeric ``usageMetadata``
            # (``promptTokenCount: "n/a"``) used to escape as a ValueError from
            # a call that must never raise on a provider error.
            usage = _extract_usage(payload, model)
        except ProviderError as exc:
            return self._delegate(
                question, contexts, history, overview, whole, reason=f"{type(exc).__name__}: {exc}"
            )
        except Exception as exc:
            return self._delegate(
                question, contexts, history, overview, whole, reason=f"{type(exc).__name__}: {exc}"
            )

        finish_reason = _finish_reason(payload)
        if _is_blocked(finish_reason, payload):
            # The provider withheld the answer. Return the refusal rather than
            # whatever fragment came with the block.
            self.finish_reason = finish_reason
            self.last_usage = usage
            self._settle(model=model)
            logger.warning(
                "Gemini withheld the answer (finishReason/blockReason=%s); refusing",
                finish_reason or "unknown",
            )
            return GeneratedAnswer(
                text=REFUSAL,
                usage=usage,
                model=model,
                degraded=False,
                finish_reason=finish_reason,
            )

        text = _extract_text(payload)
        if not text.strip():
            return self._delegate(
                question,
                contexts,
                history,
                overview,
                whole,
                reason=f"empty completion (finishReason={finish_reason or 'none'})",
            )

        truncated = finish_reason == "MAX_TOKENS"
        self.truncated = truncated
        self.finish_reason = finish_reason
        self.last_usage = usage
        self._settle(model=model)
        if truncated:
            logger.warning(
                "Gemini stopped at maxOutputTokens=%d; the answer is truncated",
                MAX_OUTPUT_TOKENS,
            )
        return GeneratedAnswer(
            text=text,
            usage=usage,
            model=model,
            degraded=False,
            truncated=truncated,
            finish_reason=finish_reason,
        )

    def stream(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        history: Sequence[Mapping[str, Any]] = (),
        overview: str = "",
        whole: bool = False,
    ) -> Generator_[str, None, StreamOutcome]:
        """Stream answer deltas. Falls back to extraction on provider failure."""
        if not self.enabled:
            return (yield from self._delegate_stream(question, contexts, history, overview, whole))

        body = self._body(build_messages(question, contexts, history, overview), stream=True)
        headers = self._headers()

        yielded_any = failed = False
        finish_reason = model = ""
        try:
            race = self._race(lambda name: self._stream_payloads(name, body, headers))
            for model, payload in race:
                usage = _extract_usage(payload, model, allow_empty=True)
                if usage is not None:
                    self.last_usage = usage
                finish_reason = _finish_reason(payload) or finish_reason
                text = _extract_text(payload)
                if text:
                    yielded_any = True
                    yield text
        except Exception as exc:
            # The connection died mid-answer: what the caller already has is a
            # fragment, and it used to be handed on as a complete, grounded
            # answer. Flag it instead.
            logger.warning("Gemini stream failed (%s: %s)", type(exc).__name__, exc)
            failed = True
        if yielded_any:
            truncated = failed or finish_reason == "MAX_TOKENS"
            if truncated and not failed:
                logger.warning(
                    "Gemini stream stopped at maxOutputTokens=%d; the answer is truncated",
                    MAX_OUTPUT_TOKENS,
                )
            self.truncated, self.finish_reason = truncated, finish_reason
            self._settle(degraded=failed, model=model)
            return StreamOutcome(model=model, degraded=failed, truncated=truncated)

        # Nothing usable arrived: only comments, an empty body, ``[DONE]``,
        # frames without ``parts``, a SAFETY block, or every frame dropped.
        # An empty answer is a failure, not a healthy one.
        logger.warning("stream produced no text; degrading to the extractive generator")
        return (yield from self._delegate_stream(question, contexts, history, overview, whole))

    def close(self) -> None:
        """Close the httpx client -- but only one this generator created.

        ``close()`` used to null ``_client`` while leaving ``_owns_client``
        False, so the next call built a brand-new real ``httpx.Client`` and an
        injected client (a MockTransport in tests, a pooled client in
        production) was silently lost. A client that was injected belongs to
        the caller: it is neither closed nor forgotten here.
        """
        client = self._client
        if client is None or not self._owns_client:
            return
        self._client = None
        self._owns_client = False
        try:
            client.close()
        except Exception as exc:
            logger.debug("error closing generator client: %s", exc)

    # -- internals --------------------------------------------------------- #
    def _race(
        self, ask: Callable[[str], Iterator[dict[str, Any]]]
    ) -> Iterator[tuple[str, dict[str, Any]]]:
        """``(model, payload)`` from whichever model starts answering first.

        One request goes out. A rival joins when it fails, or when it has said
        nothing for ``RIVAL_AFTER_SECONDS``. The first to produce text wins and
        the others are dropped. Raises when nobody answers in time.
        """
        events: queue.SimpleQueue[tuple[int, str, Any]] = queue.SimpleQueue()
        over = threading.Event()
        winner: int | None = None
        runners: list[str] = []
        running: set[int] = set()
        waiting = self._lineup()
        failure: Exception = ProviderError("every configured model is out of quota")

        def run(number: int, model: str) -> None:
            try:
                for payload in ask(model):
                    if over.is_set() or winner not in (None, number):
                        return
                    events.put((number, "payload", payload))
                events.put((number, "end", None))
            except Exception as exc:
                events.put((number, "error", exc))

        started = time.monotonic()
        next_start = started
        try:
            while winner is None:
                now = time.monotonic()
                if now - started >= FIRST_TEXT_SECONDS:
                    raise ProviderError(f"no answer started within {FIRST_TEXT_SECONDS:.0f}s")
                if not running and not waiting:
                    raise failure
                if waiting and now >= next_start and len(running) < MAX_RIVALS:
                    model = waiting.pop(0)
                    running.add(len(runners))
                    threading.Thread(target=run, args=(len(runners), model), daemon=True).start()
                    runners.append(model)
                    next_start = now + RIVAL_AFTER_SECONDS
                limit = started + FIRST_TEXT_SECONDS
                if not running and next_start >= limit:
                    raise failure  # the only retry left would come too late
                if waiting and len(running) < MAX_RIVALS:
                    limit = min(limit, next_start)
                try:
                    number, kind, value = events.get(timeout=max(0.01, limit - now))
                except queue.Empty:
                    continue
                model = runners[number]
                if kind == "payload":
                    if _extract_text(value) or _is_blocked(_finish_reason(value), value):
                        winner = number
                        self._prefer(model)
                        yield model, value
                    continue
                running.discard(number)
                failure = value or ProviderError(f"{model} sent an empty answer")
                pause = self._note_failure(model, failure)
                if pause is None:
                    waiting = [name for name in waiting if name != model]
                # Another model starts at once; the same one gets a moment.
                same = bool(waiting) and waiting[0] == model
                next_start = time.monotonic() + (pause or 0.0 if same else 0.0)
            while True:
                number, kind, value = events.get(timeout=STALL_SECONDS)
                if number != winner:
                    continue
                if kind == "end":
                    return
                if kind == "error":
                    raise value
                yield runners[number], value
        except queue.Empty:
            raise ProviderError("the answer stalled") from None
        finally:
            over.set()

    def _lineup(self) -> list[str]:
        """The models to ask, in order, each ``max_attempts`` times."""
        now = time.monotonic()
        with self._lock:
            names = [name for name in self._order if self._skip_until.get(name, 0.0) <= now]
        return names * self.max_attempts

    def _prefer(self, model: str) -> None:
        """Ask the latest winner first next time: overload lasts for minutes."""
        with self._lock:
            self._order = [model, *(name for name in self._order if name != model)]

    def _note_failure(self, model: str, exc: Exception) -> float | None:
        """Seconds before asking ``model`` again, or ``None`` to give up on it."""
        logger.warning("%s failed (%s: %s)", model, type(exc).__name__, exc)
        if not isinstance(exc, ProviderError):
            return _retry_delay(0)
        if exc.model_unavailable:
            seconds = min(exc.retry_after or MODEL_SKIP_SECONDS, MODEL_SKIP_CAP_SECONDS)
            with self._lock:
                self._skip_until[model] = time.monotonic() + seconds
            return None
        return _retry_delay(0, exc.retry_after) if exc.retryable else None

    def _settle(self, degraded: bool = False, model: str | None = None) -> None:
        """Publish the outcome of a finished call."""
        with self._lock:
            if model is None:
                # Every model may be waiting: then it is the first one back.
                now = time.monotonic()
                model = min(
                    self.models, key=lambda name: max(now, self._skip_until.get(name, 0.0))
                )
            self.model = model
            self.degraded = degraded

    def _delegate(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        history: Sequence[Mapping[str, Any]],
        overview: str,
        whole: bool,
        reason: str,
    ) -> GeneratedAnswer:
        """Run the extractive fallback and flag the answer as degraded."""
        logger.warning("Gemini generation unavailable (%s); using extraction", reason)
        self._settle(degraded=True)
        fallback = self._fallback.generate(
            question, contexts, **turn_options(history, overview, whole)
        )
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
            truncated=bool(getattr(fallback, "truncated", False)),
        )

    def _delegate_stream(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        history: Sequence[Mapping[str, Any]],
        overview: str,
        whole: bool = False,
    ) -> Generator_[str, None, StreamOutcome]:
        """As :meth:`_delegate`, for a stream nothing has been sent on yet."""
        self.truncated, self.finish_reason = False, ""
        self._settle(degraded=True)
        outcome = yield from self._fallback.stream(
            question, contexts, **turn_options(history, overview, whole)
        )
        return StreamOutcome(
            model=self._fallback.model,
            degraded=True,
            truncated=bool(outcome and outcome.truncated),
        )

    def _headers(self) -> dict[str, str]:
        return {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }

    def _endpoint(self, model: str, stream: bool = False) -> str:
        suffix = ":streamGenerateContent?alt=sse" if stream else ":generateContent"
        return f"{self.base_url}/models/{model}{suffix}"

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

    @staticmethod
    def _tuned(model: str, body: dict[str, Any]) -> dict[str, Any]:
        """``body`` with thinking turned down: it delays the first word, and the
        passages to answer from are already chosen. Older models reject the field."""
        if not model.startswith("gemini-3") and not model.endswith("-latest"):
            return body
        config = {**body["generationConfig"], "thinkingConfig": {"thinkingLevel": "minimal"}}
        return {**body, "generationConfig": config}

    def _post_to(self, model: str, body: dict[str, Any]) -> dict[str, Any]:
        """POST ``:generateContent`` to one model."""
        try:
            response = self._ensure_client().post(
                self._endpoint(model), json=self._tuned(model, body), headers=self._headers(), timeout=self.timeout
            )
        except Exception as exc:
            raise ProviderError(f"transport error: {exc}") from exc
        if int(getattr(response, "status_code", 0)) != 200:
            raise _response_error(response)
        try:
            return response.json()
        except ValueError as exc:
            raise ProviderError(f"invalid JSON from generateContent: {exc}") from exc

    def _stream_payloads(
        self, model: str, body: dict[str, Any], headers: dict[str, str]
    ) -> Iterator[dict[str, Any]]:
        """SSE payloads from one model."""
        with self._ensure_client().stream(
            "POST",
            self._endpoint(model, stream=True),
            json=self._tuned(model, body),
            headers=headers,
            timeout=self.timeout,
        ) as response:
            if int(getattr(response, "status_code", 0)) != 200:
                response.read()
                raise _response_error(response)
            yield from _iter_sse(response.iter_lines())

    def _ensure_client(self) -> Any:
        with self._lock:
            if self._client is None:
                import httpx

                # Connections outlive the pause between two questions.
                limits = httpx.Limits(keepalive_expiry=120)
                self._client = httpx.Client(timeout=self.timeout, limits=limits)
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


def _to_int(value: Any) -> int:
    """Coerce a provider token count to an int, ``0`` on anything unusable.

    ``int()`` alone both crashed and lied: ``int("n/a")`` raised a ValueError
    out of ``generate()`` (which must never raise on a provider error), and
    ``int("3.7")`` raised too. A missing or junk count is reported as 0.
    """
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value) if value == value and abs(value) != float("inf") else 0
    if isinstance(value, str):
        try:
            return int(float(value.strip()))
        except (TypeError, ValueError):
            return 0
    return 0


def _prompt_token_details(metadata: dict[str, Any]) -> dict[str, int]:
    """Per-modality prompt split from ``promptTokensDetails``."""
    details: dict[str, int] = {}
    raw = metadata.get("promptTokensDetails")
    if not isinstance(raw, list):
        return details
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        modality = entry.get("modality")
        key = str(modality).strip().upper() if modality else "TEXT"
        if not key:
            continue
        details[key] = details.get(key, 0) + _to_int(entry.get("tokenCount"))
    return details


def _extract_usage(
    payload: dict[str, Any],
    model: str,
    allow_empty: bool = False,
) -> Usage | None:
    """Parse ``usageMetadata`` into a :class:`Usage`.

    Everything the provider reports is kept, not just the three headline
    counts: cached prompt tokens and thinking tokens are billed (one cheaper,
    one as output) and were being dropped, so a response billed as 100 prompt
    (60 cached) + 10 candidates + 40 thoughts was reported as 110 tokens.
    """
    metadata = payload.get("usageMetadata") if isinstance(payload, dict) else None
    if not isinstance(metadata, dict):
        return None if allow_empty else Usage(model=model)
    prompt_tokens = _to_int(metadata.get("promptTokenCount"))
    completion_tokens = _to_int(metadata.get("candidatesTokenCount"))
    reasoning_tokens = _to_int(metadata.get("thoughtsTokenCount"))
    cached_tokens = _to_int(metadata.get("cachedContentTokenCount"))
    total_tokens = _to_int(metadata.get("totalTokenCount")) or (
        prompt_tokens + completion_tokens + reasoning_tokens
    )
    return Usage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        model=model,
        cached_tokens=cached_tokens,
        reasoning_tokens=reasoning_tokens,
        prompt_tokens_details=_prompt_token_details(metadata),
    )


def _finish_reason(payload: dict[str, Any]) -> str:
    """The provider's own verdict on why generation stopped (``""`` if none)."""
    if not isinstance(payload, dict):
        return ""
    candidates = payload.get("candidates")
    if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict):
        reason = candidates[0].get("finishReason")
        if isinstance(reason, str) and reason.strip():
            return reason.strip().upper()
    feedback = payload.get("promptFeedback")
    if isinstance(feedback, dict):
        reason = feedback.get("blockReason")
        if isinstance(reason, str) and reason.strip():
            return reason.strip().upper()
    return ""


def _is_blocked(finish_reason: str, payload: dict[str, Any]) -> bool:
    """True when the provider withheld the answer instead of producing one."""
    if finish_reason in BLOCKING_FINISH_REASONS:
        return True
    feedback = payload.get("promptFeedback") if isinstance(payload, dict) else None
    if isinstance(feedback, dict):
        reason = feedback.get("blockReason")
        if isinstance(reason, str) and reason.strip():
            return True
    return False


#: ``"retryDelay": "34s"`` in the body's ``RetryInfo``.
_RETRY_DELAY_RE = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"')


def _response_error(response: Any) -> ProviderError:
    """A non-200 response as a :class:`ProviderError`.

    Gemini sends 429 for bursts and for spent quotas alike; only the body tells
    them apart, and it is also where the retry delay usually is.
    """
    status = int(getattr(response, "status_code", 0))
    text = str(getattr(response, "text", "") or "")
    delay = _RETRY_DELAY_RE.search(text)
    return ProviderError(
        f"HTTP {status}: {_truncate(text)}",
        status=status,
        retry_after=_retry_after(response) or (float(delay[1]) if delay else None),
        quota=status == 429 and "quota" in text.lower(),
    )


def _retry_after(response: Any) -> float | None:
    """The ``Retry-After`` delay in seconds, or None (HTTP-dates are ignored)."""
    try:
        headers = getattr(response, "headers", None)
        raw = headers.get("retry-after") if headers is not None else None
    except Exception:
        return None
    if raw is None:
        return None
    try:
        seconds = float(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return seconds if seconds > 0 else None


def _retry_delay(attempt: int, retry_after: float | None = None) -> float:
    """Backoff for ``attempt``, never shorter than the provider asked for.

    A ``retry-after: 7`` response used to be retried after 0.5s, which re-hit a
    rate-limited key immediately and then degraded. The header is honoured, up
    to :data:`RETRY_AFTER_CAP_SECONDS`.
    """
    delay = BACKOFF_BASE_SECONDS * (2**attempt)
    if retry_after and retry_after > 0:
        delay = max(delay, min(float(retry_after), RETRY_AFTER_CAP_SECONDS))
    return delay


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
