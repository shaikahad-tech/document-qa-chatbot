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
import re
import time
from collections.abc import Iterator
from typing import Any, Protocol, runtime_checkable

from ..config import Settings
from .chunker import estimate_tokens
from .embeddings import GEMINI_API_BASE, RETRYABLE_STATUS
from .guardrails import REFUSAL
from .prompt import build_messages, build_prompt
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
#: Ceiling on a provider-supplied ``Retry-After``. The header is honoured (a
#: 429 asking for 7s used to be re-hit after 0.5s), but never beyond this: one
#: response must not park a request thread indefinitely.
RETRY_AFTER_CAP_SECONDS = 10.0
#: Appended to a unit the word budget had to cut, so the answer says so itself
#: instead of looking like a sentence that ended there.
TRUNCATION_MARKER = "\u2026"
#: ``finishReason`` / ``promptFeedback.blockReason`` values that mean the
#: provider withheld the answer rather than producing one.
BLOCKING_FINISH_REASONS: frozenset[str] = frozenset(
    {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"}
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")
#: Chunk text has already had its newlines collapsed, so a markdown table row
#: is recognised by its shape: a row ends with ``|`` and the next row starts
#: with ``|``, and ``| |`` occurs nowhere else (cells are separated by
#: ``| word``). Splitting there is what turns a table row into a candidate.
_TABLE_ROW_RE = re.compile(r"(?<=\|)\s+(?=\|)")
#: Split after a terminator, keeping a closing quote or bracket that
#: follows it: the whitespace is the only thing consumed, so nothing the
#: document said is thrown away.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|(?<=[.!?][\"')\]])\s+")
#: OCR replaced a formula or a number with a placeholder token: the value the
#: sentence was carrying is gone, so the sentence cannot answer a question
#: about it.
_PLACEHOLDER_RE = re.compile(r"\bimage\d{2,}\b", re.IGNORECASE)
#: A stated value, as opposed to a digit that happens to be lying around: a
#: number with more than one digit (``300,000``, ``99.5``, ``256``, ``1920``) or
#: a single digit attached to a unit (``8 MB``, ``3 days``). ``t = 0``,
#: ``equations (8)`` and ``mc_2`` are references, not values, and must not be
#: mistaken for the answer to "how much".
_VALUE_RE = re.compile(r"\d[\d,.]*\d|\b\d\s*[%a-z]{2,}", re.IGNORECASE)
#: A markdown table's rule row. A rule row is *only* pipes, spaces, colons and
#: hyphens (at least one hyphen), and the leading pipe is optional: a perfectly
#: valid table written as ``Plan | Seats`` / ``--- | ---`` has none, and
#: requiring one let the header row into the candidate pool.
_TABLE_RULE_RE = re.compile(r"^\|?[\s:|-]*-[\s:|-]*$")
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

STOPWORDS: frozenset[str] = frozenset(
    ["a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by", "can", "cannot", "could", "did", "do", "does", "doing", "don't", "down", "during", "each", "few", "for", "from", "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you", "your", "yours", "yourself", "yourselves"]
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
#: Additive bonus for a sentence carrying a real number when the question asks
#: for a quantity. It has to outweigh plain term coverage, because the gold
#: sentence usually paraphrases the question while the decoy echoes it: q01's
#: gold ("... a velocity _c_ = 300,000 km./sec.") shares one term with the
#: question and a question-echoing sentence shares four, so coverage alone
#: ranks the gold sixth of twenty candidates in the same context. Measured on
#: both corpora: every value in 0.20-0.75 produces identical answers, and 0.15
#: loses q01, so 0.35 is the middle of the band rather than a tuned edge.
NUMBER_BONUS = 0.35
#: Multiplier for a sentence whose numbers were replaced by OCR placeholders.
OCR_PLACEHOLDER_PENALTY = 0.5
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
)


class ProviderError(RuntimeError):
    """A Gemini call failed. ``status`` is the HTTP status, if there was one.

    ``retry_after`` carries the response's ``Retry-After`` header (seconds) so
    the retry loop can wait as long as the provider asked instead of guessing.
    """

    def __init__(
        self,
        message: str,
        status: int | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after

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

    def generate(self, question: str, contexts: list[RetrievedChunk]) -> GeneratedAnswer:
        """Return the top supporting sentences, each with its ``[n]`` marker."""
        text, truncated = self._compose_flagged(question, contexts)
        usage = self._usage(question, contexts, text)
        self.last_usage = usage
        return GeneratedAnswer(
            text=text,
            usage=usage,
            model=self.model,
            degraded=False,
            truncated=truncated,
        )

    def stream(self, question: str, contexts: list[RetrievedChunk]) -> Iterator[str]:
        """Stream the same answer word by word."""
        answer, _truncated = self._compose_flagged(question, contexts)
        self.last_usage = self._usage(question, contexts, answer)
        for index, word in enumerate(answer.split(" ")):
            yield word if index == 0 else f" {word}"

    # -- internals --------------------------------------------------------- #
    def _usage(
        self,
        question: str,
        contexts: list[RetrievedChunk],
        answer: str,
    ) -> Usage:
        """Estimate tokens from the prompt that would really be sent.

        The offline path has no provider to report usage, so the prompt is
        measured with the same ``build_prompt`` the Gemini path sends. The
        earlier question-only estimate under-reported the prompt by ~50x
        (report §5).
        """
        prompt_tokens = estimate_tokens(build_prompt(question, contexts))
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
    ) -> tuple[str, bool]:
        """Build the answer, plus whether the word budget cut it short."""
        selected, truncated = self._select_flagged(question, contexts)
        if not selected:
            logger.info("extractive generator found no supporting sentence; refusing")
            return REFUSAL, False

        answer = "\n".join(f"- [{index}] {sentence}" for index, sentence in selected)
        if not answer.strip():
            # An empty answer must never be handed on as if it were grounded.
            logger.info("extractive generator composed an empty answer; refusing")
            return REFUSAL, False
        coverage = _coverage(question, " ".join(sentence for _, sentence in selected))
        if len(_terms(question)) < MIN_QUERY_TERMS:
            logger.info(
                "question has fewer than %d content words; refusing instead of guessing",
                MIN_QUERY_TERMS,
            )
            return REFUSAL, False
        if coverage < MIN_ANSWER_COVERAGE:
            logger.info(
                "answer covers %.2f of the question (< %.2f); refusing",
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
    ) -> tuple[list[tuple[int, str]], bool]:
        """As :meth:`_select`, also reporting whether the budget cut a unit."""
        query_terms = _terms(question)
        if not query_terms or not contexts:
            return [], False

        candidates: list[tuple[int, int, str, set[str]]] = []
        for context_index, context in enumerate(contexts, start=1):
            units = _sentences(context.text)
            for position, sentence in enumerate(units):
                if _is_table_scaffolding(units, position):
                    continue
                if not _has_words(sentence):
                    # "[14] Cf." and "p. 27" are fragments, not statements.
                    # They carry query terms by coincidence (a footnote number
                    # matching "14" in "carbon-14") and inflate coverage enough
                    # to defeat the refusal check.
                    continue
                terms = _terms(sentence)
                if terms:
                    candidates.append((context_index, position, sentence, terms))
        if not candidates:
            return [], False

        idf = _idf(query_terms, [terms for _, _, _, terms in candidates])
        total_idf = sum(idf.values()) or 1.0
        wants_number = _asks_for_quantity(question)
        best_context = max(context.score for context in contexts) or 1.0

        scored: list[tuple[float, int, int, str]] = []
        for context_index, position, sentence, terms in candidates:
            matched = query_terms & terms
            if not matched:
                continue
            score = sum(idf[term] for term in matched) / total_idf
            score += DENSITY_WEIGHT * len(matched) / (len(terms) ** 0.5)
            if wants_number and _has_value(sentence):
                score += NUMBER_BONUS
            if _is_ocr_corrupt(sentence):
                score *= OCR_PLACEHOLDER_PENALTY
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
        return _drop_repeats([(item[1], item[3]) for item in picked]), truncated


def _sentences(text: str) -> list[str]:
    """Split context text into candidate units, never dropping text.

    A unit is a sentence or a markdown table row. Both a line break and a
    sentence terminator end a unit. Chunk text arrives with its newlines
    already collapsed, so a row is recognised by its pipe shape as well.
    Nothing is discarded for starting with punctuation, a lowercase letter or a
    ``[Note]`` marker: the earlier "must start with a capital or a digit" rule
    threw away 27.4% of the corpus (384 of 1,400 candidates, 5,647 words -
    report §2, G-a), including every table row and every sentence a chunk
    boundary had cut in half.
    """
    units: list[str] = []
    for line in (text or "").splitlines():
        cleaned = _WHITESPACE_RE.sub(" ", line).strip()
        if not cleaned:
            continue
        for piece in _TABLE_ROW_RE.split(cleaned):
            piece = piece.strip()
            if not piece:
                continue
            if piece.startswith("|"):
                row, _, rest = piece.rpartition("|")
                if not rest.strip():
                    units.append(piece)  # a row with nothing glued after it
                    continue
                if row.strip():
                    units.append(f"{row.strip()} |")
                piece = rest.strip()
            units.extend(part.strip() for part in _SENTENCE_RE.split(piece) if part.strip())
    return units


def _terms(text: str) -> set[str]:
    """Content terms of ``text`` (stopwords removed, falls back to all terms)."""
    tokens = _TOKEN_RE.findall((text or "").lower())
    content = {token for token in tokens if token not in STOPWORDS and len(token) > 1}
    return content or set(tokens)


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
    return bool(_terms(question) & _VALUE_NOUNS)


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


def _is_table_scaffolding(units: list[str], position: int) -> bool:
    """True for a table's rule row and for the header row that precedes it.

    Column labels ("| Plan | Seats included | ... |") match a question about a
    plan better than the row holding the numbers does, so a header left in the
    candidate pool wins the contest and answers with a list of column names.

    Both shapes are recognised whether or not the row starts with a pipe: the
    previous rule required ``^\\|...\\|$``, so a table written as
    ``Plan | Seats | Quota`` / ``--- | --- | ---`` had neither a rule row nor a
    header, and the column labels were served as the answer.
    """
    if _TABLE_RULE_RE.match(units[position]):
        return True
    return position + 1 < len(units) and bool(_TABLE_RULE_RE.match(units[position + 1]))


def _has_value(sentence: str) -> bool:
    """True when the sentence states a value that survived OCR.

    A placeholder such as ``image048`` contains digits but no value, so
    placeholders are blanked before the test.
    """
    return bool(_VALUE_RE.search(_PLACEHOLDER_RE.sub(" ", sentence)))


def _is_ocr_corrupt(sentence: str) -> bool:
    """True when the sentence lost the value it was carrying to OCR."""
    return len(_PLACEHOLDER_RE.findall(sentence)) > 1 or bool(_PLACEHOLDER_RE.match(sentence))


def _coverage(question: str, answer: str) -> float:
    """Share of the question's content words that appear in the answer."""
    query_terms = _terms(question)
    if not query_terms:
        return 0.0
    return len(query_terms & _terms(answer)) / len(query_terms)


def _has_words(sentence: str) -> bool:
    """True when a candidate unit contains a real word (3+ letters)."""
    return any(len(token) >= 3 and token.isalpha() for token in _TOKEN_RE.findall(sentence.lower()))


def _missing_answer_type(question: str, answer: str) -> str:
    """Name the artefact the question asks for that the answer does not contain."""
    for asks, wants, description in _ANSWER_TYPES:
        if asks.search(question or "") and not wants.search(answer):
            return description
    return ""


def _drop_repeats(selected: list[tuple[int, str]]) -> list[tuple[int, str]]:
    """Drop a sentence that another selected sentence already quotes.

    Overlapping chunks quote the same sentence twice, and the second copy is
    usually cut short by the chunk boundary, so containment is not enough: a
    shared opening of eight words is treated as the same sentence too.
    """
    kept: list[tuple[int, str]] = []
    seen: list[str] = []
    for index, sentence in selected:
        normalised = _WHITESPACE_RE.sub(" ", sentence.lower()).strip()
        opening = " ".join(normalised.split()[:8])
        if any(
            normalised in other or other in normalised or opening in other
            for other in seen
        ):
            continue
        seen.append(normalised)
        kept.append((index, sentence))
    return kept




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
        #: True only for the call in flight: reset at the top of ``generate``
        #: and ``stream`` so one transient failure cannot taint every later
        #: answer (the pipeline reads this attribute, not the per-answer flag).
        self.degraded = False
        #: True when the answer handed back is incomplete (MAX_TOKENS, a stream
        #: that dropped mid-answer, a word budget that cut a sentence).
        self.truncated = False
        #: The provider's ``finishReason`` / ``promptFeedback.blockReason``.
        self.finish_reason = ""
        self.last_usage = Usage(model=model)

    @property
    def enabled(self) -> bool:
        """True when we have a key and may call the provider."""
        return bool(self._api_key)

    # -- public API -------------------------------------------------------- #
    def generate(self, question: str, contexts: list[RetrievedChunk]) -> GeneratedAnswer:
        """Non-streaming completion."""
        self.degraded = False
        self.truncated = False
        self.finish_reason = ""
        if not self.enabled:
            logger.debug("no Gemini API key; using the extractive generator")
            return self._delegate(question, contexts, reason="no API key")

        body = self._body(build_messages(question, contexts))
        try:
            payload = self._post(body)
            # Parsed inside the ``try``: a non-numeric ``usageMetadata``
            # (``promptTokenCount: "n/a"``) used to escape as a ValueError from
            # a call that must never raise on a provider error.
            usage = _extract_usage(payload, self.model)
        except ProviderError as exc:
            return self._delegate(question, contexts, reason=f"{type(exc).__name__}: {exc}")
        except Exception as exc:
            return self._delegate(question, contexts, reason=f"{type(exc).__name__}: {exc}")

        finish_reason = _finish_reason(payload)
        if _is_blocked(finish_reason, payload):
            # The provider withheld the answer. Return the refusal rather than
            # whatever fragment came with the block.
            self.finish_reason = finish_reason
            self.last_usage = usage
            logger.warning(
                "Gemini withheld the answer (finishReason/blockReason=%s); refusing",
                finish_reason or "unknown",
            )
            return GeneratedAnswer(
                text=REFUSAL,
                usage=usage,
                model=self.model,
                degraded=False,
                finish_reason=finish_reason,
            )

        text = _extract_text(payload)
        if not text.strip():
            return self._delegate(
                question,
                contexts,
                reason=f"empty completion (finishReason={finish_reason or 'none'})",
            )

        truncated = finish_reason == "MAX_TOKENS"
        self.truncated = truncated
        self.finish_reason = finish_reason
        self.last_usage = usage
        if truncated:
            logger.warning(
                "Gemini stopped at maxOutputTokens=%d; the answer is truncated",
                MAX_OUTPUT_TOKENS,
            )
        return GeneratedAnswer(
            text=text,
            usage=usage,
            model=self.model,
            degraded=False,
            truncated=truncated,
            finish_reason=finish_reason,
        )

    def stream(self, question: str, contexts: list[RetrievedChunk]) -> Iterator[str]:
        """Stream answer deltas. Falls back to extraction on provider failure."""
        self.degraded = False
        self.truncated = False
        self.finish_reason = ""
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
                            f"streamGenerateContent returned HTTP {status}",
                            status=status,
                            retry_after=_retry_after(response),
                        )
                    for payload in _iter_sse(response.iter_lines()):
                        usage = _extract_usage(payload, self.model, allow_empty=True)
                        if usage is not None:
                            self.last_usage = usage
                        finish_reason = _finish_reason(payload)
                        if finish_reason:
                            self.finish_reason = finish_reason
                        text = _extract_text(payload)
                        if text:
                            yielded_any = True
                            yield text
                break
            except Exception as exc:
                retryable = not isinstance(exc, ProviderError) or exc.retryable
                if yielded_any:
                    # The connection died mid-answer: what the caller already
                    # has is a fragment, and it used to be handed on as a
                    # complete, grounded answer. Flag it instead.
                    logger.warning(
                        "streaming failed after partial output (%s: %s); "
                        "flagging the answer as truncated",
                        type(exc).__name__,
                        exc,
                    )
                    self.degraded = True
                    self.truncated = True
                    return
                if retryable and attempt + 1 < self.max_attempts:
                    delay = _retry_delay(attempt, getattr(exc, "retry_after", None))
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

        if self.finish_reason == "MAX_TOKENS":
            self.truncated = True
            logger.warning(
                "Gemini stream stopped at maxOutputTokens=%d; the answer is truncated",
                MAX_OUTPUT_TOKENS,
            )

        if not yielded_any:
            # Nothing usable arrived: only comments, an empty body, ``[DONE]``,
            # frames without ``parts``, a SAFETY block, or every frame dropped.
            # An empty answer is a failure, not a healthy one.
            logger.warning("stream produced no text; degrading to the extractive generator")
            self.degraded = True
            yield from self._fallback.stream(question, contexts)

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
            truncated=bool(getattr(fallback, "truncated", False)),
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
                    time.sleep(_retry_delay(attempt))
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
                delay = _retry_delay(attempt, _retry_after(response))
                logger.warning(
                    "generateContent failed with %s, retrying in %.1fs (attempt %d/%d)",
                    status,
                    delay,
                    attempt + 1,
                    self.max_attempts,
                )
                time.sleep(delay)
                continue
            raise ProviderError(last_error, status=status, retry_after=_retry_after(response))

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
