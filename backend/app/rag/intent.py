"""What kind of message this is, before anything is retrieved.

Two decisions live here: small talk (answered with a fixed line, no document
involved) and follow-ups (questions that only make sense next to the ones
before them). Both are pure text rules, so they behave the same offline and
with Gemini.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from .overview import kind_of
from .sentences import topic_terms, without_greeting

__all__ = ["HISTORY_MESSAGES", "is_bare_follow_up", "is_follow_up", "question_chain", "search_question", "small_talk"]

#: Earlier messages handed to the pipeline: three question/answer pairs.
HISTORY_MESSAGES = 6

# --------------------------------------------------------------------------- #
# small talk
# --------------------------------------------------------------------------- #
_GREETING = r"(?:hi+|hello+|hey+|hiya|yo|howdy|greetings|good (?:morning|afternoon|evening|day))(?: (?:there|all|everyone|again|docuchat|bot))?"
_HOW_ARE_YOU = r"(?:how are you|how are you doing|how is it going|hows it going|whats up)(?: today)?"
_THANKS = r"(?:(?:ok|okay|great|cool|perfect|awesome|nice|got it|no) )?(?:thanks|thank you|thankyou|thx|ty|cheers)(?: (?:a lot|so much|very much|again|for (?:the|your|that|this)(?: help)?))?"
_ACK = r"(?:ok|okay|cool|great|nice|perfect|awesome|got it)"
_BYE = r"(?:bye|goodbye|bye bye|good night|goodnight|see you|see you later|see ya)"
_HELP = r"(?:help|help me|what can you do(?: for me)?|what do you do|who are you|what are you|how can you help(?: me)?|what can i ask(?: you)?|how do i use (?:this|you))"

_INTRO = "I answer questions about the documents you upload, and I show the passages I used."
_ASK = 'Try "Summarise this document" or ask about something specific in it.'

#: Whole-message patterns, so "hi, what is X?" still goes to retrieval.
_SMALL_TALK: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pattern), reply)
    for pattern, reply in (
        (rf"(?:{_GREETING} )?{_HELP}", f"{_INTRO} {_ASK}"),
        (rf"{_GREETING}(?: {_HOW_ARE_YOU})?|{_HOW_ARE_YOU}", f"Hello! {_INTRO} {_ASK}"),
        (rf"{_THANKS}(?: {_BYE})?|{_ACK}", "Happy to help. Ask me anything else about your documents."),
        (_BYE, "Goodbye! Your documents and chats will be here when you come back."),
    )
)


def small_talk(message: str) -> str | None:
    """The fixed reply when the *whole* message is small talk, else ``None``."""
    text = re.sub(r"['\u2019]", "", (message or "").lower())
    text = " ".join(re.findall(r"[^\W_]+", text))
    return next((reply for pattern, reply in _SMALL_TALK if pattern.fullmatch(text)), None)


# --------------------------------------------------------------------------- #
# follow-ups
# --------------------------------------------------------------------------- #
#: Longest question treated as leaning on the one before it.
_MAX_FOLLOW_UP_WORDS = 12
#: A pronoun in a question with more content words than this is resolved inside
#: the question itself ("Is it true that the speed of light is constant?").
_MAX_FOLLOW_UP_TERMS = 2
#: "this document" points at the screen, not at an earlier turn.
_POINTS_AT_DOCUMENT_RE = re.compile(
    r"\b(?:this|that|these|those|the) (?:document|documents|doc|docs|file|files|pdf|book|paper|report|text|article)\b"
)
_OPENER_RE = re.compile(r"(?:and|but|so|then|also|what about|how about|what else|why not|which one)\b")
_PRONOUN_RE = re.compile(
    r"\b(?:it|its|they|them|their|theirs|he|him|his|she|her|hers|this|these|those|former|latter)\b"
    # "that" is a pronoun here but a conjunction in "the force that attracts".
    r"|(?:^|\b(?:is|was|does|do|did|about|of|explain|with|by|to|for|on|like|can|could|would|if|say|mean) )that\b"
)


def is_follow_up(question: str) -> bool:
    """True when ``question`` needs the earlier turns to mean anything."""
    text = _POINTS_AT_DOCUMENT_RE.sub(" document ", " ".join((question or "").lower().split()))
    if len(text.split()) > _MAX_FOLLOW_UP_WORDS:
        return False
    if _OPENER_RE.match(text) or is_bare_follow_up(text):
        return True
    return len(topic_terms(text)) <= _MAX_FOLLOW_UP_TERMS and bool(_PRONOUN_RE.search(text))


def is_bare_follow_up(question: str) -> bool:
    """True for "why?" or "explain that more": nothing in it names a topic."""
    text = (question or "").lower()
    return not topic_terms(text) and not _POINTS_AT_DOCUMENT_RE.search(text)


def question_chain(question: str, history: Sequence[Mapping[str, Any]]) -> list[str]:
    """``question`` preceded by the user questions it depends on, oldest first.

    "What is the speed of light?", "what about its limits?", "explain that"
    resolves to all three; a question that stands on its own resolves to itself.
    """
    chain = [question]
    for message in reversed(history):
        # "Who wrote it?" is complete: the document is what "it" refers to.
        if not is_follow_up(chain[0]) or (len(chain) > 1 and kind_of(chain[0])):
            break
        text = str(message.get("content") or "")
        if message.get("role") == "user" and small_talk(text) is None:
            chain.insert(0, text)
    return chain


def search_question(chain: Sequence[str]) -> str:
    """One self-contained question out of a :func:`question_chain`, to search with."""
    if len(chain) > 1 and kind_of(chain[0]) and not all(map(is_bare_follow_up, chain[1:])):
        chain = chain[1:]  # "summarise this" says nothing about "and its limits?"
    return " ".join([without_greeting(chain[0]), *chain[1:]])
