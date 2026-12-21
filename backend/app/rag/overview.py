"""Questions about a document as a whole: what it says, and who wrote it.

Similarity search cannot answer "summarise this": no passage resembles the
question. The passages are chosen from the document itself instead -- its
opening, then the most typical chunk of each equal stretch of it -- and
contents pages and licence text are passed over.

A context's ``score`` here is the cosine between the chunk and the document's
mean vector: how typical the passage is of the document, in ``0..1``. It is not
a similarity to the question, so ``min_score`` does not apply to it.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from .safety import neutralise_citation_markers
from .sentences import (
    drop_repeats,
    has_words,
    is_cut_off,
    is_heading,
    is_ocr_corrupt,
    is_table_scaffolding,
    split_units,
    states_something,
    stems,
    strip_heading,
    topic_terms,
    without_greeting,
)
from .types import WORD_RE, RetrievedChunk

__all__ = [
    "AUTHOR",
    "MAX_DOCUMENTS",
    "SUMMARY",
    "compose_author",
    "compose_summary",
    "detect",
    "find_author",
    "kind_of",
    "select_contexts",
    "suggest_questions",
]

SUMMARY = "summary"
AUTHOR = "author"

#: Contexts in one overview, shared between the documents it covers.
MAX_CONTEXTS = 8
#: Documents one overview covers: one passage each at most.
MAX_DOCUMENTS = MAX_CONTEXTS
MIN_BULLETS = 4
MAX_BULLETS = 6

# --------------------------------------------------------------------------- #
# detection
# --------------------------------------------------------------------------- #
_SUMMARY_RE = re.compile(
    r"\b(?:summari[sz]e|summary|sum up|tl ?dr|overview|gist|synopsis|takeaways?)\b"
    r"|\b(?:key|main|major|central|core|principal|important) (?:points?|ideas?|themes?|topics?|messages?|findings?|arguments?)\b"
    r"|^(?:so )?what(?:s| is| are| does| do)\b.*\b(?:about|cover|covers|discuss|discusses)$"
    r"|^(?:tell me about|describe|explain) (?:this|the|my|these) (?:\w+ )?(?:document|documents|doc|docs|file|files|pdf|book|paper|report|text|article)$"
    # "what is this?", "what am I looking at", "what does this say": the reader
    # points at the upload and asks what it is. Anchored at both ends, so
    # "what is this document's refund window?" is still a passage question.
    r"|^(?:so )?what(?:s| is| are| was| were) (?:this|that|it|these|those)(?: (?:document|documents|doc|docs|file|files|pdf|book|paper|report|text|article|thing))?$"
    r"|^(?:so )?what(?:s| is) (?:in|inside) (?:here|this|it|that|these|those|the (?:document|doc|file))$"
    r"|^(?:so )?what (?:does|do) (?:this|that|it|these|those|the (?:document|documents|doc|docs|file|files))(?: \w+)? say$"
    r"|^what am i looking at$"
    r"|^(?:tell me about|describe|explain) (?:this|that|it|these|those)$"
)
_AUTHOR_RE = re.compile(
    r"^(?:who|by whom|whom)\b.*\b(?:wrote|written|writer|authors?|authored)\b"
    r"|^what is the (?:name of the )?authors?(?: name)?\b"
    r"|^(?:the )?author(?: name)?$"
)
#: Words that phrase an overview question without narrowing it to a topic.
_OVERVIEW_WORDS: frozenset[str] = frozenset(
    ["argument", "arguments", "author", "authored", "authors", "brief", "briefly", "bullet", "bullets", "central", "core", "cover", "covers", "discuss", "discusses", "dr", "finding", "findings", "gist", "idea", "ideas", "important", "key", "list", "main", "major", "message", "messages", "name", "overview", "paragraph", "point", "points", "principal", "quick", "quickly", "sentences", "short", "sum", "summarise", "summarize", "summary", "synopsis", "takeaway", "takeaways", "theme", "themes", "tl", "tldr", "topic", "topics", "uploaded", "whole", "entire", "writer", "written", "wrote", "talk", "whats", "looking", "thing"]
)
#: Names for "the thing I uploaded" that a title rarely repeats.
_DOCUMENT_NOUNS: frozenset[str] = frozenset(
    ["article", "book", "contract", "cv", "docs", "document", "essay", "files", "guide", "handbook", "letter", "manual", "notes", "paper", "pdf", "presentation", "report", "resume", "sheet", "slides", "spreadsheet", "story", "text", "thesis"]
)


def _title_terms(document: Mapping[str, Any]) -> set[str]:
    return topic_terms(f"{document.get('title') or ''} {document.get('filename') or ''}")


def _normalise(question: str) -> str:
    text = re.sub(r"['\u2019]", "", without_greeting(question).lower())
    return " ".join(WORD_RE.findall(text))


def kind_of(question: str) -> str:
    """``SUMMARY`` or ``AUTHOR`` when the question is phrased like one, else ``""``."""
    text = _normalise(question)
    if _AUTHOR_RE.search(text):
        return AUTHOR
    return SUMMARY if _SUMMARY_RE.search(text) else ""


def detect(
    question: str, documents: Sequence[Mapping[str, Any]]
) -> tuple[str, list[Mapping[str, Any]]]:
    """``(kind, documents it is about)``, or ``("", [])`` for any other question.

    A question that names a document by title or filename is about that one. One
    that names something no title contains ("summarise the refund rules") is
    about a topic, which passage retrieval answers better.
    """
    kind = kind_of(question)
    if not kind:
        return "", []
    named = {
        term
        for term in topic_terms(_normalise(question)) - _OVERVIEW_WORDS
        if not term.isdigit()
    }
    if not named:
        return kind, list(documents)
    matches = [document for document in documents if named <= _title_terms(document)]
    if matches:
        return kind, matches
    # "the relativity book": the title says "Relativity" but never "book".
    named -= _DOCUMENT_NOUNS
    if not named:
        return kind, list(documents)
    matches = [document for document in documents if named <= _title_terms(document)]
    return (kind, matches) if matches else ("", [])


# --------------------------------------------------------------------------- #
# choosing passages
# --------------------------------------------------------------------------- #
_BOILERPLATE_RE = re.compile(
    r"all rights reserved|copyright|\u00a9|project gutenberg|\bisbn\b|terms of use"
    r"|permission of the publisher|no part of this (?:book|publication|document)",
    re.IGNORECASE,
)
_MIN_SENTENCE_WORDS = 8
_MAX_SENTENCE_WORDS = 50
#: Share of a chunk's words that must sit in sentences for it to represent the
#: document. A contents page has almost none.
_MIN_PROSE_SHARE = 0.5


def _prose_share(text: str) -> float:
    total = len(text.split())
    prose = sum(
        len(unit.split())
        for unit in split_units(text)
        if len(unit.split()) >= _MIN_SENTENCE_WORDS and not is_heading(unit)
    )
    return prose / total if total else 0.0


def _is_representative(text: str) -> bool:
    return _prose_share(text) >= _MIN_PROSE_SHARE and len(_BOILERPLATE_RE.findall(text)) < 2


def _centrality(rows: Sequence[Mapping[str, Any]]) -> list[float]:
    """Cosine of each chunk to the document's mean vector, clamped to ``0..1``."""
    # The store hands vectors over as it keeps them: little-endian float32 blobs.
    vectors = [np.frombuffer(row.get("vector") or b"", dtype="<f4") for row in rows]
    size = vectors[0].size if vectors else 0
    if not size or any(vector.size != size for vector in vectors):
        return [0.0] * len(rows)
    matrix = np.stack(vectors).astype(np.float64)
    mean = matrix.mean(axis=0)
    norms = np.linalg.norm(matrix, axis=1) * float(np.linalg.norm(mean))
    # ``einsum`` rather than ``@``: Accelerate raises spurious FP warnings.
    dots = np.einsum("ij,j->i", matrix, mean)
    return [
        float(min(1.0, max(0.0, dot / norm))) if norm else 0.0
        for dot, norm in zip(dots, norms, strict=True)
    ]


def select_contexts(
    kind: str, documents: Sequence[Sequence[Mapping[str, Any]]]
) -> list[RetrievedChunk]:
    """The passages an overview is written from; every document's opening first.

    ``documents`` holds the :meth:`VectorStore.all_chunks` rows of each document.
    """
    documents = [rows for rows in documents if rows][:MAX_DOCUMENTS]
    if not documents:
        return []
    share = 2 if kind == AUTHOR else MAX_CONTEXTS // len(documents)
    openings: list[RetrievedChunk] = []
    others: list[RetrievedChunk] = []
    for rows in documents:
        scores = _centrality(rows)
        # The author stands on the title page, which is never representative.
        usable = [
            index
            for index, row in enumerate(rows)
            if kind == AUTHOR or _is_representative(str(row.get("text") or ""))
        ] or list(range(len(rows)))
        opening = usable[0]
        if kind == SUMMARY:
            # A preface often starts halfway down the contents page.
            opening = next(
                (i for i in range(opening) if _summary_units(rows[i]["text"], True)), opening
            )
        picks = [opening]
        rest = [index for index in usable if index > opening]
        if kind == AUTHOR:
            rest = rest[:1]
        slots = min(max(1, share) - 1, len(rest))
        for slot in range(slots):
            stretch = rest[slot * len(rest) // slots : (slot + 1) * len(rest) // slots]
            picks.append(max(stretch, key=lambda index: scores[index]))
        chunks = [_context(rows[index], scores[index]) for index in picks]
        openings.append(chunks[0])
        others.extend(chunks[1:])
    return openings + others


def _context(row: Mapping[str, Any], score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=str(row["id"]),
        document_id=str(row["document_id"]),
        document_title=str(row.get("document_title") or "Untitled document"),
        text=str(row.get("text") or ""),
        ordinal=int(row.get("ordinal") or 0),
        page=row.get("page"),
        heading=row.get("heading"),
        score=score,
        dense_score=score,
    )


# --------------------------------------------------------------------------- #
# offline summary
# --------------------------------------------------------------------------- #
_BULLET_GLYPH_RE = re.compile(r"\s*[\u2022\u25cf\u25aa\u25e6\u25a0]\s*")
#: A bold metadata line glued to the first sentence of a markdown document.
_BOLD_LEAD_RE = re.compile(r"^\*\*[^*]{12,}\*\*\s+(?=[A-Z])")
#: Openers that lean on a sentence the summary does not show.
_DANGLING_RE = re.compile(
    r"^(?:accordingly|again|also|and|but|consequently|for|from this|furthermore|hence|here|however|in this|"
    r"it|moreover|nevertheless|now|of course|on the other hand|or|similarly|so|such|then|therefore|these|"
    r"they|this|those|thus|we)\b(?! (?:article|book|contract|document|essay|guide|handbook|manual|paper|report|study|thesis)\b)",
    re.IGNORECASE,
)
#: A sentence in which the document talks about itself is the best first bullet.
_ABOUT_ITSELF_RE = re.compile(
    r"\b(?:this|the|the present) (?:article|book|contract|document|essay|guide|handbook|manual|paper|report|study|thesis)\b"
    r"|\b(?:purpose|aim|objective) of\b",
    re.IGNORECASE,
)


#: An ALL-CAPS section name inside a CV or slide ("... use EXPERIENCE Acme ...").
_SECTION_WORD_RE = re.compile(r"(?:^|\s+)[A-Z]{5,}(?:\s+(?:&\s+)?[A-Z]{4,})*(?=\s|$)")
_CONTACT_RE = re.compile(r"\S+@\S+\.\w+")


def _summary_units(text: str, complete: bool, title: str = "") -> list[str]:
    """Candidate bullets of one passage.

    ``complete=False`` is for documents that are not written in sentences (a CV,
    a slide deck): any stretch of words that is not a heading will do.
    """
    pieces = split_units(text)
    kept: list[str] = []
    for position, piece in enumerate(pieces):
        if is_table_scaffolding(pieces, position) or piece.startswith("|"):
            continue
        piece = piece.removeprefix(title).lstrip()
        parts = [piece]
        if not complete:
            parts = [
                part for line in _BULLET_GLYPH_RE.split(piece) for part in _SECTION_WORD_RE.split(line)
            ]
        for part in parts:
            unit = _BOLD_LEAD_RE.sub("", strip_heading(part)).strip()
            words = unit.split()
            if not has_words(unit) or is_heading(unit) or _BOILERPLATE_RE.search(unit):
                continue
            if not complete:
                if len(words) >= 4 and not _CONTACT_RE.search(unit):
                    cut = len(words) > _MAX_SENTENCE_WORDS
                    kept.append(" ".join(words[:_MAX_SENTENCE_WORDS]) + ("\u2026" if cut else ""))
                continue
            if (
                _MIN_SENTENCE_WORDS <= len(words) <= _MAX_SENTENCE_WORDS
                and re.match(r"[\"'\u201c\u2018*_(]*[A-Z0-9]", unit)
                # Ends as a sentence, and not on an initial ("... physicist L.").
                and re.search(r"(?:[^\W_]{2}|[\W_])[.!][\"'\u201d\u2019)\]*_]*$", unit)
                and unit.count("(") == unit.count(")")
                and unit.count("\u201c") == unit.count("\u201d")
                and unit.count("_") <= 4
                and not is_ocr_corrupt(unit)
                and not _DANGLING_RE.match(unit)
            ):
                kept.append(unit)
    return kept


def compose_summary(contexts: Sequence[RetrievedChunk], shown: str = "") -> str:
    """Four to six central sentences as cited bullets, or ``""`` if there are none.

    A sentence is central when its words recur across the passages. ``shown`` is
    an answer the reader already has; its sentences are not repeated.
    """
    documents = {context.document_id for context in contexts}
    limit = max(MAX_BULLETS, len(documents))

    def pool(complete: bool) -> list[tuple[int, str, set[str]]]:
        return [
            (index, unit, stems(unit))
            for index, context in enumerate(contexts, start=1)
            for unit in _summary_units(context.text, complete, context.document_title)
            if unit not in shown
        ]

    sentences, fragments = pool(True), pool(False)
    # A document without one full sentence (a CV) is still represented.
    written = {contexts[index - 1].document_id for index, _, _ in sentences}
    candidates = sentences + [
        item for item in fragments if contexts[item[0] - 1].document_id not in written
    ]
    chosen = _pick(candidates, contexts, limit)
    if len(chosen) < MIN_BULLETS:
        chosen = drop_repeats(chosen + _pick(fragments, contexts, MIN_BULLETS - len(chosen)))
    chosen.sort(key=lambda item: (item[0], contexts[item[0] - 1].text.find(item[1])))
    lines = []
    for index, unit in chosen:
        label = f"{contexts[index - 1].document_title}: " if len(documents) > 1 else ""
        lines.append(f"- [{index}] {neutralise_citation_markers(label + unit)}")
    return "\n".join(lines)


#: How far into a sentence its subject can start.
_SUBJECT_CHARS = 40
#: "Response: 15 minutes, updates every 30 minutes." reads as a stray label.
_NO_VERB_PENALTY = 0.6
#: The first sentence under a heading usually says what the section is about.
_LEAD_BONUS = 1.5


def _pick(
    pool: list[tuple[int, str, set[str]]], contexts: Sequence[RetrievedChunk], limit: int
) -> list[tuple[int, str]]:
    """The best sentence of every passage first, openings ahead of the rest."""
    counts = Counter(term for _, _, terms in pool for term in terms)
    opening: dict[str, int] = {}
    for index, context in enumerate(contexts, start=1):
        opening.setdefault(context.document_id, index)
    ranked: list[tuple[int, bool, float, int, str]] = []
    by_context: dict[int, list[tuple[float, str]]] = {}
    for index, unit, terms in pool:
        score = sum(counts[term] for term in terms) / (len(terms) + 4) if terms else 0.0
        if not states_something(unit):
            score *= _NO_VERB_PENALTY
        leads = contexts[index - 1].heading or index in opening.values()
        if leads and index not in by_context:
            score *= _LEAD_BONUS
        if index in opening.values() and _ABOUT_ITSELF_RE.search(unit[:_SUBJECT_CHARS]):
            score += max(counts.values())
        by_context.setdefault(index, []).append((score, unit))
    for index, units in by_context.items():
        units.sort(key=lambda item: -item[0])
        for rank, (score, unit) in enumerate(units):
            ranked.append((rank, index not in opening.values(), -score, index, unit))
    ranked.sort()
    picked: list[tuple[int, str]] = []
    for _, _, _, index, unit in ranked:
        if len(picked) >= limit:
            break
        if len(drop_repeats([*picked, (index, unit)])) > len(picked):
            picked.append((index, unit))
    return picked


# --------------------------------------------------------------------------- #
# offline author
# --------------------------------------------------------------------------- #
_NAME_TOKEN = r"(?:[A-Z][^\W\d_]*(?:['\u2019-][A-Z]?[^\W\d_]+)*\.?|de|van|von|der|la|bin|al)"
_BYLINE_RE = re.compile(
    rf"(?:(?P<before>\S+)\s+)?\b(?P<cue>[Bb]y|BY|[Aa]uthors?:|AUTHORS?:)\s+(?P<name>[A-Z]\S*(?:\s+{_NAME_TOKEN}){{0,4}})"
)
#: "by" after one of these credits somebody else, or is part of running prose.
_BYLINE_VERBS: frozenset[str] = frozenset(
    ["written", "authored", "prepared", "book", "report", "paper", "article", "essay", "thesis"]
)
_OTHER_CREDITS: frozenset[str] = frozenset(
    ["translated", "translation", "edited", "published", "illustrated", "foreword", "introduction", "preface", "reviewed", "approved", "printed", "distributed"]
)
#: Capitalised words that follow a byline on a title page but are not names.
_NOT_A_NAME: frozenset[str] = frozenset(
    ["abstract", "all", "authorised", "authorized", "chapter", "contents", "copyright", "date", "edited", "edition", "first", "illustrated", "introduction", "january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december", "overview", "part", "preface", "published", "publisher", "revised", "section", "source", "summary", "table", "the", "this", "translated", "version", "with", "written"]
)


def find_author(text: str, title: str = "") -> str:
    """The name on a byline ("by Albert Einstein", "Author: ..."), or ``""``."""
    lowered = " ".join(text.lower().split())
    for match in _BYLINE_RE.finditer(text):
        before = (match["before"] or "").strip("(),.;:")
        if match["cue"].lower() == "by":
            if before.lower() in _OTHER_CREDITS:
                continue
            # A lowercase word before "by" is prose ("proposed by Hendrik
            # Lorentz") unless it introduces a byline or ends the title.
            ends_title = title.lower().split()[-1:] == [before.lower()]
            if before.islower() and before not in _BYLINE_VERBS and not ends_title:
                continue
        name: list[str] = []
        for token in match["name"].split():
            bare = token.strip(".,;:")
            shouted = len(bare) > 1 and bare.isupper()
            if bare.lower() in _NOT_A_NAME or (name and shouted and not name[0].isupper()):
                break  # past the name: a credit line or an ALL-CAPS heading
            name.append(token if len(bare) == 1 else bare)
            if token[-1] in ",;:" or (token[-1] == "." and len(bare) > 2):
                break
        # The title page usually repeats the name; whatever recurs is the name.
        for size in range(len(name), 1, -1):
            if lowered.count(" ".join(name[:size]).lower()) > 1:
                name = name[:size]
                break
        if len(name) >= 2:
            return " ".join(name)
    return ""


def compose_author(contexts: Sequence[RetrievedChunk]) -> str:
    """One cited line per document that names its author, or ``""``."""
    lines: dict[str, str] = {}
    for index, context in enumerate(contexts, start=1):
        author = find_author(context.text, context.document_title)
        if author and context.document_id not in lines:
            title = neutralise_citation_markers(context.document_title)
            lines[context.document_id] = f"- [{index}] {title} was written by {author}."
    return "\n".join(lines.values())


# --------------------------------------------------------------------------- #
# suggestions
# --------------------------------------------------------------------------- #
MAX_SUGGESTIONS = 4
_SECTION_NUMBER_RE = re.compile(r"^\W*(?:\d+(?:\.\d+)*[.)]?|[IVXLC]+\.)\s+")
#: "the gravitational field", "the special theory of relativity".
_NOUN_PHRASE_RE = re.compile(r"\bthe ([a-z]{4,}|[A-Z][a-z]{3,}) ([a-z]{4,})( of [a-z]{4,})?\b")


def _topics(title: str, chunks: Sequence[Mapping[str, Any]]) -> list[str]:
    """What the document is divided into; failing that, what it keeps naming."""
    headings: dict[str, None] = {}
    for chunk in chunks:
        heading = _SECTION_NUMBER_RE.sub("", str(chunk.get("heading") or "")).strip(" *#:")
        if heading and heading != title and len(heading) <= 60 and topic_terms(heading):
            if heading[:1].isupper() and heading[1:2].islower():
                heading = heading[0].lower() + heading[1:]
            headings.setdefault(heading)
    if len(headings) > 1:
        return list(headings)
    counts: Counter[str] = Counter()
    # Overlapping chunks repeat sentences, so each distinct one counts once.
    for unit in {unit for chunk in chunks for unit in split_units(str(chunk.get("text") or ""))}:
        for first, second, tail in [] if is_cut_off(unit) else _NOUN_PHRASE_RE.findall(unit):
            if len(topic_terms(f"{first} {second}")) == 2:
                counts[f"the {first} {second}{tail}"] += 1
    phrases = [
        phrase
        for phrase, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:40]
        if count > 1
    ]
    return phrases or _repeated_names(title, chunks)


#: "Royal Platters", "Kashmiri Wazwan" - a menu or a CV has no prose noun phrases.
_NAME_RE = re.compile(r"\b([A-Z][a-z]{2,}(?: [A-Z][a-z]{2,}){1,2})\b")


#: A CV runs a date range into the next heading: "Jul 2024 - Present Software
#: Developer". A name that opens with one of these is that seam, not a subject.
_SEAM = frozenset({
    "present", "current", "ongoing",
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
})


def _repeated_names(title: str, chunks: Sequence[Mapping[str, Any]]) -> list[str]:
    """Proper names the document keeps using, for documents that are not prose."""
    seen = stems(title)
    counts: Counter[str] = Counter()
    for unit in {unit for chunk in chunks for unit in split_units(str(chunk.get("text") or ""))}:
        for name in _NAME_RE.findall(unit):
            words = name.split()
            if words[0].lower() in _SEAM or words[-1].lower() in _SEAM:
                continue
            if not (stems(name) & seen):
                counts[name] += 1
    names = [name for name, count in counts.most_common(40) if count > 1]
    # A CV or a one-page note names each thing once; every candidate is checked
    # against the document before it is offered, so a thin list is safe here.
    return names or [name for name, _count in counts.most_common(40)]


def suggest_questions(title: str, chunks: list[dict]) -> list[str]:
    """Up to four questions this document can answer, checked before offering.

    ``chunks`` are :meth:`VectorStore.all_chunks` rows of one document.
    """
    # Imported here: the generator itself uses this module for overviews.
    from .generator import ExtractiveGenerator
    from .guardrails import REFUSAL

    if not chunks:
        return []
    name = re.split(r"\s*[:|\u2014\u2013]\s*|\s+-\s+", title.strip())[0]
    about = f"What is {name} about?"
    if len(name) > 50 or name.isupper() or detect(about, [{"title": title}])[0] != SUMMARY:
        name, about = "this document", "What is this document about?"
    questions: list[str] = []
    if compose_summary(select_contexts(SUMMARY, [chunks])):
        questions.append(about)
    if compose_author(select_contexts(AUTHOR, [chunks])):
        questions.append(f"Who wrote {name}?")

    generator = ExtractiveGenerator()
    passages = [(_context(chunk, 1.0), stems(str(chunk.get("text") or ""))) for chunk in chunks]
    used: set[str] = set()
    for topic in _topics(title, chunks):
        if len(questions) >= MAX_SUGGESTIONS:
            break
        terms = stems(topic)
        if used & terms:
            continue  # "the special theory" after "the general theory"
        question = f"What does the document say about {topic}?"
        best = sorted(passages, key=lambda item: -len(terms & item[1]))[:5]
        if generator.generate(question, [context for context, _ in best]).text != REFUSAL:
            questions.append(question)
            used |= terms
    return questions
