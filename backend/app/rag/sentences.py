"""Text units shared by the extractive generator and the overview step.

Splitting context text into sentences and table rows, telling a statement from
a heading or a table-of-contents entry, and reducing words to comparable terms.
"""

from __future__ import annotations

import re

from .types import WORD_RE

__all__ = [
    "FILLER",
    "STOPWORDS",
    "content_terms",
    "drop_repeats",
    "has_words",
    "is_cut_off",
    "is_heading",
    "is_ocr_corrupt",
    "is_table_scaffolding",
    "keywords",
    "question_stems",
    "search_text",
    "split_units",
    "states_something",
    "stem",
    "stems",
    "strip_heading",
    "topic_terms",
    "without_greeting",
    "words",
]

_WHITESPACE_RE = re.compile(r"\s+")
#: Chunk text has already had its newlines collapsed, so a markdown table row
#: is recognised by its shape: a row ends with ``|`` and the next row starts
#: with ``|``, and ``| |`` occurs nowhere else (cells are separated by
#: ``| word``). Splitting there is what turns a table row into a candidate.
_TABLE_ROW_RE = re.compile(r"(?<=\|)\s+(?=\|)")
#: Split after a terminator, keeping a closing quote or bracket that
#: follows it: the whitespace is the only thing consumed, so nothing the
#: document said is thrown away.
_SENTENCE_RE = re.compile(r"(?<=[.!?।؟])\s+|(?<=[.!?।؟][\"')\]])\s+")
#: OCR replaced a formula or a number with a placeholder token: the value the
#: sentence was carrying is gone, so the sentence cannot answer a question
#: about it.
PLACEHOLDER_RE = re.compile(r"\bimage\d{2,}\b", re.IGNORECASE)
#: A markdown table's rule row. A rule row is *only* pipes, spaces, colons and
#: hyphens (at least one hyphen), and the leading pipe is optional: a perfectly
#: valid table written as ``Plan | Seats`` / ``--- | ---`` has none, and
#: requiring one let the header row into the candidate pool.
_TABLE_RULE_RE = re.compile(r"^\|?[\s:|-]*-[\s:|-]*$")

STOPWORDS: frozenset[str] = frozenset(
    ["a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both", "but", "by", "can", "cannot", "could", "did", "do", "does", "doing", "don't", "down", "during", "each", "few", "for", "from", "further", "had", "has", "have", "having", "he", "her", "here", "hers", "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me", "more", "most", "my", "myself", "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she", "should", "so", "some", "such", "than", "that", "the", "their", "theirs", "them", "themselves", "then", "there", "these", "they", "this", "those", "through", "to", "too", "under", "until", "up", "very", "was", "we", "were", "what", "when", "where", "which", "while", "who", "whom", "why", "will", "with", "would", "you", "your", "yours", "yourself", "yourselves"]
)

#: The same function words typed without their apostrophe. Without these,
#: "whats on the menu" counts "whats" as a subject and reads as a two-word
#: question, so the evidence rules meant for real questions refused it.
STOPWORDS |= frozenset(
    ["whats", "wheres", "whos", "hows", "whens", "whys", "thats", "theres", "heres", "its", "im", "ive", "id", "ill", "dont", "doesnt", "didnt", "isnt", "arent", "wasnt", "werent", "cant", "cannot", "couldnt", "wont", "wouldnt", "shouldnt", "havent", "hasnt", "hadnt", "lets", "youre", "youve", "theyre", "theyve", "weve", "were"]
)


def split_units(text: str) -> list[str]:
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


def content_terms(text: str) -> set[str]:
    """Content terms of ``text`` (stopwords removed, falls back to all terms)."""
    tokens = WORD_RE.findall((text or "").lower())
    content = {token for token in tokens if token not in STOPWORDS and len(token) > 1}
    return content or set(tokens)


#: Words that ask for an answer without saying about what. They are dropped from
#: a question so "what does this document say about overage" is about overage.
FILLER: frozenset[str] = frozenset(
    ["clarify", "continue", "describe", "detail", "details", "doc", "document", "documents", "done", "elaborate", "example", "examples", "expand", "explain", "file", "get", "give", "go", "know", "many", "mean", "means", "much", "please", "reason", "say", "says", "show", "simpler", "simply", "tell"]
)

#: Everyday words a reader swaps freely; each maps to the form a document is
#: more likely to use. Kept to true equivalents: a loose synonym would let a
#: question the document does not answer clear the refusal floor.
SYNONYMS: dict[str, str] = {
    "speed": "velocity",
    "buy": "purchase",
    "bought": "purchase",
    "kept": "retained",
    "keep": "retain",
    "writer": "author",
}

_SUFFIXES = ("ingly", "edly", "ing", "ies", "ed", "es", "ly", "s")


def stem(word: str) -> str:
    """Fold inflections of ``word`` together ("exceeded", "exceeds" -> "exceed").

    Only has to be consistent, not pretty: both sides of every comparison go
    through it.
    """
    for suffix in _SUFFIXES:
        root = word[: -len(suffix)]
        if (
            word.endswith(suffix)
            and len(root) >= 3
            and re.search(r"[aeiouy]", root)
            and not word.endswith(("eed", "ss", "us", "is"))
        ):
            word = root + "y" if suffix == "ies" else root
            break
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    if len(word) > 3 and word[-1] == word[-2]:
        word = word[:-1]
    return word


def words(text: str) -> set[str]:
    """Content terms with synonyms folded but every inflection kept."""
    return {SYNONYMS.get(term, term) for term in content_terms(text)}


def stems(text: str) -> set[str]:
    """Comparable content terms: stopwords out, synonyms and inflections folded."""
    return {stem(word) for word in words(text)}


def topic_terms(question: str) -> set[str]:
    """The words of ``question`` that name a subject; empty for "explain that"."""
    tokens = WORD_RE.findall((question or "").lower())
    return {token for token in tokens if len(token) > 1} - STOPWORDS - FILLER


_GREETING_RE = re.compile(r"^\W*(?:hi|hello|hey|please|ok|okay|thanks|thank you)\b[\s,.!-]+(?=\w)", re.IGNORECASE)


def without_greeting(question: str) -> str:
    """"hi, what is overage?" is a question about overage, not about "hi"."""
    return _GREETING_RE.sub("", question or "", count=1)


def keywords(question: str) -> str:
    """The topic words of ``question`` in order, or all of it when it has none."""
    topics = topic_terms(question)
    kept = [word for word in WORD_RE.findall(question) if word.lower() in topics]
    return " ".join(dict.fromkeys(kept)) or question


def question_stems(question: str) -> set[str]:
    """As :func:`stems`, without the words that only phrase the request."""
    return stems(" ".join(topic_terms(question)) or question)


_ASKS_WHAT_IT_SAYS_RE = re.compile(
    r"^\W*what do(?:es)? (?:this|the|these|my) \w+ say about ", re.IGNORECASE
)


def search_text(question: str) -> str:
    """``question`` as the index should see it.

    The wrapping of "what does the document say about X" goes (it matches any
    text that mentions documents), and everyday words gain their document form.
    """
    question = _ASKS_WHAT_IT_SAYS_RE.sub("", question)
    extra = {SYNONYMS[term] for term in content_terms(question) if term in SYNONYMS}
    return " ".join([question, *sorted(extra)])


#: The number of the *next* contents entry, glued to the end of this one:
#: "Special and General Principle of Relativity XIX."
_ENTRY_NUMBER_RE = re.compile(r"\s(?:[IVXLC]+|\d{1,2})\.$")
#: Dot leaders to a page number: "Preface ........ 7".
_LEADERS_RE = re.compile(r"\.{4,}|(?:\. ){4,}")
#: Words that make a capitalised run a statement rather than a heading.
_VERB_RE = re.compile(
    r"\b(is|are|was|were|be|has|have|had|can|must|may|will|shall|does|do|did)\b", re.IGNORECASE
)
#: Lowercase words a title-cased heading still contains.
_MINOR_WORDS: frozenset[str] = frozenset(
    ["about", "among", "and", "between", "during", "for", "from", "into", "its", "nor", "over", "supplementary", "section", "sections", "than", "the", "their", "under", "upon", "via", "with", "within", "without"]
)
#: Headings that are a single word, so capitals alone cannot give them away.
_ONE_WORD_HEADINGS: frozenset[str] = frozenset(
    ["preface", "introduction", "abstract", "summary", "overview", "foreword", "conclusion", "background"]
)


#: Everything up to and including four or more consecutive ALL-CAPS words.
_INNER_HEADING_RE = re.compile(r"^.*?(?:\b[A-Z]{2,}\b\W+){4,}(?=[A-Z][a-z])")


def strip_heading(unit: str) -> str:
    """``unit`` without the heading that newline collapsing glued to its front.

    A heading is a run of at least two ALL-CAPS words, or one well-known word
    ("Preface"), followed by a word that starts a sentence. A longer run inside
    the unit is a heading too: what precedes it is the end of the last section.
    """
    unit = _INNER_HEADING_RE.sub("", unit, count=1)
    tokens = unit.split()
    run = capitals = 0
    for token in tokens:
        letters = [character for character in token if character.isalpha()]
        if any(character.islower() for character in letters):
            break
        run += 1
        capitals += len(letters) > 1
    if 0 < run < len(tokens) and tokens[run].islower():
        run -= 1  # "... OF RELATIVITY A curvature": the "A" opens the sentence
    if capitals < 2:
        run = int(bool(tokens) and tokens[0].lower() in _ONE_WORD_HEADINGS)
    rest = tokens[run:]
    if not run or not rest or not rest[0].lstrip("\"'\u201c\u2018([_*")[:1].isupper():
        return unit
    return " ".join(rest)


def states_something(unit: str) -> bool:
    """True when ``unit`` carries a common verb form, so it is not just a label."""
    return bool(_VERB_RE.search(unit))


def is_cut_off(unit: str) -> bool:
    """True when ``unit`` starts or ends in the middle of a sentence."""
    if "|" in unit:
        return False  # a table row
    return unit[:1].islower() or not re.search(r"[.!?।؟:][\"'\u201d\u2019)\]*_]*$", unit)


def is_heading(unit: str) -> bool:
    """True for a heading or a table-of-contents entry, which states nothing.

    A unit carrying a digit, a colon or a table cell is only called a heading
    when it also ends in the next entry's number: "Owner: Platform Group" and
    "Growth | 25" are answers.
    """
    if _LEADERS_RE.search(unit):
        return True
    # Only words that can be capitalised count: Hindi or Arabic text has no case.
    words = [
        word
        for word in re.findall(r"[^\W\d_]{3,}", unit)
        if word not in _MINOR_WORDS and word.lower() != word.upper()
    ]
    lowercase = sum(word.islower() for word in words)
    if _ENTRY_NUMBER_RE.search(unit):
        return lowercase * 2 < len(words)
    if re.search(r"[\d:|]", unit) or states_something(unit):
        return False
    return len(words) > 1 and not lowercase


def is_table_scaffolding(units: list[str], position: int) -> bool:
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


def is_ocr_corrupt(sentence: str) -> bool:
    """True when the sentence lost the value it was carrying to OCR."""
    return len(PLACEHOLDER_RE.findall(sentence)) > 1 or bool(PLACEHOLDER_RE.match(sentence))


def has_words(sentence: str) -> bool:
    """True when a candidate unit contains a real word (3+ letters)."""
    return any(len(token) >= 3 and not any(map(str.isdigit, token)) for token in WORD_RE.findall(sentence.lower()))


def drop_repeats(selected: list[tuple[int, str]]) -> list[tuple[int, str]]:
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
