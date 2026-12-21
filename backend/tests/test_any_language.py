"""Documents in scripts other than Latin can be searched and answered from."""

from __future__ import annotations

from pathlib import Path

from app.rag.types import WORD_RE

RELATIVITY = Path(__file__).resolve().parents[2] / "eval" / "documents" / "relativity.txt"

HINDI = (
    "भारत की राजधानी नई दिल्ली है। ताजमहल आगरा में स्थित है और इसे शाहजहाँ ने बनवाया था। "
    "गंगा नदी हिमालय से निकलती है और बंगाल की खाड़ी में गिरती है।"
)


def test_a_word_keeps_its_vowel_signs_and_accents() -> None:
    assert WORD_RE.findall("राजधानी है, café snake_case 5g") == [
        "राजधानी", "है", "café", "snake", "case", "5g",
    ]


def test_a_hindi_document_is_searched_and_answered(client) -> None:
    created = client.post("/api/documents/text", json={"title": "Hindi", "text": HINDI})
    assert created.status_code == 201, created.text
    found = client.get("/api/search", params={"q": "ताजमहल"}).json()["results"]
    assert found and "ताजमहल" in found[0]["snippet"]
    answer = client.post("/api/chat", json={"question": "ताजमहल आगरा किसने बनवाया?"}).json()
    assert not answer["refused"] and "शाहजहाँ" in answer["answer"]


def test_a_short_document_is_found_next_to_a_long_one(client) -> None:
    """Function words in the question used to rank any long book first."""
    client.app.state.container.ingestor.ingest_file(RELATIVITY)
    text = "Harvest begins on 12 September. The crew has 34 people. Rain moves the start by one week."
    small = client.post("/api/documents/text", json={"title": "Harvest plan", "text": text}).json()
    question = {"question": "When does the harvest begin and what if it rains?"}
    citations = client.post("/api/chat", json=question).json()["citations"]
    assert citations[0]["document_id"] == small["id"]


def test_maths_markup_is_removed_but_prices_are_kept() -> None:
    from app.rag.guardrails import enforce
    from app.rag.types import RetrievedChunk

    context = RetrievedChunk(
        chunk_id="c", document_id="d", document_title="T", text="t", ordinal=0, score=0.9
    )
    answer, _grounded, _notes = enforce("Light ($c$) costs $5 and $10 [1].", [context], min_score=0.1)
    assert answer == "Light (c) costs $5 and $10 [1]."
