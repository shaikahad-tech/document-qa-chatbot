"""Managing chats and documents over HTTP, plus the bugs found by probing a live server."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from types import SimpleNamespace

import app.main as main_module
from app.main import RequestContextMiddleware

TEXT = b"The Aurora-7 pump makes 1200 litres a day. The carbon filter lasts 90 days. "


def ask(client, question: str, **extra) -> dict:
    return client.post("/api/chat", json={"question": question, **extra}).json()


def upload(client, name: str, data: bytes) -> dict:
    response = client.post("/api/documents", files={"file": (name, data)})
    assert response.status_code == 201, response.text
    return response.json()


def titles(client) -> list[str]:
    return [c["title"] for c in client.get("/api/conversations").json()["conversations"]]


# --------------------------------------------------------------------------- #
# conversations
# --------------------------------------------------------------------------- #
def test_deleting_a_conversation_removes_its_messages_and_feedback(client) -> None:
    kept, gone = ask(client, "keep me"), ask(client, "delete me")
    for turn in (kept, gone):
        client.post("/api/feedback", json={"message_id": turn["message_id"], "rating": "up"})

    response = client.delete(f"/api/conversations/{gone['conversation_id']}")

    assert (response.status_code, response.json()) == (200, {"deleted": True})
    assert titles(client) == ["keep me"]
    connection = client.app.state.container.store._conn
    assert connection.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 2
    assert connection.execute("SELECT COUNT(*) FROM feedback").fetchone()[0] == 1
    assert client.delete(f"/api/conversations/{gone['conversation_id']}").status_code == 404


def test_renaming_a_conversation_keeps_the_list_order(client) -> None:
    older = ask(client, "older")["conversation_id"]
    ask(client, "newer")

    response = client.patch(f"/api/conversations/{older}", json={"title": f"  {'x' * 120}  "})

    assert response.status_code == 200
    assert set(response.json()) == {"id", "title", "created_at", "message_count"}
    assert response.json()["message_count"] == 2
    assert titles(client) == ["newer", "x" * 120]
    assert client.patch("/api/conversations/nope", json={"title": "a"}).status_code == 404
    for body in (b'{"title": "   "}', b'{"title": "%s"}' % (b"x" * 121), b'{"title": "\\ud800"}'):
        assert client.patch(f"/api/conversations/{older}", content=body).status_code == 422


# --------------------------------------------------------------------------- #
# reading a document
# --------------------------------------------------------------------------- #
def test_document_chunks_page_in_reading_order(client) -> None:
    document = upload(client, "long.txt", b" ".join(b"word%d" % n for n in range(2000)))
    other = upload(client, "other.txt", TEXT)
    url = f"/api/documents/{document['id']}/chunks"
    total = document["chunk_count"]
    assert total > 5

    everything = client.get(url, params={"limit": 100}).json()
    assert [c["ordinal"] for c in everything["chunks"]] == list(range(total))
    assert set(everything["chunks"][0]) == {"id", "ordinal", "page", "heading", "text"}
    assert (everything["total"], everything["has_more"]) == (total, False)
    assert everything["document"]["id"] == document["id"]

    page = client.get(url, params={"offset": 2, "limit": 2}).json()
    assert page["chunks"] == everything["chunks"][2:4]
    assert page["has_more"] is True

    wanted = everything["chunks"][3]["id"]
    around = client.get(url, params={"around": wanted, "limit": 2, "offset": 0}).json()
    assert around["offset"] == 2
    assert wanted in [c["id"] for c in around["chunks"]]

    past_the_end = client.get(url, params={"offset": 10**30}).json()
    assert (past_the_end["chunks"], past_the_end["has_more"]) == ([], False)
    foreign = client.get(f"/api/documents/{other['id']}/chunks").json()["chunks"][0]["id"]
    assert client.get(url, params={"around": foreign}).status_code == 404


def test_suggestions_come_from_the_documents_own_chunks(client, monkeypatch) -> None:
    seen = {}

    def suggest_questions(title: str, chunks: list[dict]) -> list[str]:
        seen.update(title=title, documents={chunk["document_id"] for chunk in chunks})
        return ["What is it about?"]

    monkeypatch.setitem(
        sys.modules, "app.rag.overview", SimpleNamespace(suggest_questions=suggest_questions)
    )
    document = upload(client, "pump.txt", TEXT)
    upload(client, "other.txt", TEXT * 2)

    response = client.get(f"/api/documents/{document['id']}/suggestions")

    assert response.json() == {"suggestions": ["What is it about?"]}
    assert seen == {"title": document["title"], "documents": {document["id"]}}


# --------------------------------------------------------------------------- #
# bugs reproduced on a live server
# --------------------------------------------------------------------------- #
def test_an_answer_slower_than_the_body_timeout_is_not_cut_off(monkeypatch) -> None:
    """The stalled-body timeout also ran while the response listened for a hang-up."""
    monkeypatch.setattr(main_module, "BODY_READ_TIMEOUT_SECONDS", 0.05)
    sent: list[dict] = []

    async def slow_answer(scope, receive, send) -> None:
        await receive()
        hang_up = asyncio.create_task(receive())
        done, _ = await asyncio.wait({hang_up}, timeout=0.3)
        assert not done, "listening for a disconnect must not time out"
        hang_up.cancel()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"answer"})

    messages = [{"type": "http.request", "body": b"{}", "more_body": False}]

    async def receive() -> dict:
        if messages:
            return messages.pop()
        await asyncio.sleep(60)
        return {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/api/chat/stream", "headers": []}
    asyncio.run(RequestContextMiddleware(slow_answer)(scope, receive, send))

    assert sent[-1]["body"] == b"answer"


def test_uploads_survive_a_dead_ingest_worker(client) -> None:
    """One killed worker used to turn every later upload into a 500 until a restart."""
    upload(client, "before.txt", TEXT)
    pool = client.app.state.container.pool
    for pid in list(pool._processes):
        os.kill(pid, signal.SIGKILL)

    assert upload(client, "after.txt", TEXT * 2)["duplicate"] is False


def test_a_sample_uploaded_by_hand_is_reported_as_ingested(client, tmp_settings) -> None:
    """Loading it is a no-op (same bytes), so it used to be offered for ever."""
    (tmp_settings.samples_dir / "pump.txt").write_bytes(TEXT)
    assert client.get("/api/samples").json()["samples"][0]["ingested"] is False

    upload(client, "my-copy.txt", TEXT)

    assert client.get("/api/samples").json()["samples"][0]["ingested"] is True


def test_the_frontend_is_revalidated_after_an_update(client) -> None:
    for path in ("/", "/static/app.js"):
        assert client.get(path).headers["cache-control"] == "no-cache", path


# --------------------------------------------------------------------------- #
# adding, renaming, downloading, searching
# --------------------------------------------------------------------------- #
def test_pasted_text_is_titled_by_its_first_line(client) -> None:
    body = {"text": "\n  Pump/filter notes\nThe filter lasts 90 days.", "title": "  "}
    document = client.post("/api/documents/text", json=body).json()

    assert (document["title"], document["filename"]) == ("Pump/filter notes", "Pump filter notes.txt")
    assert document["has_file"] is True
    named = client.post("/api/documents/text", json={"text": "Other text.", "title": "Mine"}).json()
    assert named["title"] == "Mine"
    bad = client.post("/api/documents/text", content=b'{"text": "\\ud800"}')
    assert bad.status_code == 422


def test_a_renamed_document_is_cited_by_its_new_title(client) -> None:
    document = upload(client, "pump.txt", TEXT)
    question = "How long does the carbon filter last?"
    assert ask(client, question)["citations"][0]["document_title"] == document["title"]

    response = client.patch(f"/api/documents/{document['id']}", json={"title": " Pump guide "})

    assert response.json()["title"] == "Pump guide"
    assert ask(client, question)["citations"][0]["document_title"] == "Pump guide"


def test_the_original_file_is_only_ever_a_download(client, tmp_settings) -> None:
    page = b"<h1>Pumps</h1><script>alert(1)</script>"
    document = upload(client, 'r\u00e9sum\u00e9 "x".html', page)

    response = client.get(f"/api/documents/{document['id']}/file")

    assert response.content == page
    assert response.headers["content-disposition"].startswith("attachment;")
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["content-type"] == "application/octet-stream"

    (tmp_settings.samples_dir / "s.txt").write_bytes(TEXT)
    sample = client.post("/api/documents/sample", json={"name": "s"}).json()
    assert sample["has_file"] is False
    assert client.get(f"/api/documents/{sample['id']}/file").status_code == 404


def test_search_finds_passages_and_centres_the_snippet(client) -> None:
    filler = b"Nothing to see here at all. " * 30
    wanted = upload(client, "a.txt", filler + b"The turbine spins fast. " + filler)
    other = upload(client, "b.txt", b"A turbine is also mentioned in this one.")

    def search(**params) -> list[dict]:
        return client.get("/api/search", params=params).json()["results"]

    assert {hit["document_id"] for hit in search(q="turbine")} == {wanted["id"], other["id"]}
    hits = search(q="the TURBINE", document_ids=[wanted["id"]])
    assert {hit["document_id"] for hit in hits} == {wanted["id"]}
    snippet = next(hit["snippet"] for hit in hits if "turbine" in hit["snippet"])
    assert snippet.startswith("...") and snippet.endswith("...") and len(snippet) <= 246
    assert 60 < snippet.index("turbine") < 180
    assert set(hits[0]) == {
        "chunk_id", "document_id", "document_title", "page", "heading", "snippet",
    }
    assert search(q="zebra") == []


def test_a_question_about_a_spreadsheet_row_is_answered(client) -> None:
    rows = b"Name,City,Salary\nAsha,Pune,52000\nRavi,Delhi,61000\n"
    document = upload(client, "staff-list.csv", rows)

    assert document["title"] == "Staff List"
    assert "61000" in ask(client, "What is the salary of Ravi?")["answer"]


def test_health_lists_upload_types_and_a_failing_model(client) -> None:
    container = client.app.state.container
    health = client.get("/api/health").json()
    assert {".pdf", ".csv", ".xlsx", ".pptx"} <= set(health["extensions"])
    assert health["generator_degraded"] is False

    container.generator = SimpleNamespace(degraded=True, model="second")
    container.settings = SimpleNamespace(
        gemini_enabled=True, llm_model="first,second", embed_model="e"
    )
    health = client.get("/api/health").json()
    assert (health["llm_model"], health["generator_degraded"]) == ("second", True)


def test_the_startup_sweep_leaves_gitkeep_alone(client, tmp_settings) -> None:
    import os

    keep = tmp_settings.upload_dir / ".gitkeep"
    keep.touch()
    os.utime(keep, (0, 0))
    client.app.state.container.ingestor.sweep_orphaned_uploads()
    assert keep.exists()
