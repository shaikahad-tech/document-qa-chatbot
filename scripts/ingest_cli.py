#!/usr/bin/env python3
"""Ingest documents into the document-QA vector store from the command line.

Uses the same composition root as the API (``app.services.container``), so what
you ingest here is exactly what the service will retrieve from later.

Examples
--------
    python scripts/ingest_cli.py eval/documents/relativity.txt
    python scripts/ingest_cli.py eval/documents/relativity.txt --title "Relativity" --offline
    python scripts/ingest_cli.py --list
    python scripts/ingest_cli.py --list --offline
    python scripts/ingest_cli.py --delete 3f2a1c9b
    python scripts/ingest_cli.py eval/documents/relativity.txt --db /tmp/scratch.sqlite3 --offline
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for _path in (str(BACKEND_DIR), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def build_settings(args: argparse.Namespace):
    """Environment settings, optionally narrowed by CLI flags."""
    from app.config import Settings

    settings = Settings.from_env()
    overrides: dict[str, object] = {}

    if args.db:
        db_path = Path(args.db).expanduser()
        if not db_path.is_absolute():
            db_path = Path.cwd() / db_path
        overrides["db_path"] = db_path

    if args.offline:
        overrides["offline_mode"] = True
        overrides["gemini_api_key"] = None

    if args.upload_dir:
        overrides["upload_dir"] = Path(args.upload_dir).expanduser()

    if overrides:
        settings = dataclasses.replace(settings, **overrides)

    settings.ensure_dirs()
    return settings


def render_table(documents: list[dict]) -> str:
    """Fixed-width table of the documents in the store."""
    if not documents:
        return "(no documents in the store)"

    headers = ("id", "chunks", "pages", "title", "filename", "source", "created_at")
    rows = [
        (
            str(document.get("id", ""))[:8],
            str(document.get("chunk_count", 0)),
            str(document.get("pages", 0)),
            str(document.get("title", "") or ""),
            str(document.get("filename", "")),
            str(document.get("source", "")),
            str(document.get("created_at", ""))[:19],
        )
        for document in documents
    ]

    widths = [
        max(len(headers[column]), *(len(row[column]) for row in rows))
        for column in range(len(headers))
    ]

    def line(cells: tuple[str, ...]) -> str:
        return "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells)).rstrip()

    separator = "  ".join("-" * width for width in widths)
    body = [line(headers), separator]
    body.extend(line(row) for row in rows)
    return "\n".join(body)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="ingest_cli.py",
        description="Ingest a local document into the RAG vector store, or manage what is already there.",
    )
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        help="local file to ingest (.pdf, .txt, .md, .html, .docx). Omit with --list/--delete.",
    )
    parser.add_argument("--list", action="store_true", help="list ingested documents and exit")
    parser.add_argument("--delete", metavar="DOCUMENT_ID", help="delete a document by id (prefix allowed)")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="force HashingEmbedder (no network, no API key)",
    )
    parser.add_argument("--db", help="override the SQLite database path")
    parser.add_argument("--upload-dir", help="override the upload directory")
    parser.add_argument("--title", help="title to record for the document (default: first heading / filename)")
    parser.add_argument("--mime", help="MIME type override, e.g. text/markdown")
    parser.add_argument("--source", default="cli", help="provenance label stored with the document (default: cli)")
    parser.add_argument("--json", action="store_true", help="print the document metadata as JSON")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if not args.list and not args.delete and args.path is None:
        print("error: give a file to ingest, or use --list / --delete", file=sys.stderr)
        return 2
    if args.list and args.delete:
        print("error: --list and --delete are mutually exclusive", file=sys.stderr)
        return 2

    from app.services.container import build_container

    settings = build_settings(args)
    try:
        container = build_container(settings)
    except Exception as error:
        print(f"error: could not build the container: {error}", file=sys.stderr)
        return 1

    store = container.store
    mode = "gemini" if settings.gemini_enabled else "offline"
    embedder_name = getattr(container.embedder, "name", type(container.embedder).__name__)
    print(f"db: {settings.db_path}  mode: {mode}  embedder: {embedder_name}", file=sys.stderr)

    if args.list:
        documents = store.list_documents()
        print(render_table(documents))
        print(f"\n{len(documents)} document(s), {store.count_chunks()} chunk(s)")
        return 0

    if args.delete:
        target = args.delete.strip()
        match = next(
            (
                document
                for document in store.list_documents()
                if document["id"] == target or str(document["id"]).startswith(target)
            ),
            None,
        )
        if match is None:
            print(f"error: no document matches {target!r}", file=sys.stderr)
            return 1
        if not store.delete_document(match["id"]):
            print(f"error: deleting {match['id']} failed", file=sys.stderr)
            return 1
        print(f"deleted {match['id']} ({match.get('filename', '')})")
        print(f"\n{len(store.list_documents())} document(s), {store.count_chunks()} chunk(s)")
        return 0

    path = Path(args.path).expanduser()
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.is_file():
        print(f"error: not a file: {path}", file=sys.stderr)
        return 1

    try:
        document = container.ingestor.ingest_file(
            path,
            filename=path.name,
            mime=args.mime,
            source=args.source,
            title=args.title,
        )
    except Exception as error:
        print(f"error: ingesting {path.name} failed: {error}", file=sys.stderr)
        return 1

    if args.json:
        import json

        print(json.dumps(document, indent=2, default=str))
    else:
        print(
            "ingested {title!r} ({filename}): {chunks} chunks from {pages} page(s), id {id}".format(
                title=document.get("title", ""),
                filename=document.get("filename", path.name),
                chunks=document.get("chunk_count", 0),
                pages=document.get("pages", 0),
                id=str(document.get("id", ""))[:8],
            )
        )
        print()
        print(render_table(store.list_documents()))
        print(f"\n{len(store.list_documents())} document(s), {store.count_chunks()} chunk(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
