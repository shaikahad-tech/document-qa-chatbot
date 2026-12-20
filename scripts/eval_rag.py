#!/usr/bin/env python3
"""Retrieval-augmented-generation evaluation harness.

Ingests one document into a throwaway SQLite database, replays every item of a
golden Q&A set through the real pipeline, and scores what came back:

* ``hit_rate_at_k``    -- share of answerable items whose ``gold_section`` phrase
                          appears in at least one retrieved context
* ``mrr``              -- mean reciprocal rank of the first context that contains
                          the ``gold_section`` phrase
* ``keyword_recall``   -- mean share of ``answer_keywords`` present in the answer
* ``refusal_accuracy`` -- share of ``unanswerable`` items that were refused
* ``false_refusal_rate`` -- share of answerable items wrongly refused
* ``mean_latency_ms``  -- wall-clock mean per question, retrieval + generation
* ``pass_rate``        -- share of items meeting the per-item pass rule below

Per-item pass rule
------------------
answerable item   : not refused, ``grounded`` is true, and at least 60% of its
                    ``answer_keywords`` appear in the answer.
unanswerable item : refused and not grounded.

The exit status is 1 when ``pass_rate`` is below ``--min-pass-rate`` (0.7 by
default), which is what CI gates on.

Works fully offline (``--offline``: HashingEmbedder + ExtractiveGenerator) and
uses Gemini for embeddings and generation when ``GEMINI_API_KEY`` is set and
``--offline`` is not given.

Examples
--------
    python scripts/eval_rag.py --doc data/samples/relativity.txt --offline
    python scripts/eval_rag.py --doc data/samples/relativity.txt --k 3 --out eval/report.json
    GEMINI_API_KEY=... python scripts/eval_rag.py --doc data/samples/relativity.txt
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
for _path in (str(BACKEND_DIR), str(REPO_ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

DEFAULT_GOLDEN = REPO_ROOT / "eval" / "golden_qa.json"
DEFAULT_OUT = REPO_ROOT / "eval" / "rag_report.json"
DEFAULT_SAMPLE = REPO_ROOT / "data" / "samples" / "relativity.txt"

PASS_KEYWORD_THRESHOLD = 0.6
UNANSWERABLE = "unanswerable"

_WS = re.compile(r"\s+")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def normalise(text: str) -> str:
    """Collapse whitespace and casefold, so phrases survive line wrapping."""
    return _WS.sub(" ", text or "").strip().casefold()


def contains(haystack: str, needle: str) -> bool:
    """Case/whitespace-insensitive substring test."""
    needle = normalise(needle)
    return bool(needle) and needle in normalise(haystack)


def keyword_recall(answer: str, keywords: list[str]) -> float:
    if not keywords:
        return 1.0
    hits = sum(1 for keyword in keywords if contains(answer, keyword))
    return hits / len(keywords)


def load_golden(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    items = payload["items"] if isinstance(payload, dict) else payload
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path} contains no golden items")
    for index, item in enumerate(items):
        for field in ("id", "question", "expected_answer", "answer_keywords", "gold_section", "type"):
            if field not in item:
                raise ValueError(f"golden item #{index} is missing {field!r}")
    return items


def build_settings(args: argparse.Namespace, workdir: Path):
    from app.config import Settings

    gemini_key = None if args.offline else (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    settings = Settings(
        gemini_api_key=gemini_key,
        offline_mode=bool(args.offline) or not gemini_key,
        db_path=workdir / "eval.sqlite3",
        upload_dir=workdir / "uploads",
        samples_dir=workdir / "samples",
        top_k=args.k,
        min_score=args.min_score,
    )
    settings.ensure_dirs()
    return settings


def build_graph(settings):
    """Wire store/embedder/retriever/generator/pipeline/ingestor directly.

    ``build_container`` is the production path, but the eval harness wants its
    own throwaway db and its own ``top_k``/``min_score``, so it composes the
    same pieces with those settings.
    """
    from app.rag.embeddings import get_embedder
    from app.rag.generator import get_generator
    from app.rag.pipeline import RAGPipeline
    from app.rag.retriever import Retriever
    from app.rag.store import VectorStore
    from app.services.ingest import Ingestor

    store = VectorStore(settings.db_path)
    store.init_schema()
    embedder = get_embedder(settings)
    retriever = Retriever(embedder, store, settings)
    generator = get_generator(settings)
    pipeline = RAGPipeline(retriever, generator, store, settings)
    ingestor = Ingestor(store, embedder, settings)
    return {
        "store": store,
        "embedder": embedder,
        "retriever": retriever,
        "generator": generator,
        "pipeline": pipeline,
        "ingestor": ingestor,
    }


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
def score_item(item: dict[str, Any], contexts, result, latency_ms: float) -> dict[str, Any]:
    is_unanswerable = item["type"] == UNANSWERABLE
    gold_section = item.get("gold_section", "")

    rank = None
    if gold_section:
        for position, context in enumerate(contexts, start=1):
            if contains(context.text, gold_section):
                rank = position
                break
    hit = rank is not None
    reciprocal_rank = 1.0 / rank if rank else 0.0

    answer = getattr(result, "answer", "") or ""
    refused = bool(getattr(result, "refused", False))
    grounded = bool(getattr(result, "grounded", False))
    recall = keyword_recall(answer, item.get("answer_keywords", []))

    if is_unanswerable:
        passed = refused and not grounded
    else:
        passed = (not refused) and grounded and recall >= PASS_KEYWORD_THRESHOLD

    return {
        "id": item["id"],
        "type": item["type"],
        "question": item["question"],
        "hit_at_k": hit,
        "gold_rank": rank,
        "reciprocal_rank": round(reciprocal_rank, 4),
        "keyword_recall": round(recall, 4),
        "refused": refused,
        "grounded": grounded,
        "degraded": bool(getattr(result, "degraded", False)),
        "passed": passed,
        "latency_ms": round(latency_ms, 2),
        "answer": answer,
        "n_contexts": len(contexts),
        "top_score": round(contexts[0].score, 4) if contexts else 0.0,
        "missing_keywords": [
            keyword
            for keyword in item.get("answer_keywords", [])
            if not contains(answer, keyword)
        ],
    }


def summarise(rows: list[dict[str, Any]], k: int) -> dict[str, Any]:
    answerable = [row for row in rows if row["type"] != UNANSWERABLE]
    unanswerable = [row for row in rows if row["type"] == UNANSWERABLE]

    def mean(values: list[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    return {
        "k": k,
        "items": len(rows),
        "answerable_items": len(answerable),
        "unanswerable_items": len(unanswerable),
        "hit_rate_at_k": mean([1.0 if row["hit_at_k"] else 0.0 for row in answerable]),
        "mrr": mean([row["reciprocal_rank"] for row in answerable]),
        "keyword_recall": mean([row["keyword_recall"] for row in answerable]),
        "refusal_accuracy": mean([1.0 if row["refused"] else 0.0 for row in unanswerable]),
        "false_refusal_rate": mean([1.0 if row["refused"] else 0.0 for row in answerable]),
        "mean_latency_ms": round(mean([row["latency_ms"] for row in rows]), 2),
        "p95_latency_ms": round(
            sorted(row["latency_ms"] for row in rows)[max(0, round(0.95 * len(rows)) - 1)], 2
        )
        if rows
        else 0.0,
        "passed_items": sum(1 for row in rows if row["passed"]),
        "pass_rate": mean([1.0 if row["passed"] else 0.0 for row in rows]),
    }


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #
def render_markdown(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines: list[str] = []
    lines.append(f"# RAG evaluation: {report['document']['filename']}")
    lines.append("")
    lines.append(
        f"- mode: **{report['runtime']['mode']}** "
        f"(embedder `{report['runtime']['embedder']}`, generator `{report['runtime']['generator']}`)"
    )
    lines.append(
        f"- document: `{report['document']['filename']}` "
        f"({report['document']['chunks']} chunks, id `{report['document']['id'][:8]}`)"
    )
    lines.append(f"- k = {summary['k']}, golden set: `{report['golden']['path']}`")
    lines.append("")
    lines.append("| metric | value |")
    lines.append("| --- | --- |")
    lines.append(f"| hit-rate@{summary['k']} | {summary['hit_rate_at_k']:.3f} |")
    lines.append(f"| MRR | {summary['mrr']:.3f} |")
    lines.append(f"| answer-keyword recall | {summary['keyword_recall']:.3f} |")
    lines.append(f"| refusal accuracy (unanswerable) | {summary['refusal_accuracy']:.3f} |")
    lines.append(f"| false-refusal rate (answerable) | {summary['false_refusal_rate']:.3f} |")
    lines.append(f"| mean latency | {summary['mean_latency_ms']:.1f} ms |")
    lines.append(f"| p95 latency | {summary['p95_latency_ms']:.1f} ms |")
    lines.append(
        f"| **pass rate** | **{summary['pass_rate']:.3f}** "
        f"({summary['passed_items']}/{summary['items']}) |"
    )
    lines.append("")
    lines.append("| id | type | hit@k | rank | kw recall | refused | latency ms | pass |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in report["items"]:
        lines.append(
            "| {id} | {type} | {hit} | {rank} | {kw:.2f} | {refused} | {lat:.0f} | {passed} |".format(
                id=row["id"],
                type=row["type"],
                hit="yes" if row["hit_at_k"] else "no",
                rank=row["gold_rank"] if row["gold_rank"] else "-",
                kw=row["keyword_recall"],
                refused="yes" if row["refused"] else "no",
                lat=row["latency_ms"],
                passed="PASS" if row["passed"] else "FAIL",
            )
        )
    failures = [row for row in report["items"] if not row["passed"]]
    if failures:
        lines.append("")
        lines.append("## Failures")
        for row in failures:
            lines.append("")
            lines.append(f"- **{row['id']}** ({row['type']}): {row['question']}")
            if row["missing_keywords"]:
                lines.append(f"  - missing keywords: {row['missing_keywords']}")
            lines.append(f"  - refused={row['refused']} grounded={row['grounded']} hit@k={row['hit_at_k']}")
            lines.append(f"  - answer: {row['answer'][:280]!r}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="eval_rag.py",
        description="Offline-capable RAG evaluation against a golden Q&A set.",
    )
    parser.add_argument(
        "--doc",
        type=Path,
        default=DEFAULT_SAMPLE,
        help=f"document to evaluate against (default: {DEFAULT_SAMPLE.relative_to(REPO_ROOT)})",
    )
    parser.add_argument(
        "--golden",
        type=Path,
        default=DEFAULT_GOLDEN,
        help=f"golden Q&A json (default: {DEFAULT_GOLDEN.relative_to(REPO_ROOT)})",
    )
    parser.add_argument("--k", type=int, default=5, help="contexts retrieved per question (default: 5)")
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"where to write the JSON report (default: {DEFAULT_OUT.relative_to(REPO_ROOT)})",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="force HashingEmbedder + ExtractiveGenerator, never call the network",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.0,
        help="retriever score floor (default: 0.0 so the hashing embedder is usable)",
    )
    parser.add_argument(
        "--min-pass-rate",
        type=float,
        default=0.7,
        help="exit 1 when the pass rate falls below this (default: 0.7)",
    )
    parser.add_argument("--quiet", action="store_true", help="only print the markdown report")
    return parser.parse_args(argv)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    doc_path: Path = args.doc if args.doc.is_absolute() else (Path.cwd() / args.doc)
    golden_path: Path = args.golden if args.golden.is_absolute() else (Path.cwd() / args.golden)
    out_path: Path = args.out if args.out.is_absolute() else (Path.cwd() / args.out)

    if not doc_path.is_file():
        print(f"error: document not found: {doc_path}", file=sys.stderr)
        return 2
    if not golden_path.is_file():
        print(f"error: golden set not found: {golden_path}", file=sys.stderr)
        return 2

    items = load_golden(golden_path)

    with tempfile.TemporaryDirectory(prefix="rag-eval-") as tmp:
        settings = build_settings(args, Path(tmp))
        graph = build_graph(settings)
        store, retriever, pipeline, ingestor = (
            graph["store"],
            graph["retriever"],
            graph["pipeline"],
            graph["ingestor"],
        )

        mode = "gemini" if settings.gemini_enabled else "offline"
        embedder_name = getattr(graph["embedder"], "name", type(graph["embedder"]).__name__)
        generator_name = getattr(graph["generator"], "name", type(graph["generator"]).__name__)

        if not args.quiet:
            print(f"ingesting {doc_path.name} ({mode}) ...", file=sys.stderr)

        started = time.perf_counter()
        document = ingestor.ingest_file(doc_path, source="eval")
        ingest_ms = (time.perf_counter() - started) * 1000.0
        document_ids = [document["id"]]

        if not args.quiet:
            print(
                f"ingested {document['chunk_count']} chunks in {ingest_ms:.0f} ms; "
                f"running {len(items)} questions at k={args.k}",
                file=sys.stderr,
            )

        rows: list[dict[str, Any]] = []
        for item in items:
            question = item["question"]
            started = time.perf_counter()
            try:
                contexts = retriever.retrieve(question, top_k=args.k, document_ids=document_ids)
                result = pipeline.answer(
                    question,
                    document_ids=document_ids,
                    top_k=args.k,
                    persist=False,
                )
            except Exception:
                elapsed = (time.perf_counter() - started) * 1000.0
                traceback.print_exc()
                rows.append(
                    {
                        "id": item["id"],
                        "type": item["type"],
                        "question": question,
                        "hit_at_k": False,
                        "gold_rank": None,
                        "reciprocal_rank": 0.0,
                        "keyword_recall": 0.0,
                        "refused": False,
                        "grounded": False,
                        "degraded": False,
                        "passed": False,
                        "latency_ms": round(elapsed, 2),
                        "answer": "",
                        "n_contexts": 0,
                        "top_score": 0.0,
                        "missing_keywords": item.get("answer_keywords", []),
                    }
                )
                continue
            elapsed = (time.perf_counter() - started) * 1000.0
            rows.append(score_item(item, contexts, result, elapsed))

        summary = summarise(rows, args.k)
        report = {
            "suite": "rag-eval",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "runtime": {
                "mode": mode,
                "embedder": embedder_name,
                "generator": generator_name,
                "generator_model": getattr(graph["generator"], "model", ""),
                "offline_flag": bool(args.offline),
                "k": args.k,
                "min_score": args.min_score,
            },
            "document": {
                "path": str(doc_path),
                "filename": doc_path.name,
                "id": document["id"],
                "title": document.get("title", ""),
                "chunks": document["chunk_count"],
                "pages": document.get("pages", 0),
                "ingest_ms": round(ingest_ms, 2),
                "total_chunks_in_store": store.count_chunks(),
            },
            "golden": {
                "path": str(golden_path),
                "items": len(items),
            },
            "summary": summary,
            "items": rows,
        }

    markdown = render_markdown(report)
    print(markdown)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not args.quiet:
        print(f"\nJSON report written to {out_path}", file=sys.stderr)

    if summary["pass_rate"] < args.min_pass_rate:
        print(
            f"FAIL: pass rate {summary['pass_rate']:.3f} < {args.min_pass_rate:.3f}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
