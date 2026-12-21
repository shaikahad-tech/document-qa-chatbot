"""Retrieval-augmented generation engine.

Public surface, in pipeline order::

    loaders      -> Page objects from pdf/docx/html/txt/md
    chunker      -> Page objects become overlapping, page-scoped Chunks
    embeddings   -> Embedder (Gemini, or deterministic hashing offline)
    store        -> VectorStore: sqlite3 + numpy, documents/chunks/chat/feedback
    intent       -> small talk and follow-up detection
    overview     -> whole-document questions: summaries, authors, suggestions
    retriever    -> hybrid dense + lexical search with dedup and diagnostics
    prompt       -> strict grounding prompt and numbered context blocks
    generator    -> Gemini REST, with an extractive offline fallback
    guardrails   -> citation hygiene and the grounding verdict
    pipeline     -> RAGPipeline.answer / stream_answer

The dataclasses themselves live in :mod:`app.rag.types`.
"""

from __future__ import annotations

from .chunker import chunk_pages, chunk_text, estimate_tokens
from .embeddings import (
    Embedder,
    EmbeddingError,
    FallbackEmbedder,
    GeminiEmbedder,
    HashingEmbedder,
    get_embedder,
)
from .generator import (
    ExtractiveGenerator,
    GeminiGenerator,
    Generator,
    get_generator,
)
from .guardrails import REFUSAL, enforce, strip_invalid_citations
from .loaders import SUPPORTED_EXTENSIONS, UnsupportedDocument, load_document
from .pipeline import RAGPipeline
from .prompt import SYSTEM_PROMPT, build_messages, build_prompt, format_contexts
from .retriever import Retriever
from .store import VectorStore
from .types import (
    AnswerResult,
    Chunk,
    GeneratedAnswer,
    Page,
    RetrievedChunk,
    Usage,
)

__all__ = [
    "REFUSAL",
    "SUPPORTED_EXTENSIONS",
    "SYSTEM_PROMPT",
    "AnswerResult",
    "Chunk",
    "Embedder",
    "EmbeddingError",
    "ExtractiveGenerator",
    "FallbackEmbedder",
    "GeminiEmbedder",
    "GeminiGenerator",
    "GeneratedAnswer",
    "Generator",
    "HashingEmbedder",
    "Page",
    "RAGPipeline",
    "RetrievedChunk",
    "Retriever",
    "UnsupportedDocument",
    "Usage",
    "VectorStore",
    "build_messages",
    "build_prompt",
    "chunk_pages",
    "chunk_text",
    "enforce",
    "estimate_tokens",
    "format_contexts",
    "get_embedder",
    "get_generator",
    "load_document",
    "strip_invalid_citations",
]
