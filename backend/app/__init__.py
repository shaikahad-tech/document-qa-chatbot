"""Document Q&A backend application package.

Layout:
    app/config.py     - environment driven settings (frozen contract)
    app/models.py     - Pydantic v2 wire models
    app/api/routes.py - HTTP endpoints
    app/services/     - ingestion service and the composition root
    app/rag/          - loaders, chunker, embeddings, store, retrieval, generation
"""

__all__ = ["__version__"]

__version__ = "1.0.0"
