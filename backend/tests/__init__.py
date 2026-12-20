"""Test package for the document question-answering backend.

The package marker is intentional: with ``backend/tests/__init__.py`` present
pytest inserts ``backend/`` (not ``backend/tests/``) at the front of
``sys.path``, which is exactly the directory that holds the top-level ``app``
package. That keeps ``from app.rag.prompt import SYSTEM_PROMPT`` working no
matter whether pytest is started from the repository root or from ``backend/``.
"""
