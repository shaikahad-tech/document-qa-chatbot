.PHONY: help install run dev test eval lint clean docker docker-run ingest

PY ?= python3
PORT ?= 8000

help:            ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

install:         ## Create venv and install dependencies
	$(PY) -m venv .venv
	./.venv/bin/pip install --upgrade pip
	./.venv/bin/pip install -r requirements.txt
	@test -f .env || cp .env.example .env
	@echo "Now put your GEMINI_API_KEY in .env"

run:             ## Run the server
	$(PY) -m uvicorn backend.app.main:app --host 127.0.0.1 --port $(PORT) --timeout-graceful-shutdown 10

dev:             ## Run with auto-reload
	$(PY) -m uvicorn backend.app.main:app --host 127.0.0.1 --port $(PORT) --reload

test:            ## Run the test suite (offline)
	$(PY) -m pytest

eval:            ## Run the RAG evaluation against the evaluation document
	$(PY) scripts/eval_rag.py --doc eval/documents/relativity.txt --out eval/report.json

ingest:          ## Ingest the evaluation documents into the local db
	$(PY) scripts/ingest_cli.py eval/documents/relativity.txt
	$(PY) scripts/ingest_cli.py eval/documents/product_handbook.md
	$(PY) scripts/ingest_cli.py --list

lint:            ## Compile-check every module (CI lints with `ruff check backend scripts`)
	$(PY) -m compileall -q backend scripts

clean:           ## Remove caches and the local db (never a tracked file)
	rm -rf .pytest_cache .ruff_cache __pycache__
	find backend scripts -name __pycache__ -type d -exec rm -rf {} +
	rm -f data/docqa.sqlite3 data/docqa.sqlite3-wal data/docqa.sqlite3-shm
	rm -f eval/rag_report.json eval/report.json eval/report_handbook.json

docker:          ## Build the container image
	docker build -t document-qa-chatbot:latest .

# The image runs as uid 10001; a bind mount would hand it a host-owned
# data/ directory it cannot write, so the container is run as the invoking
# user (see docs/RUNBOOK.md §6).
docker-run:      ## Run the container on $(PORT)
	@mkdir -p data/uploads
	docker run --rm -p $(PORT):8000 --env-file .env \
	  --user "$$(id -u):$$(id -g)" \
	  -v "$$(pwd)/data:/app/data" document-qa-chatbot:latest
