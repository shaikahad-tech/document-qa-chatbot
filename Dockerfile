FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# requirements.txt installs the project itself, so the sources have to be in
# place before pip runs; the dependency list lives in pyproject.toml.
COPY pyproject.toml requirements.txt ./
COPY backend ./backend
COPY frontend ./frontend
COPY scripts ./scripts
# The evaluation harness needs its golden sets; without eval/ the documented
# `python scripts/eval_rag.py --offline` fails inside the image.
COPY eval ./eval

RUN pip install --no-cache-dir -r requirements.txt

# uid 10001. A bind mount of the host's data/ is NOT writable by this user, so
# docs/RUNBOOK.md §6 runs the container with --user "$(id -u):$(id -g)".
RUN useradd -m -u 10001 appuser && mkdir -p /app/data/uploads && chown -R appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health',timeout=4).status==200 else 1)"

CMD ["python", "-m", "uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--timeout-graceful-shutdown", "10"]
