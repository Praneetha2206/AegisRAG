# AegisRAG application image: the API (default command), the ingestion
# worker and the migration job all run from this one image.
#
#   docker build -t aegisrag:local .
#
# No secrets are baked in: configuration comes from the environment at run
# time (see docker-compose.yml and .env.example). Runs as an unprivileged
# user; the only writable path is the upload directory (a volume).

FROM python:3.13-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Runtime dependencies only (psycopg-binary bundles libpq on Linux).
COPY requirements.txt .
RUN pip install --no-compile -r requirements.txt

RUN groupadd --system --gid 10001 aegisrag \
    && useradd --system --uid 10001 --gid aegisrag --home-dir /nonexistent --shell /usr/sbin/nologin aegisrag

COPY alembic.ini ./
COPY migrations ./migrations
COPY app ./app
COPY scripts ./scripts

# Uploaded files: mounted as a volume shared by the API and the worker.
RUN mkdir -p /app/data/uploads && chown aegisrag:aegisrag /app/data/uploads

USER aegisrag

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health/live', timeout=2).status == 200 else 1)"]

# One process per container; scale with more containers. The rate limiters
# and the generation concurrency limit are per process (see README).
CMD ["uvicorn", "app.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--no-server-header"]
