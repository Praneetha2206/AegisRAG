# AegisRAG

AegisRAG is a security-aware Retrieval-Augmented Generation (RAG) service. It
will answer questions from private documents while enforcing authentication,
role-based access control and document-level permissions *inside* the
retrieval pipeline, so that unauthorized content never reaches the language
model.

> **Status: backend foundation.** The FastAPI application, configuration,
> health checks, request IDs, structured logging, error handling and CORS are
> implemented and tested. Authentication, PostgreSQL, ChromaDB, Ollama and the
> RAG pipeline are **planned and not implemented yet**.

## Technology stack

| Component | Technology | Status |
|---|---|---|
| Language | Python 3.13 | In use |
| Web framework / server | FastAPI, Uvicorn | In use |
| Validation and settings | Pydantic, pydantic-settings | In use |
| Testing | pytest, HTTPX | In use |
| Relational database | PostgreSQL | Planned |
| Vector database | ChromaDB | Planned |
| Embeddings | Sentence Transformers | Planned |
| LLM runtime | Ollama (Qwen3:4b) | Planned |
| Authentication | JWT | Planned |
| Deployment | Docker, Docker Compose | Planned |

## Project layout

```text
app/
├── main.py                  Application factory (create_app)
├── api/
│   ├── root.py              GET /
│   └── v1/
│       ├── router.py        Collects all v1 endpoints
│       └── endpoints/
│           └── health.py    Liveness and readiness probes
├── core/
│   ├── config.py            Settings (environment variables / .env)
│   ├── errors.py            Consistent JSON error responses
│   ├── logging.py           JSON logging with request IDs
│   └── middleware.py        Request ID and request logging middleware
├── schemas/                 Pydantic response models
└── services/
    └── health.py            Readiness check runner
tests/
├── unit/                    Isolated component tests
├── integration/             In-process API tests
└── security/                Information disclosure, CORS, injection tests
```

## Local development setup (Windows PowerShell)

Prerequisites: Python 3.13 and Git.

```powershell
git clone https://github.com/Praneetha2206/AegisRAG.git
cd AegisRAG
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
Copy-Item .env.example .env
```

`requirements.txt` holds runtime dependencies only; `requirements-dev.txt`
adds the test tools.

> Keep the project outside OneDrive or other synced folders: syncing can lock
> or corrupt the virtual environment and local database files.

## Environment configuration

Settings are defined in `app/core/config.py` and read from, in order of
precedence: environment variables, then the `.env` file, then defaults. All
variables use the `AEGIS_` prefix. `.env` is ignored by Git; never commit it.

| Variable | Default | Description |
|---|---|---|
| `AEGIS_APP_NAME` | `AegisRAG` | Name shown in the API docs and root endpoint |
| `AEGIS_ENVIRONMENT` | `development` | `development` or `production` |
| `AEGIS_API_VERSION` | `v1` | API URL prefix becomes `/api/<version>` |
| `AEGIS_DEBUG` | `false` | Sets the log level to DEBUG. Not allowed in production. Never exposes stack traces to clients. |
| `AEGIS_CORS_ALLOWED_ORIGINS` | `[]` | JSON list of browser origins allowed cross-origin access, e.g. `["http://localhost:3000"]`. No wildcards; `https://` required in production. |

Invalid values stop the application at start-up with a clear validation error.

In `production`, the interactive API docs (`/docs`, `/redoc`,
`/openapi.json`) are disabled.

## Starting the API

```powershell
python -m uvicorn app.main:create_app --factory --reload --no-access-log
```

* `--factory` tells Uvicorn to call `create_app()`; the app is not created
  at import time.
* `--reload` restarts on code changes (development only).
* `--no-access-log` disables Uvicorn's own access log, which records full
  URLs including query strings. The application logs every request itself, as
  JSON, with the path but without the query string.

The API is then available at <http://127.0.0.1:8000>, and in development the
interactive docs at <http://127.0.0.1:8000/docs>.

## Running the tests

```powershell
python -m pytest
```

The tests need no running server, database, vector store or LLM. They ignore
your `.env` file and any `AEGIS_*` environment variables.

Run one group:

```powershell
python -m pytest tests/unit
python -m pytest tests/integration
python -m pytest tests/security
```

## Available endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Service name, API prefix and docs link (docs link is `null` in production) |
| GET | `/api/v1/health/live` | Liveness: `200 {"status": "alive"}` while the process can serve requests. Never checks dependencies. |
| GET | `/api/v1/health/ready` | Readiness: `200` when every registered dependency check passes, `503` otherwise. |
| GET | `/docs`, `/redoc`, `/openapi.json` | Interactive API documentation (development only) |

### Readiness: current behaviour

PostgreSQL, ChromaDB and Ollama are not integrated yet, so **no dependency
checks are registered**. Readiness currently returns
`{"status": "ready", "checks": {}}`, meaning only that the application started
with valid configuration. The empty `checks` object is deliberate: no
dependency is reported as healthy until a real check exists. Each check will
be added with its integration and runs with a 2-second timeout. A failing
check is reported as `"fail"`; its error details go to the server log only.

### Request IDs

Every response carries an `X-Request-ID` header. A client may send its own
`X-Request-ID` (1–128 characters of `A–Z a–z 0–9 . _ -`); anything else is
replaced with a generated ID. The same ID appears in error responses and in
the server logs, so a reported error can be traced to its log entries.

### Error responses

All errors use the same JSON shape:

```json
{
  "error": {
    "code": "not_found",
    "message": "Not Found",
    "request_id": "0a1ad5b695204c92a3befd523a07144e"
  }
}
```

Validation errors (`422`, code `validation_error`) add a `details` list with
the `location`, `message` and `type` of each invalid field, without echoing
the submitted values. Unexpected errors return a generic `500` with code
`internal_error`; the stack trace is logged on the server only. Error
responses, including `500`, carry CORS headers for configured origins only.

**Error message policy (for contributors).** Only text written for clients is
returned to clients:

* Raise `app.core.errors.ApiError(status, "Public message", code="...")` to
  return a specific message. Treat that message as visible to end users.
* A plain `HTTPException` keeps its status code and headers, but its `detail`
  is replaced by the standard reason phrase (for example `"Forbidden"`), so
  internal text such as `str(database_error)` can never reach a client.
