# AegisRAG

AegisRAG is a security-aware Retrieval-Augmented Generation (RAG) service. It
will answer questions from private documents while enforcing authentication,
role-based access control and document-level permissions *inside* the
retrieval pipeline, so that unauthorized content never reaches the language
model.

> **Status: identity and access control.** Implemented and tested: the
> FastAPI foundation (configuration, health checks, request IDs, structured
> logging, error handling, CORS), the PostgreSQL infrastructure, and
> authentication, user management, role-based access control and
> document-level access control. Documents currently hold **metadata and
> permissions only**: document upload, text extraction, ChromaDB, embeddings,
> Ollama and the RAG pipeline are **planned and not implemented yet**.

## Technology stack

| Component | Technology | Status |
|---|---|---|
| Language | Python 3.13 | In use |
| Web framework / server | FastAPI, Uvicorn | In use |
| Validation and settings | Pydantic, pydantic-settings | In use |
| Testing | pytest, HTTPX | In use |
| Relational database | PostgreSQL 18, SQLAlchemy 2.1, Psycopg 3, Alembic | In use |
| Vector database | ChromaDB | Planned |
| Embeddings | Sentence Transformers | Planned |
| LLM runtime | Ollama (Qwen3:4b) | Planned |
| Authentication | JWT (PyJWT, HS256), Argon2id password hashing (argon2-cffi) | In use |
| Deployment | Docker, Docker Compose | Local PostgreSQL only; application image planned |

## Project layout

```text
app/
├── main.py                  Application factory (create_app)
├── api/
│   ├── deps.py              Shared dependencies (session, current user, permissions, rate limits)
│   ├── errors.py            Maps service errors to HTTP responses
│   ├── root.py              GET /
│   └── v1/
│       ├── router.py        Collects all v1 endpoints
│       └── endpoints/
│           ├── health.py    Liveness and readiness probes
│           ├── auth.py      Registration, login, tokens, password change
│           ├── users.py     User administration and role assignment
│           ├── roles.py     Roles and the permission catalogue
│           └── documents.py Documents, document permissions, ownership
├── core/
│   ├── config.py            Settings (environment variables / .env)
│   ├── errors.py            Consistent JSON error responses
│   ├── logging.py           JSON logging with request IDs
│   └── middleware.py        Request ID and request logging middleware
├── db/
│   ├── base.py              Declarative Base, naming conventions, mixins
│   ├── session.py           Engine, pool, session factory (Database)
│   └── models/              Users, roles, permissions, refresh tokens, documents
├── schemas/                 Pydantic request and response models
├── security/                Passwords, tokens, permission catalogue, principal, rate limiter
└── services/                Business logic: auth, sessions, users, roles, documents, document access
scripts/create_admin.py      Creates or promotes an administrator
tests/
├── unit/                    Isolated component tests
├── integration/             In-process API tests and PostgreSQL tests
└── security/                Information disclosure, CORS, injection tests
migrations/                  Alembic environment and migration scripts
docs/security/               Security design and known limitations
scripts/postgres/init/       Creates the test database in the container
alembic.ini                  Alembic configuration (contains no credentials)
docker-compose.yml           Local PostgreSQL for development and tests
```

## Local development setup (Windows PowerShell)

Prerequisites: Python 3.13, Git, Docker Desktop (for PostgreSQL) and, on
Windows, the PostgreSQL client library (see [Windows notes](#windows-notes)).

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
| `AEGIS_DATABASE_URL` | unset | PostgreSQL URL, `postgresql+psycopg://user:password@host:5432/dbname`. Secret. Optional in development (no database is used when unset); **required in production**. |
| `AEGIS_DATABASE_POOL_SIZE` | `5` | Connections kept open per process |
| `AEGIS_DATABASE_MAX_OVERFLOW` | `10` | Extra connections allowed under load |
| `AEGIS_DATABASE_POOL_TIMEOUT_SECONDS` | `10` | Wait for a free pooled connection before failing |
| `AEGIS_DATABASE_CONNECT_TIMEOUT_SECONDS` | `5` | Wait for PostgreSQL to accept a connection |
| `AEGIS_DATABASE_STATEMENT_TIMEOUT_MS` | `30000` | Server-side limit per SQL statement; `0` disables it |
| `AEGIS_TEST_DATABASE_URL` | unset | Test database for the PostgreSQL tests only. Its name must end in `_test`. Never used by the application. |
| `AEGIS_JWT_SECRET_KEY` | unset | Access-token signing key. Secret, at least 32 random bytes. Without it, authentication is unavailable (`503`); **required in production**. Changing it signs everyone out. |
| `AEGIS_JWT_ISSUER`, `AEGIS_JWT_AUDIENCE` | `aegisrag`, `aegisrag-api` | Token `iss` and `aud` claims, checked on every request |
| `AEGIS_ACCESS_TOKEN_TTL_MINUTES` | `15` | Access-token lifetime (1–60) |
| `AEGIS_REFRESH_TOKEN_TTL_DAYS` | `7` | Refresh-token lifetime without use |
| `AEGIS_REFRESH_SESSION_MAX_DAYS` | `30` | Absolute limit of a login session, however often it is refreshed |
| `AEGIS_ALLOW_SELF_REGISTRATION` | unset | Unset: on in development, off in production |
| `AEGIS_PASSWORD_HASH_TIME_COST`, `_MEMORY_KIB`, `_PARALLELISM` | `3`, `65536`, `4` | Argon2id cost. Production requires at least 2 iterations and 19456 KiB. |
| `AEGIS_PASSWORD_HASH_MAX_CONCURRENCY` | `4` | Simultaneous password hashes per process (each uses the memory above) |
| `AEGIS_LOGIN_MAX_FAILED_ATTEMPTS`, `AEGIS_LOGIN_LOCKOUT_MINUTES` | `5`, `15` | Account lockout after consecutive failed logins |
| `AEGIS_AUTH_RATE_LIMIT_PER_MINUTE` | `20` | Per client IP, per operation (login, registration, refresh, password change) |

Generate a signing key with:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

The `POSTGRES_*` variables in `.env` configure only the local PostgreSQL
container (`docker-compose.yml`); keep them consistent with the URLs above.
Special characters in a password must be percent-encoded in a URL
(`@` → `%40`, `/` → `%2F`, `:` → `%3A`).

Invalid values stop the application at start-up with a clear validation error.

In `production`, the interactive API docs (`/docs`, `/redoc`,
`/openapi.json`) are disabled.

## Database

### Architecture

* **PostgreSQL is the authoritative store** for structured data: users,
  roles, permissions, refresh tokens, document ownership and document
  permissions (audit events will follow). ChromaDB will hold embeddings only
  and is never used to decide who may see what.
* **SQLAlchemy 2.1 (synchronous ORM) with Psycopg 3.** Endpoints that use the
  database are declared with `def` (not `async def`), so FastAPI runs them in
  its thread pool and blocking database calls never stall the event loop.
  The async driver is not used because it does not work with the event loop
  Python uses on Windows.
* **Lifecycle.** Nothing connects at import time. On start-up the lifespan
  creates one `Database` (engine, pool, session factory) on
  `app.state.database` and registers the `postgres` readiness check; on
  shutdown it closes all pooled connections. The first connection is opened
  lazily, so a database that is down makes the app *not ready*, not crash.
* **Sessions and transactions.** `app.api.deps.DbSession` gives each request
  its own session. It never commits automatically: write code uses
  `with session.begin():`, which commits on success and rolls back on any
  exception. The session is always closed and anything uncommitted is rolled
  back.
* **Connection safety.** `pool_pre_ping` replaces dead connections,
  connections are recycled after 30 minutes, every statement has a server-side
  timeout, and SQL parameter values are hidden from error messages and logs
  (`hide_parameters`).
* **Models.** `app/db/base.py` defines the shared `Base` with constraint and
  index naming conventions, a UUID primary-key mixin and `created_at` /
  `updated_at` timestamp mixins (`timestamptz`). Models live in
  `app/db/models/`.

### Local PostgreSQL (Docker)

`docker-compose.yml` runs PostgreSQL 18 for development and tests only. It
listens on `127.0.0.1:5432` (not reachable from other machines) and keeps its
data in the `postgres-data` volume. On first start it creates two databases:
`aegisrag` (development) and `aegisrag_test` (tests only).

1. In `.env`, replace every `change-me` with a strong password of your own
   (the same value in `POSTGRES_PASSWORD` and both URLs). To generate one:

   ```powershell
   python -c "import secrets; print(secrets.token_hex(24))"
   ```

2. Start PostgreSQL and wait until it reports `healthy`:

   ```powershell
   docker compose up -d postgres
   docker compose ps
   ```

3. Apply the migrations:

   ```powershell
   alembic upgrade head
   ```

The password is fixed when the volume is first created. To start again from
an empty database (this **deletes all local data**):

```powershell
docker compose down --volumes
docker compose up -d postgres
```

### Database migrations

Alembic reads the database URL from `AEGIS_DATABASE_URL` (environment or
`.env`); `alembic.ini` contains no credentials. Migrations are **never run
automatically** when the application starts: apply them as a separate,
deliberate deployment step.

```powershell
alembic upgrade head                              # apply all migrations
alembic current                                   # show the database's revision
alembic history                                   # list all migrations
alembic downgrade -1                              # revert the latest migration
alembic revision --autogenerate -m "add users"    # create a migration from model changes
alembic check                                     # fail if models and migrations differ
alembic upgrade head --sql                        # print the SQL without running it
```

Migrations, in order: an empty baseline; users, roles and permissions (with
the permission catalogue and the built-in `admin` and `user` roles seeded);
refresh tokens; documents and document permissions. When adding a model:
create it under `app/db/models/`, import it in `app/db/models/__init__.py`,
run `alembic revision --autogenerate`, **review the generated script**
(autogenerate cannot detect everything, for example renames), then apply it.
Downgrades can delete data; never run them against production without a
backup.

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

## Authentication and access control

Full design, security events and known limitations:
[docs/security/authentication-and-access-control.md](docs/security/authentication-and-access-control.md).

### First-time setup

1. Set `AEGIS_JWT_SECRET_KEY` in `.env` (see
   [Environment configuration](#environment-configuration)).
2. Apply the migrations: `alembic upgrade head`.
3. Create the first administrator. Administrators can only be created this
   way, never through the API. The password is prompted for twice and not
   echoed:

   ```powershell
   python -m scripts.create_admin --email admin@example.com
   ```

   `--promote-existing` gives the `admin` role to an existing account
   instead; `--password-stdin` reads the password from standard input for
   automated setups.

### How it works

* **Sign in** with `POST /api/v1/auth/login`. The response holds a
  15-minute **access token** (send it as `Authorization: Bearer <token>`)
  and a **refresh token**. `POST /api/v1/auth/refresh` exchanges the refresh
  token for a new pair; each refresh token works once, and reusing one ends
  that login session.
* **Roles and permissions.** Endpoints require permissions such as
  `users:manage` or `documents:create`, never role names. The built-in roles
  are `admin` and `user`; further roles are created through `/api/v1/roles`.
  Role and permission changes apply on the next request, because they are
  read from PostgreSQL every time rather than stored in the token.
* **Documents.** The creator owns a document. Owners share it with users or
  roles at `read`, `write`, `delete` or `admin` level. Without access, a
  document answers `404`, exactly as if it did not exist.
* **Administrators manage but do not read documents.** They can view and
  change any document's permissions and owner, but cannot read, rename or
  delete documents, or grant themselves access.

## Running the tests

```powershell
python -m pytest
```

The tests need no running server, vector store or LLM. They ignore your
`.env` file and any `AEGIS_*` environment variables, with one exception: the
PostgreSQL tests (marker `postgres`) read `AEGIS_TEST_DATABASE_URL` from the
environment or `.env` and run against that real database.

* Start the container first (`docker compose up -d postgres`).
* The database name must end in `_test`, and it must differ from
  `AEGIS_DATABASE_URL`; otherwise the test run stops immediately. This keeps
  tests away from development and production data.
* If `AEGIS_TEST_DATABASE_URL` is not set, the PostgreSQL tests are
  **skipped** and listed as skipped in the summary. SQLite is never used as
  a substitute.
* The tests create and drop their own scratch tables, and the migration tests
  upgrade and downgrade the test database's schema.

Run one group:

```powershell
python -m pytest tests/unit
python -m pytest tests/integration
python -m pytest tests/security
python -m pytest -m postgres          # PostgreSQL tests only
python -m pytest -m "not postgres"    # everything else
```

## Available endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Service name, API prefix and docs link (docs link is `null` in production) |
| GET | `/api/v1/health/live` | Liveness: `200 {"status": "alive"}` while the process can serve requests. Never checks dependencies. |
| GET | `/api/v1/health/ready` | Readiness: `200` when every registered dependency check passes, `503` otherwise. |
| GET | `/docs`, `/redoc`, `/openapi.json` | Interactive API documentation (development only) |

Authentication (`/api/v1/auth`):

| Method | Path | Access | Description |
|---|---|---|---|
| POST | `/register` | Anyone, when self-registration is on | Create a `user` account. Always `202`. |
| POST | `/login` | Anyone | Access and refresh tokens |
| POST | `/refresh` | Refresh token | Rotate the refresh token, new access token |
| POST | `/logout` | Refresh token | End that session |
| POST | `/logout-all` | Signed in | End every session and invalidate all access tokens |
| POST | `/password` | Signed in | Change password; ends other sessions, returns new tokens |
| GET | `/me` | Signed in | The current user, roles and permissions |

Administration:

| Method | Path | Permission |
|---|---|---|
| GET | `/api/v1/users`, `/api/v1/users/{id}` | `users:read` |
| PATCH | `/api/v1/users/{id}` (status, display name) | `users:manage` |
| POST | `/api/v1/users/{id}/unlock` | `users:manage` |
| PUT, DELETE | `/api/v1/users/{id}/roles/{role}` | `roles:assign` |
| GET | `/api/v1/roles`, `/api/v1/roles/{name}`, `/api/v1/permissions` | `roles:read` |
| POST, PATCH, DELETE | `/api/v1/roles`, `/api/v1/roles/{name}` | `roles:manage` |

Documents (`/api/v1/documents`; "level" is the caller's access to that document):

| Method | Path | Required |
|---|---|---|
| POST | *(collection)*: create | `documents:create` |
| GET | *(collection)*: list | Lists documents the caller can read |
| GET | `/{id}` | `read` |
| PATCH | `/{id}` (rename) | `write` |
| DELETE | `/{id}` | `delete` |
| GET | `/{id}/permissions` | Owner, `admin` level or `documents:manage_any` |
| PUT, DELETE | `/{id}/permissions/users/{user_id}`, `/{id}/permissions/roles/{role}` | Owner, `admin` level or `documents:manage_any` |
| DELETE | `/{id}/permissions/me` | Signed in (leave a shared document) |
| POST | `/{id}/owner` (transfer ownership) | Owner or `documents:manage_any` |

### Readiness: current behaviour

When `AEGIS_DATABASE_URL` is set, readiness runs a `postgres` check
(`SELECT 1` in a worker thread, 2-second timeout):

* `200 {"status": "ready", "checks": {"postgres": {"status": "pass"}}}`
* `503 {"status": "not_ready", "checks": {"postgres": {"status": "fail"}}}`
  when PostgreSQL is down or slow. The reason goes to the server log only
  (as the exception type); no URL, host or error text is returned.

Without a database URL the `checks` object is empty. ChromaDB and Ollama
checks will be added with their integrations. Liveness never checks
dependencies.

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

**Database errors in logs.** PostgreSQL error messages can contain row
values (`Key (email)=(...) already exists`), and connection errors name hosts
and users. When a logged exception involves SQLAlchemy or Psycopg, the log
entry keeps the stack frames but withholds every exception message, and adds
`error_type`, `error_chain`, `db_operation` (SQL verb), `db_sqlstate`,
`db_table`, `db_constraint` and the request ID. This applies to the
application's logs, Uvicorn's `Exception in ASGI application` log and the
connection pool's log (`app/core/exception_logging.py`). Always pass
exceptions to the logger as `exc_info`; never format them into the message.

## Windows notes

### PostgreSQL client library (libpq)

Psycopg needs `libpq`, the PostgreSQL client library. On Linux (CI,
containers, production) it comes from the `psycopg-binary` package. On
Windows that package is not installed (see the marker in `requirements.txt`),
because Windows **Smart App Control** blocks its unsigned bundled DLL. Psycopg
instead uses the signed `libpq.dll` from the official PostgreSQL installer:

1. Install PostgreSQL's client tools. Either run the EDB installer from
   <https://www.postgresql.org/download/windows/> and select only
   **Command Line Tools**, or:

   ```powershell
   winget install --id PostgreSQL.PostgreSQL.18 --source winget
   ```

   (winget installs the full server too; you can disable its Windows service,
   since the project uses the Docker container.)

2. Add its `bin` folder to your user `PATH`, then open a new terminal:

   ```powershell
   [Environment]::SetEnvironmentVariable("Path", [Environment]::GetEnvironmentVariable("Path", "User") + ";C:\Program Files\PostgreSQL\18\bin", "User")
   ```

3. Check that Psycopg finds it:

   ```powershell
   python -c "import psycopg; print(psycopg.pq.__impl__, psycopg.pq.version())"
   ```

   Expected: `python 180000` or similar.

### SQLAlchemy on machines with Smart App Control

Smart App Control also blocks SQLAlchemy's optional compiled extensions
(`ImportError: DLL load failed ... An Application Control policy has blocked
this file`). Reinstall SQLAlchemy in its pure-Python form, which is
functionally identical and slightly slower:

```powershell
$env:DISABLE_SQLALCHEMY_CEXT = "1"
python -m pip install --force-reinstall --no-deps --no-binary sqlalchemy sqlalchemy==2.1.10
Remove-Item Env:DISABLE_SQLALCHEMY_CEXT
```

Do not turn Smart App Control off to work around this.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ImportError: no pq wrapper available` / `libpq library not found` | libpq is not on `PATH`. See [Windows notes](#postgresql-client-library-libpq). |
| `DLL load failed ... Application Control policy has blocked this file` | Smart App Control blocked a compiled module. See [Windows notes](#sqlalchemy-on-machines-with-smart-app-control). |
| `docker compose up` fails with `Set POSTGRES_PASSWORD in .env` | `.env` is missing or has no `POSTGRES_PASSWORD`. Copy `.env.example` to `.env` and set it. |
| `password authentication failed` | The URL's password differs from the one the volume was created with. Fix the URL, or recreate the volume (`docker compose down --volumes`, deletes local data). |
| Each connection takes about 2 seconds; readiness times out | The URL uses `localhost`, which Windows tries as IPv6 `::1` first, where the container does not listen. Use `127.0.0.1` in the URLs. |
| Port 5432 already in use | Another PostgreSQL is running. Set `POSTGRES_PORT=5433` in `.env` and use port 5433 in both URLs. |
| Readiness returns `503` with `postgres: fail` | PostgreSQL is not running or not reachable. Check `docker compose ps` and the `readiness_check_failed` log entry for the error type. |
| Tests stop with `must name a database ending in '_test'` | `AEGIS_TEST_DATABASE_URL` points at a non-test database. This is the safety guard; fix the URL. |
| PostgreSQL tests are skipped | `AEGIS_TEST_DATABASE_URL` is not set. |
| `alembic` reports `AEGIS_DATABASE_URL is not set` | Set it in `.env` or the environment. |
| Authentication endpoints return `503 auth_not_configured` | `AEGIS_JWT_SECRET_KEY` is not set. |
| `python scripts/create_admin.py` fails with `No module named 'app'` | Run it as a module from the project root: `python -m scripts.create_admin`. |
