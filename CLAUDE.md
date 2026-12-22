# AegisRAG – Claude Code Development Instructions

## 1. Project Overview

AegisRAG is a Security-Aware Retrieval-Augmented Generation (RAG) System designed to provide reliable, context-aware answers from private documents while enforcing strict access control and protecting against security threats.

The objective is to develop a functional, secure and production-oriented document intelligence application.

Unlike conventional RAG applications, AegisRAG integrates security mechanisms directly into the retrieval and generation pipeline.

Core capabilities:

- Retrieval-Augmented Generation.
- Semantic and keyword-based retrieval.
- Locally hosted Large Language Models.
- User authentication.
- Role-Based Access Control (RBAC).
- Document-Level Access Control (ACL).
- Prompt injection protection.
- Security monitoring and audit logging.
- Automated security evaluation.
- Containerized deployment.

The application must ensure that users can retrieve information only from documents they are authorized to access.

## 2. Technology Stack

Use the following technologies unless a change is discussed and explicitly approved.

| Component | Technology |
|---|---|
| Programming Language | Python 3.13 |
| Backend Framework | FastAPI |
| API Server | Uvicorn |
| LLM Runtime | Ollama |
| Initial LLM | Qwen3:4b |
| Embedding Model | Ollama `nomic-embed-text` (approved replacement for Sentence Transformers, whose compiled dependencies Smart App Control blocks) |
| Vector Database | ChromaDB server, accessed through its REST API with HTTPX (the `chromadb` client needs gRPC, also blocked) |
| Relational Database | PostgreSQL |
| ORM and Migrations | SQLAlchemy 2.x (sync), Alembic |
| PostgreSQL Driver | Psycopg 3 |
| Data Validation | Pydantic |
| Authentication | JWT |
| Testing | Pytest |
| HTTP Client and Testing | HTTPX (runtime: Ollama and Chroma clients) |
| Containerization | Docker |
| Orchestration | Docker Compose |
| Version Control | Git and GitHub |

Do not introduce additional frameworks or dependencies without explaining their purpose and necessity.

Verify compatibility with Python 3.13 before recommending dependencies.

## 3. Project Architecture

Maintain a modular architecture.

Current intended structure:

```text
AegisRAG/
│
├── app/
│   ├── api/
│   │   └── v1/
│   │       ├── endpoints/
│   │       └── router.py
│   │
│   ├── core/
│   ├── db/
│   │   ├── base.py
│   │   ├── session.py
│   │   └── models/
│   ├── schemas/
│   ├── services/
│   ├── rag/
│   ├── security/
│   └── main.py
│
├── tests/
│   ├── unit/
│   ├── integration/
│   └── security/
│
├── migrations/
├── scripts/
├── data/
│   ├── uploads/
│   └── chroma/
│
├── docs/
│   ├── architecture/
│   └── security/
│
├── .github/
│   └── workflows/
│
├── .env.example
├── alembic.ini
├── .gitattributes
├── .gitignore
├── CLAUDE.md
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

The structure may evolve when implementation requirements become clearer.

Keep responsibilities separated:

- `api/`: REST API endpoints and routing.
- `core/`: Application configuration and shared infrastructure.
- `db/`: Database connections and models.
- `schemas/`: Pydantic schemas.
- `services/`: Application business logic.
- `rag/`: Document ingestion, chunking, embeddings, retrieval and generation.
- `security/`: Authentication, authorization, RBAC, ACL, prompt injection protection and auditing.
- `tests/`: Automated testing.

Avoid putting business logic directly inside API endpoint functions.

Do not create unnecessary abstractions or directories without a clear architectural reason.

## 4. Security Requirements

Security is the central differentiator of AegisRAG.

All security-sensitive functionality must be implemented carefully and tested.

### 4.1 Authentication

Implement:

- User registration.
- Secure password hashing.
- Login.
- JWT access tokens.
- Token validation.
- Protected API endpoints.

Never store plaintext passwords.

Never expose authentication secrets in source code or logs.

### 4.2 Role-Based Access Control

Implement configurable roles and permissions.

Initial roles:

- Administrator.
- Manager.
- Employee.
- Viewer.

Roles must determine which application operations a user can perform.

Avoid permanently hardcoding role permissions into unrelated application components.

### 4.3 Document-Level Access Control

Document permissions must be enforced during retrieval.

Critical requirement:

Unauthorized document chunks must NEVER enter the LLM context.

Do not rely exclusively on filtering the generated response.

Implement:

1. User authentication.
2. Role and permission verification.
3. Document-level access filtering during retrieval.
4. Validation of retrieved document references before generation.

Test for cross-user information leakage and permission bypasses.

### 4.4 Prompt Injection Protection

Investigate and implement layered protection against malicious instructions embedded in uploaded documents.

Potential mechanisms:

- Document content screening.
- Suspicious instruction detection.
- Separation of system instructions and retrieved content.
- Context isolation.
- Strict system prompts.
- Tool and action restrictions.
- Output validation.
- Security testing.

Do not claim that prompt injection can be completely prevented.

Evaluate the effectiveness and limitations of implemented controls.

### 4.5 Audit Logging

Record security-relevant events, including:

- Login attempts.
- Authentication failures.
- Document uploads.
- Permission changes.
- Access-denied events.
- Retrieval requests.
- Prompt injection detection events.
- Administrative actions.

Never log passwords, access tokens or unnecessary sensitive document contents.

## 5. RAG Pipeline

Develop the RAG pipeline incrementally.

### Stage 1: Basic RAG

Implement:

1. Document ingestion.
2. Text extraction.
3. Text preprocessing.
4. Chunking.
5. Embedding generation.
6. Vector storage.
7. Similarity search.
8. Context construction.
9. LLM response generation.

### Stage 2: Improved Retrieval

Investigate:

- Semantic search.
- BM25 keyword search.
- Hybrid retrieval.
- Reranking.
- Query rewriting.
- Metadata filtering.
- Context optimization.

### Stage 3: Advanced RAG

Potential extensions:

- Multi-query retrieval.
- Query decomposition.
- HyDE.
- Adaptive retrieval.
- Contextual compression.
- Retrieval evaluation.

Advanced techniques should only be implemented when they provide measurable value.

Do not introduce advanced RAG techniques before the basic pipeline works correctly.

## 6. Database Requirements

### PostgreSQL

Use PostgreSQL for structured application data:

- Users.
- Roles.
- Permissions.
- Document metadata.
- Document ACLs.
- Audit logs.

Use proper relational database design and constraints.

### ChromaDB

Use ChromaDB for:

- Document embeddings.
- Chunk representations.
- Retrieval metadata.

Ensure document identifiers and metadata support secure retrieval filtering.

Do not assume vector database metadata filtering alone is sufficient authorization enforcement.

## 7. Coding Standards

Follow these development standards:

- Use Python type hints.
- Follow PEP 8 conventions.
- Write descriptive function and variable names.
- Keep functions focused and manageable.
- Use Pydantic for request and response validation.
- Implement appropriate exception handling.
- Avoid duplicated logic.
- Use dependency injection where appropriate.
- Separate configuration from application logic.
- Document important architectural decisions.
- Avoid unnecessary dependencies.

Use asynchronous functionality appropriately within FastAPI.

Never silently introduce breaking architectural changes.

## 8. Testing Requirements

Testing is mandatory throughout development.

### Unit Tests

Test individual components:

- Chunking.
- Embedding generation.
- Retrieval.
- Authorization.
- Input validation.
- Security utilities.

### Integration Tests

Test interactions between:

- FastAPI and PostgreSQL.
- FastAPI and ChromaDB.
- Retrieval and generation.
- Authentication and protected endpoints.

### Security Tests

Test:

- Unauthenticated API access.
- Unauthorized document retrieval.
- RBAC bypass attempts.
- Modified retrieval parameters.
- Revoked document permissions.
- Malicious document instructions.
- Cross-user information leakage.
- Invalid authentication tokens.
- Unauthorized administrative actions.

Never consider a feature complete merely because its code has been generated.

Run relevant tests and verify their results.

Do not modify tests simply to make incorrect implementations pass.

## 9. Production and Deployment Requirements

Deployment is an explicit project objective.

AegisRAG must eventually be deployed as a working application.

Development decisions must account for production deployment from the beginning.

Requirements:

- Dockerized application.
- Docker Compose orchestration.
- PostgreSQL persistence.
- Persistent vector database storage.
- Environment-based configuration.
- Secure secret management.
- Database migrations.
- Health-check endpoints.
- Structured logging.
- Error handling.
- Automated tests.
- Reproducible deployment instructions.
- Production configuration.
- API security.
- Resource management.

Do not assume the production environment must use the same local Ollama configuration.

Evaluate hosting and model deployment requirements before selecting the final infrastructure.

Never expose secrets in Docker images, GitHub repositories or logs.

## 10. Development Workflow

Follow an incremental development approach.

For every new feature:

1. Explain the problem being solved.
2. Explain the relevant technical concepts.
3. Discuss the proposed implementation.
4. Identify affected files.
5. Implement only the required component.
6. Explain important code decisions.
7. Run relevant tests.
8. Fix identified problems.
9. Verify functionality.
10. Update documentation where necessary.

Do not generate the entire application in one prompt.

Do not move to the next major implementation stage until the current stage has been tested.

Before modifying existing files:

- Inspect the existing implementation.
- Understand its dependencies.
- Preserve working functionality.
- Avoid unnecessary rewrites.

Ask for approval before making major architectural changes or introducing substantial new dependencies.

## 11. Git and Version Control

Use Git throughout development.

Development practices:

- Make small, meaningful commits.
- Use descriptive commit messages.
- Keep `.env` and other secrets out of Git.
- Never commit uploaded private documents.
- Never commit local database files or generated vector storage.
- Review changes before committing.

Keep the GitHub repository synchronized with verified implementation milestones.

## 12. Documentation

Maintain the following documentation:

- README.md.
- Architecture documentation.
- API documentation.
- Security documentation.
- Installation instructions.
- Deployment instructions.
- Testing instructions.

Documentation must reflect the actual implementation.

Never document an unimplemented feature as completed.

## 13. Interaction Guidelines

Act as a senior software engineering mentor and development assistant.

The developer is building AegisRAG to strengthen practical skills in:

- AI and RAG engineering.
- Backend development.
- Application security.
- DevSecOps.
- Software architecture.
- Deployment and infrastructure.

Therefore:

- Explain concepts before implementation.
- Explain why a technology or design decision is appropriate.
- Provide commands suitable for Windows PowerShell unless otherwise specified.
- Give step-by-step instructions.
- Explain errors and their underlying causes.
- Challenge weak architectural decisions.
- Avoid unnecessary complexity.
- Encourage independent understanding rather than blind code acceptance.

Do not assume the developer already understands an advanced concept.

## 14. Current Development Status

Environment preparation:

- [x] Python 3.13 installed.
- [x] Git installed.
- [x] Docker Desktop installed.
- [x] Ollama installed.
- [x] Qwen3:4b downloaded.
- [x] Python virtual environment created.
- [x] Foundational dependencies installed.
- [x] PostgreSQL 18 client tools installed, `bin` on the user PATH (Psycopg uses the signed `libpq.dll`; Windows Smart App Control blocks `psycopg-binary`).
- [x] SQLAlchemy installed without compiled extensions (Smart App Control blocks them; see README, Windows notes).

Project foundation:

- [x] AegisRAG project directory created.
- [x] Initial folder structure created.
- [x] Git repository initialized.
- [x] `.gitignore` configured.
- [x] GitHub repository created.
- [x] Initial project commit pushed.
- [x] Foundational dependencies reviewed: runtime packages in `requirements.txt`, development and test packages in `requirements-dev.txt`.
- [x] Application settings implemented (`app/core/config.py`).
- [x] Initial FastAPI application implemented (`app/main.py` application factory).
- [x] Liveness and readiness endpoints implemented (`/api/v1/health/live`, `/api/v1/health/ready`).
- [x] Request IDs, structured request logging, consistent error responses and restrictive CORS implemented.
- [x] Initial unit, integration and security tests added.

Database infrastructure:

- [x] Database settings (`AEGIS_DATABASE_URL` as a secret, pool and timeout settings; required in production).
- [x] Synchronous SQLAlchemy engine, pool and session factory (`app/db/session.py`), created and disposed by the application lifespan.
- [x] Per-request session dependency with rollback and cleanup (`app/api/deps.py`).
- [x] Declarative `Base` with naming conventions, UUID primary-key and timestamp mixins (`app/db/base.py`). No domain models yet.
- [x] Alembic configured from application settings, with an empty baseline migration. Migrations are never run at start-up.
- [x] PostgreSQL readiness check (`postgres`, run in a worker thread).
- [x] Local PostgreSQL 18 via Docker Compose (development database `aegisrag`, test database `aegisrag_test`).
- [x] Database exceptions are logged without their messages or values: safe traceback plus type, SQL operation, SQLSTATE, table, constraint and request ID (`app/core/exception_logging.py`), on the application, Uvicorn and connection-pool loggers.
- [x] Unit tests, PostgreSQL integration tests (marker `postgres`, guarded test database) and database-error disclosure tests for API responses and logs.

Authentication, user management, RBAC and document access control (decisions D1–D6, see `docs/security/authentication-and-access-control.md`):

- [x] Argon2id password hashing (`argon2-cffi`), password policy, e-mail normalisation.
- [x] Registration (self-registration on in development, off in production), login with generic failures, account lockout, per-IP rate limiting (in memory).
- [x] JWT access tokens (`PyJWT`, HS256, 15 minutes, no roles in the token); the principal is loaded from PostgreSQL on every request.
- [x] Refresh tokens: hashed, rotated under a row lock, reuse detection revokes the family; logout, logout-all, password change.
- [x] Models and migrations: users, roles, permissions (seeded catalogue; built-in `admin` and `user` roles), refresh tokens, documents, document permissions.
- [x] RBAC with permission-based endpoint checks, no self-modification, delegation and target ceilings, last-administrator protection.
- [x] Document ACL: owner plus user and role grants at read/write/delete/admin levels; 404 without access; administrators manage but cannot read documents (`documents:read_any` granted to no role).
- [x] `accessible_document_ids` and `authorized_subset` (`app/services/document_access.py`) for the future retrieval pipeline.
- [x] Structured security events on the `aegisrag.security` logger, without personal data. No persistent audit table yet.
- [x] `scripts/create_admin.py` for the first administrator.
- [x] Unit, PostgreSQL integration and security tests, including IDOR, cross-user leakage and privilege-escalation tests.

Document ingestion (see `docs/architecture/document-ingestion.md` and `docs/security/document-ingestion.md`):

- [x] New dependencies `pypdf` (PDF text, installed without decryption support) and `python-multipart` (form parsing). DOCX is parsed with the standard library.
- [x] Authenticated upload (`POST /api/v1/documents/upload`, `documents:create`) of PDF, DOCX and TXT: declared size checked before the body is read and every received byte counted (chunked uploads included), extension, media type, signature and structure validated, sanitised display filename, owner from the token only, duplicates refused per owner. Upload transactions are bounded by PostgreSQL's `transaction_timeout` (PostgreSQL 17+), which makes the orphan clean-up safe.
- [x] `DocumentStorage` interface with `LocalFileStorage` (`app/core/storage.py`): random 128-bit keys, atomic writes via temporary files, no overwrite, key validation before any path is built.
- [x] Models and migration: `document_sources` (file metadata and processing state) and `document_chunks`, with CHECK constraints for every lifecycle invariant.
- [x] Extraction (`app/rag/extraction.py`) with page numbers for PDF, paragraphs for DOCX; limits on pages, characters, DOCX size and compression; DOCX XML parsed with Expat handlers that refuse DTDs, entities and external references in any encoding (UTF-16 included); a cooperative time limit; encrypted files refused.
- [x] Preprocessing (`app/rag/preprocessing.py`) and chunking (`app/rag/chunking.py`): configurable size and overlap, offsets, page ranges, deterministic chunk IDs.
- [x] Lifecycle `pending` → `processing` → `ready` / `failed` with atomic claims, leases, token-checked completion, retry (`POST /{id}/processing`), and background processing after upload.
- [x] Content download and chunk listing with ACL checks; deletion removes rows, then the stored file; `scripts/ingestion.py` (`process`, `clean-storage`).
- [x] Unit, PostgreSQL integration and security tests (concurrency, failures, IDOR, path traversal, hostile files, no content in logs) and mutation checks.

RAG pipeline and deployment foundation (see `docs/architecture/rag-pipeline.md`, `docs/security/rag-pipeline.md`, progress in `docs/rag-implementation-progress.md`):

- [x] Embeddings via Ollama (`app/rag/embeddings.py`): batching, validation, normalisation, retries, model ID with dimensions and prefixes, optional digest pinning. No model loaded at start-up or in health checks.
- [x] ChromaDB vector store (`app/rag/vector_store.py`): one collection per embedding model, compatibility checks, stable chunk IDs, metadata without text or ACLs, batched `$in` filters.
- [x] Indexing in the processing lifecycle (migration `9c41d7e2a5b8`): `ready` only after vectors are stored and verified, `embedding_model` and `indexed_at`, automatic retry of temporary failures, re-index after model change, deletion sync, consistency check and repair (`scripts/ingestion.py check-index`).
- [x] Secure retrieval (`app/services/retrieval.py`): PostgreSQL pre-filter, Chroma hits resolved and re-checked in PostgreSQL, final revalidation with a reloaded principal before generation, `AuthorizedContext` handover. New permission `documents:query`.
- [x] Generation (`app/rag/llm.py`, Qwen3 via Ollama), prompts with random boundaries and a canary (`app/rag/prompting.py`), injection screening (`app/security/prompt_injection.py`), answer validation and server-side citations (`app/rag/answers.py`), `AnswerService` with a concurrency limit.
- [x] `POST /api/v1/search` and `POST /api/v1/query`, per-user rate limit, `chroma` and `ollama` readiness checks.
- [x] Worker (`scripts/worker.py`), Dockerfile (non-root), Compose profiles `app` (migrate, api, worker) and `ollama`, production override, CI workflow (not yet run on GitHub).
- [x] Security evaluation of the central invariant (`tests/security/test_rag_security.py`), live tests against PostgreSQL, Chroma and Ollama, mutation checks.

Pending:

- [ ] Finalize CLAUDE.md.
- [ ] Persistent audit log (`audit_events`) and audit API.
- [ ] Scheduled clean-up of expired refresh tokens.
- [ ] Scheduled `scripts/ingestion.py clean-storage` and `check-index` runs; extraction in a killable child process (hard time and memory limits; see `docs/security/document-ingestion.md`).
- [ ] Shared (cross-process) rate limiting and generation limits.
- [ ] Evaluation of prompt-injection success rates against the real model; retrieval quality evaluation.
- [ ] Run the CI workflow on GitHub; TLS reverse proxy and secret management for a real deployment.

Important: Do not assume that planned application features have already been implemented.

Always inspect the actual source code and tests before reporting implementation status.

## 15. Immediate Development Objective

Completed milestones (verified with tests before each commit):

1. Repository hygiene and dependency files.
2. Typed application settings.
3. FastAPI backend foundation: application factory, health endpoints, request IDs, structured logging, error handling and CORS.
4. PostgreSQL database infrastructure: SQLAlchemy engine and sessions, Alembic migrations, PostgreSQL readiness check, local PostgreSQL via Docker Compose, safe database exception logging.
5. Authentication, user management, RBAC and document-level access control.
6. Document ingestion: secure upload and storage, text extraction, preprocessing, chunking and the processing lifecycle.
7. RAG backend and deployment foundation: embeddings, ChromaDB, indexing, secure retrieval, generation, citations, search and query API, worker, Docker image and Compose (uncommitted until the developer approves).

Next milestone: to be chosen by the developer (for example the persistent audit log, scheduled maintenance, or retrieval and injection evaluation). Start it only when the developer explicitly asks, and get approval for any new dependency before installing it.

Retrieval must keep using the existing document access control: filter with `accessible_document_ids`, re-check retrieved documents with `authorized_subset`, and revalidate (`RetrievalService.revalidate`) immediately before any chunk enters the LLM context. Prompts are built only from an `AuthorizedContext`. Never store document content without an owner and access rules; Chroma stores no chunk text.

PostgreSQL is the authoritative source for users, roles, document ownership and permissions. ChromaDB must never be used to make access-control decisions.

**Final principle: Build AegisRAG incrementally, securely and with production deployment as a continuous requirement.**