# RAG backend: implementation progress

Working checklist for the RAG milestone (embeddings, ChromaDB, secure
retrieval, generation, citations, worker, deployment). Updated as each stage
is finished and tested. Nothing here is committed until the developer
approves; see "Session log" for the state at the end of each session.

## Decisions (approved by the developer, 2026-12-22)

* **Embeddings through Ollama** (`/api/embed`, model `nomic-embed-text`,
  768 dimensions), behind an `Embedder` interface. Sentence Transformers was
  the first choice, but Smart App Control blocks PyTorch (`torch._C`),
  scikit-learn and gRPC on the development machine (tested in a throwaway
  venv, then deleted). A Sentence Transformers embedder can be added later
  for the Linux image without touching callers.
* **ChromaDB server** (`chromadb/chroma:1.5.9` container) reached through a
  small client on `httpx` (Chroma's v2 REST API), because `chromadb-client`
  imports gRPC (blocked) through OpenTelemetry. No new Python packages;
  `httpx` moves from the development to the runtime requirements.
* **Generation**: Ollama `/api/chat`, `qwen3:4b`. Thinking is requested
  explicitly (`think: true`) because with `think: false` Qwen3 writes its
  reasoning into the answer; the `thinking` field is discarded, never
  returned or logged.

## Design rules

* PostgreSQL is authoritative for documents, chunks, ownership and access.
  ChromaDB stores **only** chunk IDs, embeddings and retrieval metadata
  (document ID, chunk index, pages, content hash): no chunk text, no ACL.
* Every chunk text that enters a prompt is loaded from PostgreSQL by chunk
  ID, its document ID taken from PostgreSQL (never from Chroma metadata),
  and its document re-checked with `authorized_subset` twice: after
  retrieval and immediately before generation.
* Permission, role and ownership changes need no vector-store update,
  because the vector store holds no access information.
* A document is `ready` only after its vectors are stored in ChromaDB; the
  embedding model used is recorded on the document.
* The processing queue is PostgreSQL (`document_sources.status`); a worker
  process loops over it. In-process background tasks remain an option for
  development only.

## Stages

| # | Stage | State |
|---|---|---|
| 1 | Embedding infrastructure (`app/rag/embeddings.py`, `app/rag/ollama.py`) | done: 38 unit tests |
| 2 | ChromaDB client and vector store (`app/rag/vector_store.py`) | done: 30 unit, 11 real-Chroma tests |
| 3 | Indexing in the ingestion lifecycle (`app/rag/indexing.py`), migration `9c41d7e2a5b8`, consistency checks (`app/services/index_maintenance.py`) | done: 21 PostgreSQL tests |
| 4 | Secure retrieval (`app/services/retrieval.py`) | done: 31 PostgreSQL tests |
| 5 | LLM client (`app/rag/llm.py`), prompts (`app/rag/prompting.py`), injection screening (`app/security/prompt_injection.py`), answer validation (`app/rag/answers.py`) | done: 17 + 57 unit tests |
| 6 | `AnswerService` (`app/services/answering.py`), `POST /search`, `POST /query`, wiring (`app/rag/components.py`), readiness checks | done: 14 API tests |
| 7 | Security evaluation (`tests/security/test_rag_security.py`), live pipeline (`tests/integration/test_live_rag.py`), mutation checks | done: 35 security tests, 3 live tests; 21 mutations, 20 killed, 1 equivalent |
| 8 | Worker (`scripts/worker.py`), index commands, Dockerfile, Compose profiles and production override, CI workflow, documentation | done: worker and command tests; image built; full stack verified under a separate Compose project |

## Session log

* 2026-12-22: environment checked (Ollama 0.40.24 with `qwen3:4b` and
  `nomic-embed-text`; Docker 29.8; Chroma 1.5.9 image pulled); APIs probed;
  design recorded. Baseline: 1193 tests passing, Phase 8 uncommitted.
* 2026-12-22: stages 1 to 7 implemented and tested. Real services: Chroma
  integration 11 passed; live pipeline (PostgreSQL + Chroma + Ollama) 3
  passed in 94 s. Mutation checks of the retrieval, revalidation, answer,
  prompt, store, ACL and indexing guards: all killed except the empty-filter
  guard in `ChromaVectorStore.query` (equivalent: with no IDs the batch
  loop sends nothing). Next: stage 8.
* 2026-12-22: stage 8 done. Image `aegisrag:local` (272 MB, non-root,
  `pip check` clean, no `.env`). Compose project `aegisrag-verify` (own
  ports and volumes): migrations, API and worker healthy, readiness
  `postgres`, `chroma` and `ollama` pass (host Ollama via
  host.docker.internal); upload, worker indexing, search and an answered,
  cited question worked; no document text in the logs; the stack and its
  volumes were removed afterwards. Fixed unclosed Chroma clients in
  `tests/integration/test_chroma_store.py` (the cause of the earlier
  order-dependent `test_database` failure: ResourceWarning under
  `-W error`). Final run with all real services: 1468 passed, 0 skipped
  (915 unit, 454 integration, 99 security). Alembic upgrade, check,
  downgrade to base and upgrade on the test database clean. Nothing
  committed. Next: developer review and commit approval; CI has not run on
  GitHub yet.
