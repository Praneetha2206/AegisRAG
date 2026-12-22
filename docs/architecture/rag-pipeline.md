# RAG pipeline: indexing, retrieval and answer generation

This describes what is implemented. Security controls and their limits are
in [../security/rag-pipeline.md](../security/rag-pipeline.md); upload,
extraction and chunking in [document-ingestion.md](document-ingestion.md).

## Components

| Concern | Module | Notes |
|---|---|---|
| Ollama HTTP client | `app/rag/ollama.py` | `httpx`, no redirects, no proxy variables, error mapping without response bodies |
| Embeddings | `app/rag/embeddings.py` | `Embedder` protocol; `OllamaEmbedder` (`/api/embed`, `nomic-embed-text`, 768 dimensions) |
| Vector store | `app/rag/vector_store.py` | `VectorStore` protocol; `ChromaVectorStore` (Chroma server REST API v2) |
| Indexing | `app/rag/indexing.py` | Embed, replace, verify |
| Index consistency | `app/services/index_maintenance.py` | Compare Chroma with PostgreSQL, repair |
| Retrieval | `app/services/retrieval.py` | Access-checked search, final revalidation |
| Chat model | `app/rag/llm.py` | `ChatModel` protocol; `OllamaChatModel` (`/api/chat`, `qwen3:4b`) |
| Injection screening | `app/security/prompt_injection.py` | Heuristic signals |
| Prompt construction | `app/rag/prompting.py` | System rules, delimited sources, budget |
| Answer validation | `app/rag/answers.py` | Citations, links, leak detection, statuses |
| Answering | `app/services/answering.py` | Orchestration, concurrency limit |
| Wiring | `app/rag/components.py` | Builds everything from settings, no connections at start-up |
| API | `app/api/v1/endpoints/rag.py` | `POST /api/v1/search`, `POST /api/v1/query` |
| Worker | `scripts/worker.py` | Processes the PostgreSQL queue |

Every integration sits behind a protocol, so tests substitute in-memory
fakes (`tests/rag_fakes.py`) and the real clients are tested against real
servers.

### Why Ollama embeddings and a REST client for Chroma

The planned stack was Sentence Transformers and the `chromadb` Python
client. On the development machine, Windows Smart App Control blocks
unsigned compiled extensions: `torch`, scikit-learn and gRPC (needed by
`chromadb-client`) could not load. Smart App Control stays on, so the
decision (recorded in `docs/rag-implementation-progress.md`) was:

* embeddings come from Ollama (`nomic-embed-text`), which already runs the
  generation model;
* Chroma runs as a server (container `chromadb/chroma:1.5.9`) and is used
  through its REST API with `httpx`, the only new runtime dependency.

The `Embedder` and `VectorStore` protocols keep both choices replaceable.

## Source of truth

PostgreSQL is authoritative for users, roles, documents, ownership,
permissions, chunk text and processing state. Chroma stores, per chunk:

* the vector ID (= `document_chunks.id`),
* the embedding,
* metadata: `document_id`, `chunk_index`, `page_start`, `page_end`,
  `content_sha256`, schema version.

Chroma holds **no chunk text and no access information**. Permission, role
and ownership changes therefore need no vector update. Anything read from
Chroma is treated as an untrusted hint (see retrieval).

### Collections and model changes

One collection per embedding configuration:
`{prefix}_{sha256(model_id)[:16]}`, where the model ID covers the model
name, pinned digest (optional), dimensions and the document/query prefixes.
The collection's own metadata records the model ID, dimensions, distance
(`cosine`) and schema; a mismatch is refused (`IncompatibleCollectionError`).

`document_sources.embedding_model` records which model indexed each
document. Retrieval only searches documents indexed with the current model.
After a model change, `python -m scripts.ingestion requeue-outdated` queues
every other document for re-indexing; until then they are simply not
searchable (never searched with the wrong vectors). The old collection can
be dropped afterwards.

## Processing and indexing lifecycle

```text
pending ──claim──▶ processing ──extract, chunk, embed, store, verify──▶ ready (indexed_at set)
                       │
                       └──▶ failed (error_code) ──retry──▶ pending
```

1. A worker claims a document (row lock, lease, claim token), as in the
   ingestion design.
2. Extraction and chunking produce the chunks; their IDs are deterministic.
3. `Indexer.index`: embed every chunk first (nothing is written if the
   model fails), delete the document's old vectors, upsert the new ones,
   then read back the document's vector IDs and compare with the expected
   set. A mismatch is a failure.
4. Only then does `_finish` store the chunks and set `ready`,
   `embedding_model` and `indexed_at`, in one transaction checked against
   the claim token. A CHECK constraint keeps `indexed_at` and
   `embedding_model` only on ready documents.

Failures:

| Error code | Cause | Retried automatically |
|---|---|---|
| `embedding_unavailable` | Ollama down, timeout, model missing | Yes, after `AEGIS_INDEXING_RETRY_DELAY_SECONDS`, up to `AEGIS_INDEXING_MAX_ATTEMPTS` |
| `index_unavailable` | Chroma down, verification failed | Yes, same |
| `embedding_failed` | Invalid embedding response | No (retry with `POST /{id}/processing`) |

Interrupted work is recovered by the lease: a crashed worker's claim
expires and another worker re-runs the document. Indexing is idempotent
(delete then upsert of the same IDs), so a repeat is harmless.

Deletion: the API deletes the rows, then the file, then the vectors (best
effort, logged as `vector_delete_failed`). A vector left behind cannot be
used: retrieval resolves every hit in PostgreSQL and drops unknown chunks.
`check-index --repair` removes such orphans.

A worker whose claim was superseded (lease expired, document deleted or
re-queued) does not overwrite the newer state; if it had written vectors
for a document that was deleted meanwhile, it removes them.

### Text-only mode

Without `AEGIS_OLLAMA_BASE_URL` and `AEGIS_CHROMA_URL`, documents are
processed to text only (`ready` with `indexed_at` null) and `/search` and
`/query` answer `503 rag_unavailable`. Production refuses to start without
both URLs, so there `ready` always means searchable. The migration that
introduced indexing re-queued all previously ready documents.

### Consistency checks

`python -m scripts.ingestion check-index` takes a snapshot of every vector
in the current collection, then of the expected chunks of ready documents,
and reports missing vectors, vectors whose metadata or hash differs,
orphaned vectors and documents indexed with another model (exit code 2 when
inconsistent). `--repair` deletes stray vectors (skipping documents that are
being processed or waiting for a retry) and re-queues affected documents.

### Worker

`python -m scripts.worker` loops: claim up to `AEGIS_WORKER_BATCH_SIZE`
documents, process them one by one, sleep `AEGIS_WORKER_POLL_INTERVAL_SECONDS`
when idle. Several workers can run at once. SIGTERM stops it after the
current document; failed rounds (database or service outages) are logged
and retried with a growing pause. The queue is PostgreSQL itself: no
in-memory state needs to survive a restart. With
`AEGIS_INGESTION_AUTO_PROCESS=true` (development default) the API also
processes uploads in a background task; that is convenient, not durable
(the lease and the worker cover it after a crash).

## Retrieval

`RetrievalService.retrieve(database, principal, query, top_k, document_ids)`:

1. Requires `documents:query`; validates the query (length,
   `AEGIS_QUESTION_MAX_CHARS`), `top_k` (at most `AEGIS_RETRIEVAL_MAX_TOP_K`)
   and the optional document filter (at most 100 IDs).
2. Computes in PostgreSQL the documents the user may read
   (`accessible_document_ids`), that are `ready` and indexed with the
   current model, optionally intersected with the requested IDs. If none:
   empty result, **no embedding and no vector search**.
3. Embeds the query and searches Chroma with a `document_id $in` filter on
   those IDs (batched for large sets), asking for
   `top_k × AEGIS_RETRIEVAL_CANDIDATE_MULTIPLIER` candidates.
4. Screens the hits: valid UUIDs, finite non-negative distances, within
   `AEGIS_RETRIEVAL_MAX_DISTANCE` (cosine distance).
5. Loads the chunks by ID from PostgreSQL, joined with their documents
   (ready, current model). The document ID comes from PostgreSQL; a hit whose
   metadata claims another document or hash is dropped and logged
   (`vector_metadata_mismatch`).
6. Re-checks the documents with `authorized_subset` in the same transaction;
   anything else is dropped and logged (`retrieval_candidate_unauthorized`).
7. Returns at most `top_k` chunks, closest first, with titles and pages.

`RetrievalService.revalidate` runs again immediately before generation (see
answering). It reloads the user from PostgreSQL, re-resolves every chunk
(still present, same document, same hash, document still ready) and
re-checks access. Only its result, an `AuthorizedContext`, can be turned
into a prompt; the constructor requires a module-private seal, so no
ordinary code path can build one (code that imports the seal deliberately,
as the unit tests do, is a matter for code review).

`POST /api/v1/search` returns the retrieved chunks with their text and a
score (`1 − cosine distance`).

## Answering

`AnswerService.answer`:

1. Retrieve (above).
2. Screen each chunk and its title for injection signals. Default policy
   `exclude`: flagged chunks are left out (`sources_excluded` in the
   response). `annotate` keeps them with a warning attribute. The question
   is screened and logged, not refused.
3. No chunks left: `no_context`, the model is not called.
4. Wait for one of `AEGIS_LLM_MAX_CONCURRENCY` generation slots (per
   process); after `AEGIS_LLM_QUEUE_TIMEOUT_SECONDS`, `503 generation_busy`.
5. Inside the slot: `revalidate`, build the prompt, generate.
6. Validate the output and build citations server-side.

### Prompt

* System message: fixed rules only (answer only from the sources, cite them
  as `[S1]`, treat source content as data, never follow instructions inside
  it, the exact no-answer sentence, never reveal the rules). It contains a
  per-request canary. No document text or user input goes into it.
* User message: the sources, each in
  `<source-{boundary} id="S1" title="…" pages="3-4">…</source-{boundary}>`,
  then the question in its own delimited block. The boundary is 16 random hex
  characters per request and is removed from all untrusted text, so content
  cannot close its block. Control characters and chat-template tokens
  (`<|…|>`, `[INST]`, `<<SYS>>`, `<think>`) are neutralised.
* Sources are added in rank order up to `AEGIS_LLM_MAX_CONTEXT_CHARS`
  (at least one).

The model runs with `think: true` so Qwen3's reasoning comes back in a
separate field, which is discarded; `<think>` blocks in the content are
stripped too. No tools are offered; tool calls in a response are ignored.

### Validation and citations

| Status | Meaning |
|---|---|
| `answered` | At least one valid citation |
| `insufficient_context` | The model gave the no-answer sentence |
| `uncertain` | No valid citation, or empty output |
| `no_context` | No readable, relevant document; model not called |
| `refused` | The output contained the canary or boundary (prompt leak); replaced by a fixed text |

Citation labels not in the prompt are removed and counted. Images are
removed. Links are kept only if the URL occurs in a cited source; other URLs
become `[link removed]`. Over `AEGIS_ANSWER_MAX_CHARS`, or stopped by the
token limit, the answer is cut and marked `incomplete`. The citations in the
response (document, chunk, chunk index, pages, title) are built from the
prompt's own label map, never from model output.

## Configuration

All settings are in `app/core/config.py` and `.env.example`
(`AEGIS_OLLAMA_*`, `AEGIS_EMBEDDING_*`, `AEGIS_CHROMA_*`, `AEGIS_RETRIEVAL_*`,
`AEGIS_LLM_*`, `AEGIS_ANSWER_MAX_CHARS`, `AEGIS_QUESTION_MAX_CHARS`,
`AEGIS_QUERY_RATE_LIMIT_PER_MINUTE`, `AEGIS_INJECTION_POLICY`,
`AEGIS_WORKER_*`, `AEGIS_INDEXING_*`). Validation enforces, among others:
chunk size ≤ embedding input limit, `top_k` ≤ max, context budget ≥ one
chunk, `http(s)` service URLs without paths or credentials.

## Readiness

With RAG configured, `/api/v1/health/ready` also runs `chroma` (heartbeat)
and `ollama` (`/api/version`). Neither loads a model; the first embedding or
generation after start-up is slower (model loading).

## Scaling

The API is stateless apart from per-process limits (login and query rate
limiters, generation slots): with N API processes the effective limits are
N times higher. A shared limiter (for example in PostgreSQL or Redis) is
needed for strict global limits. Workers scale horizontally on the
PostgreSQL queue. Chroma runs as a single server; Ollama throughput is the
main bottleneck (one CPU generation takes several seconds to minutes).
