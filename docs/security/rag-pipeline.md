# RAG pipeline: security controls and limitations

Design: [../architecture/rag-pipeline.md](../architecture/rag-pipeline.md).
Access-control model: [authentication-and-access-control.md](authentication-and-access-control.md).

## Central invariant

> Text of a chunk whose document the user may not read never enters an LLM
> prompt, and every citation returned refers to a chunk that was in the
> prompt and that the user may read.

How it is enforced (each step is independent of the others):

1. **Authentication and permission.** `/search` and `/query` need a valid
   access token; the principal is loaded from PostgreSQL on every request
   and needs `documents:query` (granted to the built-in `admin` and `user`
   roles; custom roles need it explicitly).
2. **Pre-filter from PostgreSQL.** The searchable set is computed by
   `accessible_document_ids` (owner, user grants, role grants at `read` or
   higher, or `documents:read_any`). If it is empty, nothing is embedded or
   searched. `documents:manage_any` (administrators) does **not** imply
   read access.
3. **Vector search narrowed** to that set with a `document_id $in` filter.
   This only reduces work; it is not trusted.
4. **Every hit resolved in PostgreSQL.** Chunk text, document ID, title and
   pages come from PostgreSQL by chunk ID. Chroma metadata that disagrees
   (document ID or content hash) drops the hit and is logged as
   `vector_metadata_mismatch`. Chroma stores no text, so a tampered store
   cannot inject text either.
5. **ACL re-check of the candidates** with `authorized_subset` in the same
   transaction; unauthorized candidates are dropped and logged
   (`retrieval_candidate_unauthorized`).
6. **Final revalidation immediately before generation.** The user is
   reloaded (disabled, deleted, password changed or tokens revoked: refused;
   `documents:query` removed: refused), every chunk is re-resolved (still
   present, unchanged hash, document still ready and on the current model)
   and access is checked again. Revocations, role removals, ownership
   transfers and deletions that happen between retrieval and generation are
   honoured.
7. **Typed handover.** `build_prompt` accepts only an `AuthorizedContext`,
   which only `RetrievalService.revalidate` creates (the constructor needs a
   module-private seal; this stops accidental bypasses, not code that
   imports the seal on purpose).
8. **Citations server-side.** Citation details come from the prompt's label
   map. Labels the model invents are removed.

Remaining window: a revocation committed after step 6 but while the model is
generating (seconds) does not stop that generation. The answer can only
contain what was readable at step 6.

## Tests of the invariant

`tests/security/test_rag_security.py` gives every document a unique marker,
records every prompt sent to a fake model and checks the prompts for
markers of unreadable documents. Scenarios:

* every access relationship (owner, user grant, role grant, no access,
  administrator with `manage_any`, auditor with `read_any`);
* a vector store that returns every vector for every query;
* vector metadata relabelled to the attacker's own document, copied
  vectors, forged IDs;
* requesting foreign document IDs;
* revocation, role removal, ownership transfer, deletion, account disabling,
  loss of `documents:query` and changed chunks, each injected right before
  the final check, and revocation or disabling after retrieval;
* stale vectors of deleted documents;
* PostgreSQL failure during the final check and vector-store failure
  (both fail closed: no generation);
* hostile documents (see below) and citation fabrication.

`tests/integration/test_retrieval.py` covers the retrieval rules
individually; `tests/integration/test_live_rag.py` runs the pipeline against
real PostgreSQL, Chroma and Ollama, including a question aimed at another
user's document.

Mutation checks (temporarily breaking one guard and running the tests) were
run against 21 guards in retrieval, revalidation, answering, prompt
construction, answer validation, the vector store, the ACL service and
indexing. Every mutation was detected except one equivalent mutation: the
empty-filter guard in `ChromaVectorStore.query` is redundant because the
batch loop sends nothing for an empty filter.

## Prompt injection

Indirect prompt injection (instructions inside uploaded documents) **cannot
be prevented completely**. A language model has no hard separation between
instructions and data. The controls reduce the likelihood and, more
importantly, limit what a successful injection can achieve.

Layers:

| Layer | Control | Limit |
|---|---|---|
| Blast radius | The model only ever sees documents the user may read (invariant above). It has no tools, no network access and cannot act. | An injection can still mislead the user about the content of readable documents. |
| Screening | `app/security/prompt_injection.py`: NFKC-normalised, zero-width characters removed, regex signals (override instructions, role changes, chat-template tokens, prompt exfiltration, image/link exfiltration, action requests, answer overrides). Default policy: flagged chunks are excluded and logged (`prompt_injection_detected`, IDs and signal names only). | Heuristic: paraphrases, other languages, encodings and subtle manipulation pass. Legitimate documents about these topics can be excluded (false positives); `annotate` trades that for more exposure. |
| Isolation | Fixed system message without untrusted text; sources and question in blocks delimited by a random per-request boundary that untrusted text cannot contain; control characters and template tokens neutralised; titles escaped. | The model may still follow instructions in a block. |
| Output validation | Invented citations removed; images removed; links not present in a cited source removed (blocks markdown-image and link exfiltration); canary or boundary in the output refuses the answer; length limit. | Cannot detect a false but plausible statement. Text-only exfiltration to the same user is not a leak (the user can read the source anyway). |
| Reasoning | Qwen3's thinking is requested separately and discarded. | — |

Tests: `tests/unit/test_prompt_safety.py` (screening positives and false
positives, delimiting, neutralisation, validation) and the hostile-document
scenarios in `tests/security/test_rag_security.py` (including a model that
fully obeys the injected instructions).

Not evaluated: success rates of real injection attacks against `qwen3:4b`.
That needs a dedicated corpus and repeated runs; the controls above are
designed not to depend on the model resisting.

## Other controls

* **Resource limits:** question length (`AEGIS_QUESTION_MAX_CHARS`),
  `top_k` maximum, document filter at most 100 IDs, context and answer
  character budgets, output token limit, generation concurrency and queue
  timeout per process, per-user query rate limit
  (`AEGIS_QUERY_RATE_LIMIT_PER_MINUTE`, `429` with `Retry-After`).
* **Outbound requests:** only to the configured Ollama and Chroma URLs
  (validated: `http(s)`, host and port only); no redirects, environment
  proxies ignored; timeouts on every call. Errors never carry response bodies.
* **Logging:** never questions, chunk text, prompts or answers. Logged:
  counts, statuses, IDs, signal names, token counts and durations
  (`answer_generated`, `prompt_injection_detected`, `prompt_leak_detected`,
  `answer_sanitized`, `retrieval_candidate_unauthorized`,
  `vector_metadata_mismatch`, `generation_context_reduced`). Tested in
  `tests/integration/test_rag_api.py`.
* **Failure handling:** an unavailable embedding model, vector store or LLM
  gives `503` (`search_unavailable`, `generation_unavailable`,
  `generation_busy`, `rag_unavailable`); nothing falls back to unfiltered
  behaviour.
* **Model pinning:** `AEGIS_EMBEDDING_MODEL_DIGEST` refuses an embedding model
  whose digest differs (protects the index against a silently replaced
  model).

## Infrastructure assumptions

* **Chroma has no authentication** in the version used (1.5.9): anyone who
  can reach its port can read embeddings and metadata and can modify or
  delete vectors. Tampering cannot leak text across users (steps 4 to 6),
  but can degrade or deny search. Embeddings can partially reveal content
  (embedding inversion), so the store must be treated as confidential.
  Its port is bound to localhost in development and not published in
  production (`docker-compose.prod.yml`).
* **Ollama has no authentication** either: keep it on localhost or a
  private network. Prompts, which contain document text, are sent to it.
* Traffic to both is plain HTTP inside the host or container network.

## Known limitations and open work

* Prompt injection: heuristic screening, no evaluation of real attack
  success rates (see above).
* Rate limits and generation slots are per process, in memory.
* The revocation window during a running generation (seconds).
* Answers are not checked for factual faithfulness to the sources beyond
  the citation requirement.
* No persistent audit table yet: security events go to the structured log.
* Vector deletion after document deletion is best effort; orphans are
  harmless and removed by `check-index --repair`, which is not scheduled
  automatically.
