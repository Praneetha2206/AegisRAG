# Document ingestion: security

Status: **implemented**. Architecture and lifecycle:
[docs/architecture/document-ingestion.md](../architecture/document-ingestion.md).
Access control itself: [authentication-and-access-control.md](authentication-and-access-control.md).

## Principles

1. **PostgreSQL decides access.** Upload, download, chunks, retry and
   deletion go through `app.services.document_access` before any stored
   content is touched. Storage keys are never derived from, or exposed to,
   the client.
2. **The uploader owns the upload.** The owner comes from the access token;
   the endpoint accepts only the `file` and `title` form fields and refuses
   anything else (`422 unexpected_field`), so a client cannot submit an
   owner, permissions or a storage location.
3. **Validate before storing, parse defensively.** Content is checked
   against its claimed type before it is stored, and every parser runs with
   resource limits.
4. **No content in logs or errors.** Logs carry IDs, formats, sizes and
   counts. Never document text, filenames, storage keys, paths or parser
   messages.

## Threats and controls

| Threat | Control | Tests |
|---|---|---|
| Upload without authentication or permission | Bearer token and `documents:create` (checked in the endpoint and the service) | `test_upload_needs_authentication_and_permission` |
| Forged owner or permissions in the request | Owner from the token; unexpected form fields refused | `test_client_cannot_choose_owner_or_permissions` |
| IDOR: reading, retrying or deleting another user's document | `require_level` with `read` / `write` / `delete`; `404` without access, identical to a missing document | `test_strangers_cannot_reach_content`, `test_access_levels_for_content` |
| Access after a grant is revoked | Checked against PostgreSQL on every request | `test_revoked_access_applies_to_content_immediately` |
| Administrator reading content | `documents:read_any` is granted to no role | `test_administrators_cannot_read_uploaded_content` |
| Path traversal via the filename | Filenames are display names only; files are stored under random keys; keys are validated before use | `test_path_traversal_filenames_never_reach_the_filesystem`, `test_malformed_keys_are_refused_everywhere` |
| Filename tricks (bidirectional override, control characters, header injection) | Sanitised on upload; `Content-Disposition` with ASCII fallback and RFC 5987 encoding | `test_sanitize_filename`, `test_content_disposition_cannot_be_broken_by_filenames` |
| Disguised files (an executable named `.pdf`, HTML named `.docx`) | Extension, media type and file signature must agree | `test_content_must_match_the_claimed_type`, `test_media_type_must_match_the_extension` |
| Stored content executed in the browser (XSS) | Downloads are always `attachment`, with `nosniff`, `Content-Security-Policy: default-src 'none'; sandbox` and `Cache-Control: private, no-store` | `test_download_returns_the_exact_file_as_an_attachment` |
| Oversized uploads (disk and memory exhaustion) | A declared `Content-Length` over the limit is refused before any body is read; every received byte is counted (also for chunked bodies and understated lengths) and reading stops at the limit; the file is measured again during validation; at most one file and one field | `test_declared_oversized_body_is_refused_without_reading_it`, `test_chunked_upload_over_the_limit_stops_at_the_limit`, `test_body_is_counted_even_when_content_length_understates_it`, `test_size_limit_is_exact` |
| ZIP bombs in DOCX | Entry count, total uncompressed size and compression ratio checked from the ZIP directory before storage; reads are capped while extracting | `test_docx_decompression_bomb_is_refused_before_storage`, `test_highly_compressible_docx_is_refused` |
| XML entity expansion and external entities (XXE), including UTF-16 encodings that hide `<!DOCTYPE` from byte searches | Expat handlers refuse any DTD, entity, notation or external reference after decoding; parameter entities off; only UTF-8 and UTF-16 accepted; nesting limited | `test_dtd_payloads_are_refused_in_utf16`, `test_entities_never_reach_the_network`, `test_local_files_are_never_read`, `test_only_utf8_and_utf16_are_accepted`, `test_nesting_is_limited` |
| Slow documents (CPU exhaustion) | Cooperative deadline between PDF pages and DOCX blocks (`resource_limit`); shorter than the lease | `test_pdf_time_limit_is_checked_between_pages`, `test_docx_time_limit_is_checked_while_parsing`, `test_extraction_time_limit_fails_the_document` |
| PDF decompression bombs, huge documents | pypdf's per-stream limit; page and character limits | `test_pdf_page_limit`, `test_pdf_text_limit` |
| Encrypted documents | Refused (pypdf is installed without decryption support; encrypted DOCX is detected at upload) | `test_encrypted_pdf_is_refused_even_with_an_empty_user_password`, `test_encrypted_or_legacy_word_files` |
| Malformed files crashing the worker | Every parser error becomes a fixed error code; one document never stops processing | `test_corrupted_pdfs`, `test_damaged_and_oversized_docx`, `test_unprocessable_documents_fail_safely` |
| Duplicate-upload side channel | Duplicates are detected per owner only; uploading another user's file reveals nothing | `test_duplicate_uploads_per_owner` |
| Races: duplicate uploads, parallel processing, stale workers | Advisory lock per (owner, hash); atomic claim; token check on finish | `test_concurrent_duplicate_uploads_store_one_document`, `test_concurrent_workers_claim_a_document_once`, `test_stale_worker_cannot_overwrite_a_newer_claim` |
| Inconsistent state after failures | One transaction per step; file removed when the transaction fails; CHECK constraints | `test_database_failure_after_storing_removes_the_file`, `test_storage_failure_leaves_no_document`, `test_constraints_refuse_inconsistent_rows` |
| Leftover temporary files | Starlette closes and deletes spooled uploads, also when the size limit stops a body; storage removes its own temporary file on any failure; `clean-storage` removes stale ones | `test_temporary_files_are_cleaned_up`, `test_chunked_upload_over_the_limit_stops_at_the_limit`, `test_interrupted_save_removes_its_temporary_file` |
| Clean-up deleting the file of an upload in progress | Upload transactions are ended by PostgreSQL after `AEGIS_UPLOAD_TRANSACTION_TIMEOUT_SECONDS`; the clean-up refuses ages below that timeout plus a minute | `test_clean_up_never_deletes_the_file_of_an_upload_in_progress`, `test_an_upload_transaction_cannot_outlive_its_timeout`, `test_orphan_clean_up_refuses_ages_below_the_upload_transaction_timeout` |
| Crashed or hung workers | Lease on each claim; recovery by `process` or retry; the old worker's result is discarded | `test_crashed_worker_is_recovered_after_the_lease`, `test_lease_boundary`, `test_stale_worker_cannot_overwrite_a_newer_claim` |
| Content leaking into logs | Only IDs and counts logged; error types without messages | `test_logs_contain_no_content_filenames_or_paths` |

Mutation checks were run on 38 of these guards (each removed or weakened in
turn), including the DTD handlers, the encoding allow-list, the depth and
time limits, both body-size layers, the upload transaction timeout (and
that it stays transaction-local) and the clean-up's minimum age; every one
made at least one test fail.

## Design notes and trade-offs

### Upload size without Content-Length

Chunked uploads (no `Content-Length`) used to be refused with `411`. They
are now accepted, because every received byte is counted: the endpoint
reads its form from `Request(scope, receive_with_limit)`, a public
Starlette constructor, so no private attribute is touched. Compared with
the header check:

* **Declared length:** refused with no body read at all. Unchanged, and
  still the first check.
* **No or understated length:** at most the limit (file limit + 64 KiB) is
  read before `413`. Disk and memory use stay bounded by the same limit;
  Starlette deletes the temporary files of a form it could not finish.
  The rest of the body is never read by the application.
* FastAPI's own per-route `max_body_size` (FastAPI 0.168) was not used: it is
  fixed when the route is declared, while the limit here is a setting read
  at start-up. Other endpoints have no body limit of their own yet; their
  bodies are small JSON documents.

### Extraction time limit

A reliable hard limit needs the extraction to run where it can be stopped
from outside. Threads cannot be killed in Python, and `signal.alarm` is
POSIX-only and main-thread-only, so the current in-process design uses a
cooperative deadline. It bounds documents whose work is spread over many
pages or blocks, but not one long parser call.

Recommended next step (not implemented): run `extract_text` in a child
process per document (`multiprocessing` with the `spawn` start method, so
it behaves the same on Windows and Linux), pass the stored file's bytes or
path and receive the segments through a pipe, `join(timeout)` and
`terminate()` it on expiry, and on Linux apply `resource.setrlimit` for
memory and CPU in the child, or cgroup limits in the container. The same
boundary later becomes a separate worker service. The cooperative deadline
should stay as the inner limit.

## Security events

Added to the `aegisrag.security` logger (see the full table in
[authentication-and-access-control.md](authentication-and-access-control.md#security-events)):

| Event | Level | Fields |
|---|---|---|
| `document_uploaded` | INFO | `actor_id`, `document_id`, `file_format`, `size_bytes` |
| `document_upload_rejected` | WARNING | `actor_id`, `code` (for example `signature_mismatch`, `file_too_large`, `duplicate_document`) |
| `document_content_read` | INFO | `actor_id`, `document_id` |
| `document_processing_requested` | INFO | `actor_id`, `document_id` |
| `document_deleted` | WARNING | `actor_id`, `document_id` (existing event; now also removes the stored file) |

Operational events on the `aegisrag.ingestion` logger:
`document_processing_started` (`attempt`), `document_processing_succeeded`
(counts, `duration_ms`), `document_processing_failed` (`error_code`),
`document_processing_error` (`error_type` only), `document_processing_superseded`,
`stored_file_missing`, `stored_file_delete_failed`, `storage_write_failed`,
`storage_cleanup_completed`, `upload_transaction_timed_out` (`actor_id`). The `aegisrag.storage` logger reports
`temporary_file_not_removed`. pypdf's own loggers are silenced, because its
warnings can quote document content.

## Known limitations

1. **The extraction time limit is cooperative.** It is checked between
   PDF pages and DOCX blocks, so one slow parser call (a pathological
   single page, or opening a malformed PDF) can still overrun it and keeps
   one thread-pool worker busy. The lease bounds how long the document stays
   claimed. A killable child process is the planned remedy (see
   [Extraction time limit](#extraction-time-limit)).
2. **Processing runs inside the API process.** Background tasks share the
   API's thread pool and stop with it; documents left `pending` are picked
   up by `python -m scripts.ingestion process` (or a restart plus retry),
   not automatically.
3. **No malware scanning.** Files are validated structurally, not scanned.
   Users with access download exactly what was uploaded.
4. **Prompt-injection screening is not implemented.** Extracted text is
   stored as is; screening belongs to the retrieval and generation stage.
5. **Encrypted PDFs are always refused**, and PDFs with only images
   (scans) fail with `no_text`: there is no OCR.
6. **DOCX has no page numbers** (Word computes pages when rendering), and
   headers, footers, footnotes and comments are not extracted.
7. **TXT must be UTF-8.** Other encodings are refused rather than guessed.
8. **Duplicate detection is per owner** and by exact content; the same
   file shared by two owners is stored twice.
9. **Orphaned files are possible** after a crash or a failed deletion. They
   are unreachable through the API and removed by `clean-storage`, which
   must be scheduled. Its safety relies on PostgreSQL's
   `transaction_timeout`, so **PostgreSQL 17 or later is required**; on an
   older server every upload fails with a database error rather than
   silently losing the guarantee.
10. **Local storage only.** Files are not encrypted at rest by the
    application; use disk encryption. Back up `AEGIS_UPLOAD_DIR` together
    with the database.
11. **Line-end hyphenation is not repaired** (`infor-\nmation` stays as
    written), to avoid changing words that are hyphenated.
12. **Other XML parts of a DOCX are not parsed.** Only `word/document.xml`
    is read. Anything added later (headers, footnotes) must use
    `parse_word_xml`, never `ElementTree.fromstring`.
13. **Only the upload endpoint has a body limit.** Other endpoints take
    small JSON bodies; an application-wide limit (FastAPI's `max_body_size`)
    would be a useful addition.
