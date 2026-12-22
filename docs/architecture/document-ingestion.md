# Document ingestion

Status: **implemented** (upload, storage, text extraction, preprocessing,
chunking, processing lifecycle). Embeddings, ChromaDB, retrieval and LLM
generation are **not implemented**; chunks are stored in PostgreSQL ready
for them.

Security controls and limitations: [docs/security/document-ingestion.md](../security/document-ingestion.md).

## Overview

```text
POST /documents/upload
        │  authenticate, documents:create, body size ≤ limit
        ▼
  validate (app/rag/formats.py)        filename, extension, media type,
        │                              signature, structure, size, SHA-256
        ▼
  one transaction ───────────────────  lock (owner, hash) → duplicate check
        │                              → store file → documents row
        │                              → document_sources row (pending)
        ▼                              (any failure: file removed again)
  202 Accepted ── background task ──►  process(document_id)
                                         1. claim   (atomic UPDATE, token)
                                         2. work    read → extract → prepare → chunk
                                         3. finish  (token must still match)
                                              ready  + document_chunks
                                              failed + error_code
```

## Components

| Module | Responsibility | Depends on |
|---|---|---|
| `app/core/storage.py` | `DocumentStorage` interface and `LocalFileStorage` | Filesystem only |
| `app/rag/formats.py` | Upload validation before anything is stored | Standard library |
| `app/rag/extraction.py` | Text from PDF (pypdf), DOCX (zipfile + ElementTree), TXT | `formats` |
| `app/rag/preprocessing.py` | Unicode and whitespace normalisation | Standard library |
| `app/rag/chunking.py` | Overlapping chunks with offsets, pages and IDs | `preprocessing` |
| `app/services/ingestion.py` | Upload transaction, lifecycle, retry, content, chunks, deletion, clean-up | All of the above, `document_access` |
| `app/api/v1/endpoints/documents.py` | Thin HTTP layer: form parsing, responses, background tasks | `IngestionService` |
| `scripts/ingestion.py` | `process` and `clean-storage` maintenance commands | `IngestionService` |

`app/rag/*` modules know nothing about HTTP, the database or users; each is
tested in isolation (`tests/unit/test_{upload_validation,extraction,preprocessing,chunking,storage}.py`).

## Data model

Two tables, added by migration `56ef351d0fbe`.

**`document_sources`**: one row per uploaded file, primary key and foreign
key `document_id` → `documents.id` (`ON DELETE CASCADE`). Documents created
with `POST /documents` (metadata only) have no row.

| Column | Purpose |
|---|---|
| `storage_key` | Random 128-bit hex key (unique). The only link to the stored file. Never returned by the API. |
| `original_filename` | Sanitised display name, used only for `Content-Disposition` |
| `file_format`, `size_bytes`, `content_sha256` | Validated properties of the file |
| `uploaded_by_id` | Uploader (`SET NULL` if the account is deleted) |
| `status` | `pending`, `processing`, `ready`, `failed` |
| `error_code` | Set only when `failed` (see below) |
| `attempts` | Number of claims (processing runs started) |
| `processing_token`, `processing_started_at` | The current claim; set only while `processing` |
| `processed_at` | When the last run finished |
| `page_count`, `character_count`, `chunk_count` | Results of a successful run |
| `chunk_size_chars`, `chunk_overlap_chars` | The chunking parameters that produced the chunks |

CHECK constraints make inconsistent states impossible even for code that
bypasses the service: `processing` if and only if a claim (token and start
time, both or neither) exists; `failed` if and only if an error code exists;
`ready` only with chunks, characters and `processed_at`; storage key and hash
formats; positive sizes.

**`document_chunks`**: `id` (deterministic UUIDv5), `document_id` →
`document_sources` (`CASCADE`), `chunk_index` (unique per document),
`text`, `char_start`, `char_end` (offsets into the normalised document
text), `page_start`, `page_end` (PDF only), `content_sha256`.

Chunk IDs are `uuid5(namespace, "<document_id>:<index>:<sha256>")`: the same
document and text always give the same IDs, and different documents never
share one. They are intended as the future ChromaDB IDs.

## Lifecycle

```text
           upload
             │
             ▼
         ┌────────┐  claim (atomic)   ┌────────────┐  finish (token matches)  ┌───────┐
         │pending │ ────────────────► │ processing │ ───────────────────────► │ ready │
         └────────┘                   └────────────┘                          └───────┘
             ▲                          │   ▲    │
             │ retry (write)            │   │    │ finish with an error
             │                          │   │    ▼
             │                  lease   │   │  ┌────────┐
             └──────────────────────────┼───┼──│ failed │
                                expired:│   │  └────────┘
                       claim again or retry ┘
```

* **Claim.** `UPDATE document_sources SET status='processing', token=<new>,
  attempts=attempts+1 … WHERE document_id=… AND (status='pending' OR
  (status='processing' AND processing_started_at < now() - lease))
  RETURNING …`. PostgreSQL row locking makes it atomic: of any number of
  concurrent workers exactly one gets a row back; the others stop.
* **Work** runs without database locks or open transactions.
* **Finish** locks the row (`SELECT … FOR UPDATE`) and proceeds only if the
  status is still `processing` with *its* token. Otherwise (the claim
  expired and another worker took over, or the document was deleted) it
  logs `document_processing_superseded` and writes nothing. In one
  transaction it deletes any existing chunks, inserts the new ones and sets
  `ready`, or sets `failed` with an error code and no chunks.
* **Lease** (`AEGIS_INGESTION_LEASE_SECONDS`, default 600): a claim older
  than this is considered abandoned (crashed process) and can be claimed
  again. The lease must be longer than the slowest expected run.
* **Retry** (`POST /documents/{id}/processing`, `write` level): `failed`
  or an expired `processing` → `pending`, then processed again. `ready` is
  refused (`409 already_processed`); `pending` or an active `processing` is
  refused (`409 processing_in_progress`), so repeated requests cannot start
  parallel runs.

A document is never `ready` without its complete set of chunks, because
both are written in the same transaction, and chunks are listed only for
`ready` documents.

### Error codes

`content_missing`, `corrupted`, `encrypted`, `no_text`, `too_many_pages`,
`text_too_long`, `resource_limit`, `invalid_encoding`, `internal_error`.
Only the code is stored; the API adds a fixed explanatory message. Parser
messages are never stored, returned or logged, because they can quote
document content.

## Upload validation

Performed in `validate_upload` on the spooled upload before storage:

1. Filename: last path component only, NFC, control and format characters
   (including bidirectional overrides) removed, at most 255 characters.
2. Extension `.pdf`, `.docx` or `.txt`; the declared media type must match.
3. Size (`AEGIS_MAX_UPLOAD_BYTES`), in three layers:
   * a declared `Content-Length` over the limit (file plus 64 KiB of
     multipart overhead) is refused before any of the body is read;
   * every received body byte is counted, with or without a declared length
     (chunked uploads are accepted), and receiving stops with `413` as soon
     as the limit is passed;
   * the file itself is measured exactly while it is validated.
4. Content: PDF header `%PDF-` in the first 1024 bytes; DOCX must be a ZIP
   with `[Content_Types].xml` and `word/document.xml`, at most 5000
   entries, total uncompressed size and compression ratio limited, not
   encrypted (OLE container) or legacy `.doc`; TXT must be valid UTF-8
   without NUL bytes.
5. SHA-256 of the content, for duplicate detection.

## Text extraction

| Format | Method | Structure kept |
|---|---|---|
| PDF | `pypdf.PdfReader(strict=False)`, page by page | One segment per page, with its page number |
| DOCX | `word/document.xml` streamed in 1 MiB blocks into Expat, with DTDs refused (see below), into an ElementTree tree | Paragraphs (body, tables, text boxes) in document order; tabs and line breaks; deleted tracked-change text skipped |
| TXT | UTF-8 (BOM removed) | Paragraphs as written |

Limits: `AEGIS_PDF_MAX_PAGES`, `AEGIS_EXTRACTED_TEXT_MAX_CHARS`,
`AEGIS_DOCX_MAX_UNCOMPRESSED_BYTES`, `AEGIS_EXTRACTION_TIMEOUT_SECONDS`;
pypdf itself caps each decompressed stream. Encrypted PDFs are refused,
even with an empty password.

### DOCX XML parsing

`parse_word_xml` (`app/rag/extraction.py`) drives the standard-library
Expat parser directly and builds the tree with ElementTree's public
`TreeBuilder`:

* Handlers for document type declarations, entity declarations, unparsed
  entities, notations and external entity references all refuse the
  document (`corrupted`); parameter-entity parsing is off. Expat decodes the
  input before calling them, so they see `<!DOCTYPE` in UTF-16 just as in
  UTF-8. A byte search, the previous approach, misses it in UTF-16.
* Without a DTD nothing can be declared, so no entity can expand and no
  external resource (local file, URL) is ever referenced; an undeclared
  entity reference is a parse error. Expat's own amplification limit
  (Expat 2.4 and later) is a further backstop.
* The XML declaration may name only UTF-8 or UTF-16 (ECMA-376 Part 2);
  anything else is refused.
* Element nesting is limited to 256 levels (`resource_limit`), well below
  Python's recursion limit for the text walk.
* Input arrives in 1 MiB blocks, so memory holds the tree rather than tree
  plus document, and the time limit is checked between blocks.

### Time limit

`AEGIS_EXTRACTION_TIMEOUT_SECONDS` (default 120, must be shorter than the
lease) is a cooperative deadline: it is checked before each PDF page,
between DOCX blocks, and every 1000 DOCX paragraphs. A document over the
limit fails with `resource_limit`. It cannot interrupt one parser call
(opening a PDF, extracting a single page), because a Python thread cannot be
stopped from outside and `signal.alarm` does not exist on Windows. See
[security limitations](../security/document-ingestion.md#known-limitations)
for the planned process-isolated design.

## Preprocessing

`normalize_text` applies NFC (not NFKC, so `x²` and `½` keep their meaning),
expands typographic ligatures (`ﬁ` → `fi`), removes zero-width spaces, soft
hyphens, BOMs and control characters (keeping zero-width joiners, which
matter in some scripts), unifies line breaks, collapses runs of spaces, and
reduces three or more line breaks to one blank line. Segments that become
empty are dropped; a document without any letter or digit fails with
`no_text`.

## Chunking

`chunk_text(prepared, size, overlap)` joins the segments with blank lines,
keeps a map from character offsets to pages, and cuts chunks of at most
`AEGIS_CHUNK_SIZE_CHARS` characters. Within the second half of each window
it prefers, in order: a paragraph break, a sentence end, a line break, a
space; a single word longer than the window is cut. The next chunk starts
about `AEGIS_CHUNK_OVERLAP_CHARS` before the previous end, moved forward to a
word start. Overlap is at most half the chunk size. Every chunk records its
offsets and page range; chunks never span documents.

Property tests check the invariants on random input: chunk text equals the
document slice at its offsets, chunks are ordered and non-empty, no
non-whitespace character is lost, and overlap stays within the limit.

## Storage

`DocumentStorage` is a small interface (`save`, `open`, `delete`,
`exists`, `list_keys`, `remove_stale_temporary_files`) so that an S3-style
object store can replace `LocalFileStorage` without touching the service.

`LocalFileStorage(AEGIS_UPLOAD_DIR)` stores each file at
`<root>/<key[:2]>/<key>`. A save streams into `<root>/.tmp/<random>.part`
(created exclusively), hashing and counting as it goes, then `fsync` and an
atomic rename. A save never replaces an existing key, and any failure
removes the temporary file. Every key is checked against `^[0-9a-f]{32}$`
before it is turned into a path, so no path can be built from user input.

### Consistency between PostgreSQL and storage

| Situation | Result |
|---|---|
| Validation fails | Nothing stored, nothing in the database |
| Storage fails | Transaction rolled back, `503 storage_unavailable` |
| Database fails after the file is stored | Transaction rolled back, stored file deleted |
| Upload transaction open longer than `AEGIS_UPLOAD_TRANSACTION_TIMEOUT_SECONDS` | PostgreSQL ends it (`transaction_timeout`); stored file deleted; `503 upload_timed_out` |
| Process crashes between storing and committing | Orphaned file, no row; removed by `clean-storage` |
| Document deleted | Rows deleted (cascade) and committed first, then the file |
| File deletion fails | Orphaned file (logged as `stored_file_delete_failed`); removed by `clean-storage` |
| File missing for an existing row | Processing fails with `content_missing`; download returns `404` |

The order is deliberate: a file without a row is harmless and can be
cleaned up, a row whose file is missing is not.

### Why the clean-up cannot delete a file of an upload in progress

1. The upload writes its file *inside* its transaction, after the
   transaction began.
2. The transaction sets `transaction_timeout` (PostgreSQL 17 or later) to
   `AEGIS_UPLOAD_TRANSACTION_TIMEOUT_SECONDS` (default 300). PostgreSQL ends
   any transaction that stays open longer, so it can no longer commit.
3. The clean-up only considers files older than that timeout plus one
   minute, and refuses a smaller age (`min_orphan_age_seconds`; the script
   default is 24 hours, minimum 1 hour).

So a file old enough to be considered belongs to a transaction that has
either committed (its row is visible to the clean-up's query) or can never
commit. Either way, deleting an unreferenced file cannot leave a row
pointing at a missing file. Stale temporary files (`.tmp/*.part`) follow the
same age rule; a save in progress keeps updating its temporary file. The
guarantee depends on the clock of the host holding the files only for
measuring age, not on agreement with the database server's clock.

## Background processing and maintenance

With `AEGIS_INGESTION_AUTO_PROCESS=true` (default) the API runs processing
as a FastAPI background task in the worker thread pool after sending the
`202` response. Nothing is queued outside PostgreSQL: the `pending` status
*is* the queue.

`python -m scripts.ingestion process` processes pending documents and
expired claims, oldest first; any number of copies can run safely. A worker
that dies mid-document (crash, kill, restart) leaves its claim in
`processing`; once the lease has expired the next `process` run, or a retry
request, claims it again, and the dead worker could no longer record a
result even if it resumed.
`python -m scripts.ingestion clean-storage` removes orphaned files older
than 24 hours (configurable) and stale temporary files. A separate worker
service would call the same `IngestionService.process` and set
`AEGIS_INGESTION_AUTO_PROCESS=false` on the API.

## Not implemented

Embeddings, ChromaDB, retrieval, the LLM, OCR for scanned PDFs, page
numbers for DOCX, other encodings than UTF-8 for TXT, other formats, object
storage, a separate worker service, and re-chunking of ready documents after
the chunk settings change.
