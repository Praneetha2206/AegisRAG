"""Processing lifecycle against PostgreSQL: claims, leases, races, constraints, logs.

These tests drive ``IngestionService`` directly (no HTTP) so that workers can
be interleaved deterministically.
"""

import io
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy import func, select, text, update
from sqlalchemy.exc import DBAPIError, IntegrityError

from app.core.config import Settings
from app.core.storage import LocalFileStorage
from app.db.models import DocumentChunk, DocumentSource, IngestionErrorCode, IngestionStatus
from app.db.session import Database
from app.security.principal import Principal
from app.services.exceptions import ConflictError
from app.services.ingestion import DuplicateDocumentError, IngestionService, UploadTimedOutError
from tests.document_factory import make_pdf
from tests.integration.conftest import Accounts

pytestmark = [pytest.mark.postgres, pytest.mark.anyio]

TEXT = "Lifecycle test sentence number one. " * 120


@pytest.fixture
def service(auth_settings: Settings, upload_dir: Path) -> IngestionService:
    return IngestionService(LocalFileStorage(upload_dir), auth_settings)


@pytest.fixture
def owner(accounts: Accounts) -> Principal:
    user_id, _ = accounts.create("owner")
    return accounts.principal(user_id)


def upload(service: IngestionService, database: Database, actor: Principal, data: bytes = TEXT.encode(), filename: str = "doc.txt") -> uuid.UUID:
    with database.session() as session:
        view = service.upload(session, actor, io.BytesIO(data), filename=filename, media_type="text/plain", title=None)
    return view.document.id


def source(database: Database, document_id: uuid.UUID) -> DocumentSource:
    with database.session() as session:
        record = session.get(DocumentSource, document_id)
        assert record is not None
        session.expunge(record)
        return record


def chunk_count(database: Database, document_id: uuid.UUID | None = None) -> int:
    with database.session() as session:
        query = select(func.count()).select_from(DocumentChunk)
        if document_id is not None:
            query = query.where(DocumentChunk.document_id == document_id)
        return session.scalar(query) or 0


def expire_claim(database: Database, document_id: uuid.UUID, seconds: int = 3600) -> None:
    with database.session() as session, session.begin():
        session.execute(
            update(DocumentSource)
            .where(DocumentSource.document_id == document_id)
            .values(processing_started_at=func.now() - text(f"interval '{seconds} seconds'"))
        )


def run_concurrently(count: int, target: Callable[[], Any]) -> list[Any]:
    barrier = threading.Barrier(count)
    results: list[Any] = [None] * count

    def worker(index: int) -> None:
        barrier.wait()
        try:
            results[index] = target()
        except Exception as error:  # collected for assertions
            results[index] = error

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    return results


# --- State transitions --------------------------------------------------------------------------


async def test_pending_to_ready(service: IngestionService, app_database: Database, owner: Principal) -> None:
    document_id = upload(service, app_database, owner)
    pending = source(app_database, document_id)
    assert (pending.status, pending.attempts, pending.processed_at) == (IngestionStatus.PENDING, 0, None)
    assert chunk_count(app_database) == 0

    outcome = service.process(app_database, document_id)

    assert outcome is not None and outcome.status is IngestionStatus.READY
    ready = source(app_database, document_id)
    assert ready.status is IngestionStatus.READY and ready.attempts == 1
    assert ready.processing_token is None and ready.processing_started_at is None
    assert ready.processed_at is not None and ready.error_code is None
    assert ready.chunk_count == chunk_count(app_database, document_id) > 1
    assert (ready.chunk_size_chars, ready.chunk_overlap_chars) == (1000, 150)


async def test_repeated_processing_is_a_no_op(service: IngestionService, app_database: Database, owner: Principal) -> None:
    document_id = upload(service, app_database, owner)
    service.process(app_database, document_id)
    with app_database.session() as session:
        before = list(session.scalars(select(DocumentChunk.id).order_by(DocumentChunk.chunk_index)))

    assert service.process(app_database, document_id) is None
    assert service.process(app_database, uuid.uuid4()) is None

    with app_database.session() as session:
        assert list(session.scalars(select(DocumentChunk.id).order_by(DocumentChunk.chunk_index))) == before
    assert source(app_database, document_id).attempts == 1


async def test_document_is_not_ready_while_processing(
    service: IngestionService, app_database: Database, owner: Principal, monkeypatch: pytest.MonkeyPatch
) -> None:
    document_id = upload(service, app_database, owner)
    observed: list[tuple[IngestionStatus, int]] = []
    real = service._prepare_chunks

    def observing(*args: Any) -> Any:
        state = source(app_database, document_id)
        observed.append((state.status, chunk_count(app_database, document_id)))
        return real(*args)

    monkeypatch.setattr(service, "_prepare_chunks", observing)

    service.process(app_database, document_id)

    assert observed == [(IngestionStatus.PROCESSING, 0)]
    # Reading chunks is refused while a document is processing.
    in_progress = upload(service, app_database, owner, b"another document")
    service._claim(app_database, in_progress, uuid.uuid4())
    with app_database.session() as session, pytest.raises(ConflictError) as not_ready:
        service.list_chunks(session, owner, in_progress, limit=10, offset=0)
    assert not_ready.value.code == "document_not_ready"


async def test_failure_records_the_code_and_no_chunks(
    service: IngestionService, app_database: Database, owner: Principal
) -> None:
    document_id = upload(service, app_database, owner, b"  . , ;  ")

    outcome = service.process(app_database, document_id)

    assert outcome is not None and outcome.error_code is IngestionErrorCode.NO_TEXT
    failed = source(app_database, document_id)
    assert failed.status is IngestionStatus.FAILED and failed.error_code is IngestionErrorCode.NO_TEXT
    assert failed.chunk_count is None and failed.processing_token is None
    assert chunk_count(app_database) == 0


async def test_missing_stored_file_fails_safely(service: IngestionService, app_database: Database, owner: Principal) -> None:
    document_id = upload(service, app_database, owner)
    service.storage.delete(source(app_database, document_id).storage_key)

    outcome = service.process(app_database, document_id)

    assert outcome is not None and outcome.error_code is IngestionErrorCode.CONTENT_MISSING


async def test_retry_rules(service: IngestionService, app_database: Database, owner: Principal, monkeypatch: pytest.MonkeyPatch) -> None:
    document_id = upload(service, app_database, owner)

    def request() -> None:
        with app_database.session() as session:
            service.request_processing(session, owner, document_id)

    with pytest.raises(ConflictError) as pending:
        request()
    assert pending.value.code == "processing_in_progress"

    monkeypatch.setattr(service, "_prepare_chunks", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    assert service.process(app_database, document_id).error_code is IngestionErrorCode.INTERNAL_ERROR  # type: ignore[union-attr]
    monkeypatch.undo()

    request()
    queued = source(app_database, document_id)
    assert (queued.status, queued.error_code) == (IngestionStatus.PENDING, None)
    with pytest.raises(ConflictError):
        request()  # already queued: not queued twice

    assert service.process(app_database, document_id).status is IngestionStatus.READY  # type: ignore[union-attr]
    assert source(app_database, document_id).attempts == 2
    with pytest.raises(ConflictError) as ready:
        request()
    assert ready.value.code == "already_processed"


# --- Concurrency -------------------------------------------------------------------------------------


async def test_concurrent_workers_claim_a_document_once(
    service: IngestionService, app_database: Database, owner: Principal
) -> None:
    document_id = upload(service, app_database, owner)

    results = run_concurrently(8, lambda: service.process(app_database, document_id))

    assert not [r for r in results if isinstance(r, Exception)]
    processed = [r for r in results if r is not None]
    assert len(processed) == 1 and processed[0].status is IngestionStatus.READY
    final = source(app_database, document_id)
    assert final.attempts == 1 and final.chunk_count == chunk_count(app_database, document_id)


async def test_concurrent_duplicate_uploads_store_one_document(
    service: IngestionService, app_database: Database, owner: Principal, upload_dir: Path
) -> None:
    results = run_concurrently(6, lambda: upload(service, app_database, owner, b"same bytes for everyone"))

    created = [r for r in results if isinstance(r, uuid.UUID)]
    duplicates = [r for r in results if isinstance(r, DuplicateDocumentError)]
    assert len(created) == 1 and len(duplicates) == 5
    stored = [p for p in upload_dir.rglob("*") if p.is_file()]
    assert len(stored) == 1  # the losers' files were removed


async def test_expired_claim_is_taken_over_and_the_old_worker_is_superseded(
    service: IngestionService, app_database: Database, owner: Principal
) -> None:
    document_id = upload(service, app_database, owner)
    stale_token = uuid.uuid4()
    assert service._claim(app_database, document_id, stale_token) is not None  # a worker that hangs

    assert service.process(app_database, document_id) is None  # lease still valid
    expire_claim(app_database, document_id)
    taken_over = service.process(app_database, document_id)

    assert taken_over is not None and taken_over.status is IngestionStatus.READY
    chunks_before = chunk_count(app_database, document_id)
    # The original worker wakes up and tries to record a failure.
    late = service._finish(app_database, document_id, stale_token, None, IngestionErrorCode.CORRUPTED, 0.0)

    assert late.status is None
    final = source(app_database, document_id)
    assert final.status is IngestionStatus.READY and final.attempts == 2
    assert chunk_count(app_database, document_id) == chunks_before


async def test_stale_worker_cannot_overwrite_a_newer_claim(
    service: IngestionService, app_database: Database, owner: Principal
) -> None:
    document_id = upload(service, app_database, owner)
    old_token, new_token = uuid.uuid4(), uuid.uuid4()
    service._claim(app_database, document_id, old_token)
    expire_claim(app_database, document_id)
    assert service._claim(app_database, document_id, new_token) is not None  # taken over

    late = service._finish(app_database, document_id, old_token, None, IngestionErrorCode.CORRUPTED, 0.0)

    assert late.status is None
    current = source(app_database, document_id)
    assert (current.status, current.processing_token, current.error_code) == (IngestionStatus.PROCESSING, new_token, None)
    prepared = service._prepare_chunks(document_id, current.storage_key, current.file_format)
    assert service._finish(app_database, document_id, new_token, prepared, None, 0.0).status is IngestionStatus.READY


async def test_leftover_chunks_are_replaced_not_duplicated(
    service: IngestionService, app_database: Database, owner: Principal
) -> None:
    document_id = upload(service, app_database, owner)
    service.process(app_database, document_id)
    expected = chunk_count(app_database, document_id)
    # A row marked failed by hand (or by an older version) while chunks remain.
    with app_database.session() as session, session.begin():
        session.execute(
            update(DocumentSource)
            .where(DocumentSource.document_id == document_id)
            .values(status=IngestionStatus.FAILED, error_code=IngestionErrorCode.INTERNAL_ERROR)
        )
    with app_database.session() as session:
        service.request_processing(session, owner, document_id)

    outcome = service.process(app_database, document_id)

    assert outcome is not None and outcome.status is IngestionStatus.READY
    assert chunk_count(app_database, document_id) == expected


async def test_stale_processing_can_be_requested_again(
    service: IngestionService, app_database: Database, owner: Principal
) -> None:
    document_id = upload(service, app_database, owner)
    service._claim(app_database, document_id, uuid.uuid4())
    with app_database.session() as session, pytest.raises(ConflictError):
        service.request_processing(session, owner, document_id)

    expire_claim(app_database, document_id)
    with app_database.session() as session:
        service.request_processing(session, owner, document_id)

    assert source(app_database, document_id).status is IngestionStatus.PENDING


async def test_deletion_during_processing_is_safe(
    service: IngestionService, app_database: Database, owner: Principal, upload_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    document_id = upload(service, app_database, owner)
    real = service._prepare_chunks

    def delete_meanwhile(*args: Any) -> Any:
        prepared = real(*args)
        with app_database.session() as session:
            service.delete_document(session, owner, document_id)
        return prepared

    monkeypatch.setattr(service, "_prepare_chunks", delete_meanwhile)

    outcome = service.process(app_database, document_id)

    assert outcome is not None and outcome.status is None  # superseded, nothing written
    assert chunk_count(app_database) == 0
    assert [p for p in upload_dir.rglob("*") if p.is_file()] == []


async def test_pending_queue_is_oldest_first_and_skips_others(
    service: IngestionService, app_database: Database, owner: Principal
) -> None:
    first = upload(service, app_database, owner, b"first document text")
    second = upload(service, app_database, owner, b"second document text")
    service.process(app_database, first)

    with app_database.session() as session:
        assert service.claimable_document_ids(session, limit=10) == [second]

    outcomes = service.process_pending(app_database, limit=10)
    assert [(o.document_id, o.status) for o in outcomes] == [(second, IngestionStatus.READY)]


# --- Database constraints (defence in depth) -------------------------------------------------------


@pytest.mark.parametrize(
    "values",
    [
        {"status": IngestionStatus.READY},  # ready without chunks or counts
        {"status": IngestionStatus.FAILED},  # failed without an error code
        {"status": IngestionStatus.PROCESSING},  # processing without a claim
        {"error_code": IngestionErrorCode.CORRUPTED},  # pending with an error code
        {"processing_token": uuid.uuid4()},  # claim without processing
        {"processing_started_at": func.now()},  # claim time without a claim
        {"storage_key": "../../etc/passwd"},
        {"storage_key": "A" * 32},
        {"size_bytes": 0},
        {"attempts": -1},
    ],
)
async def test_constraints_refuse_inconsistent_rows(
    service: IngestionService, app_database: Database, owner: Principal, values: dict[str, Any]
) -> None:
    document_id = upload(service, app_database, owner)

    with app_database.session() as session, pytest.raises(IntegrityError):
        with session.begin():
            session.execute(update(DocumentSource).where(DocumentSource.document_id == document_id).values(**values))


@pytest.mark.parametrize(
    "values",
    [
        {"text": ""},
        {"char_start": 10, "char_end": 5},
        {"page_start": 3, "page_end": 1},
        {"chunk_index": -1},
        {"content_sha256": "not-a-hash"},
    ],
)
async def test_chunk_constraints(service: IngestionService, app_database: Database, owner: Principal, values: dict[str, Any]) -> None:
    document_id = upload(service, app_database, owner)
    service.process(app_database, document_id)

    with app_database.session() as session, pytest.raises(IntegrityError):
        with session.begin():
            session.execute(
                update(DocumentChunk).where(DocumentChunk.document_id == document_id, DocumentChunk.chunk_index == 0).values(**values)
            )


async def test_chunks_of_different_documents_never_mix(
    service: IngestionService, app_database: Database, owner: Principal
) -> None:
    first = upload(service, app_database, owner, ("Alpha content. " * 200).encode())
    second = upload(service, app_database, owner, ("Bravo content. " * 200).encode())
    service.process_pending(app_database, limit=10)

    with app_database.session() as session:
        rows = session.execute(select(DocumentChunk.document_id, DocumentChunk.text)).all()

    assert {d for d, _ in rows} == {first, second}
    assert all(("Alpha" in t) != ("Bravo" in t) for _, t in rows)
    assert all(("Alpha" in t) == (d == first) for d, t in rows)


# --- Logging -----------------------------------------------------------------------------------------------


async def test_logs_contain_no_content_filenames_or_paths(
    service: IngestionService, app_database: Database, owner: Principal, upload_dir: Path,
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch,
) -> None:
    marker, name_marker = "ZEBRA-CONFIDENTIAL-7731", "secret-merger-plan"
    caplog.set_level(logging.DEBUG)

    ok = upload(service, app_database, owner, f"{marker} body text.".encode(), f"{name_marker}.txt")
    service.process(app_database, ok)
    bad = upload(service, app_database, owner, f"{marker} again".encode(), f"{name_marker}-2.txt")
    monkeypatch.setattr(service, "_prepare_chunks", lambda *a: (_ for _ in ()).throw(ValueError(f"parser saw {marker}")))
    service.process(app_database, bad)
    monkeypatch.undo()
    with app_database.session() as session:
        service.open_content(session, owner, ok).stream.close()
    with app_database.session() as session:
        service.list_chunks(session, owner, ok, limit=10, offset=0)
    with app_database.session() as session, pytest.raises(DuplicateDocumentError):
        service.upload(session, owner, io.BytesIO(f"{marker} body text.".encode()), filename="x.txt", media_type="text/plain", title=None)
    with app_database.session() as session:
        service.delete_document(session, owner, ok)

    events = {record.getMessage() for record in caplog.records}
    assert {"document_uploaded", "document_processing_succeeded", "document_processing_error",
            "document_processing_failed", "document_content_read", "document_upload_rejected",
            "document_deleted"} <= events
    forbidden = (marker, name_marker, str(upload_dir), source(app_database, bad).storage_key)
    for record in caplog.records:
        dumped = repr(record.__dict__)
        for value in forbidden:
            assert value not in dumped, (record.getMessage(), value)


# --- Maintenance script --------------------------------------------------------------------------


async def test_maintenance_script(
    service: IngestionService, app_database: Database, owner: Principal, auth_settings: Settings, upload_dir: Path
) -> None:
    import os
    import time

    from scripts import ingestion as script

    document_id = upload(service, app_database, owner)
    orphan = service.storage.save(io.BytesIO(b"orphan"), max_bytes=100)
    old = time.time() - 2 * 86400
    path = upload_dir / orphan.key[:2] / orphan.key
    os.utime(path, (old, old))
    out = io.StringIO()

    assert script.run(["process"], settings=auth_settings, out=out) == script.EXIT_OK
    assert script.run(["clean-storage"], settings=auth_settings, out=out) == script.EXIT_OK

    assert out.getvalue().splitlines() == ["Processed 1 document(s). ready: 1", "Removed 1 orphaned file(s)."]
    assert source(app_database, document_id).status is IngestionStatus.READY
    assert not path.exists() and len([p for p in upload_dir.rglob("*") if p.is_file()]) == 1
    with pytest.raises(SystemExit):
        script.run(["clean-storage", "--older-than-hours", "0"], settings=auth_settings, out=out)


# --- Clean-up versus uploads in progress ------------------------------------------------------


class PausedSave:
    """Wraps storage.save: stores the file, then waits inside the upload
    transaction until released, as a slow or stalled upload would."""

    def __init__(self, service: IngestionService) -> None:
        self.real = service.storage.save
        self.stored = threading.Event()
        self.release = threading.Event()
        self.key: str | None = None

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        stored = self.real(*args, **kwargs)
        self.key = stored.key
        self.stored.set()
        assert self.release.wait(timeout=30)
        return stored


def stored_paths(upload_dir: Path) -> list[Path]:
    return [p for p in upload_dir.rglob("*") if p.is_file() and ".tmp" not in p.parts]


def age(paths: list[Path], hours: float) -> None:
    past = time.time() - hours * 3600
    for path in paths:
        os.utime(path, (past, past))


async def test_clean_up_never_deletes_the_file_of_an_upload_in_progress(
    service: IngestionService, app_database: Database, owner: Principal, upload_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paused = PausedSave(service)
    monkeypatch.setattr(service.storage, "save", paused)
    result: list[Any] = []
    uploader = threading.Thread(target=lambda: result.append(upload(service, app_database, owner)))
    uploader.start()
    assert paused.stored.wait(timeout=30)

    # The file exists, its row is not committed yet: the clean-up runs now.
    assert len(stored_paths(upload_dir)) == 1
    removed = service.remove_orphaned_files(app_database, older_than_seconds=service.min_orphan_age_seconds)
    paused.release.set()
    uploader.join(timeout=30)

    assert removed == 0
    assert isinstance(result[0], uuid.UUID)
    record = source(app_database, result[0])
    assert service.storage.exists(record.storage_key)
    assert service.process(app_database, result[0]).status is IngestionStatus.READY  # type: ignore[union-attr]


async def test_an_upload_transaction_cannot_outlive_its_timeout(
    service: IngestionService, app_database: Database, owner: Principal, upload_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The guarantee behind the clean-up's age rule: once a stored file is
    older than the timeout, its upload can no longer commit, so deleting it
    can never leave a row pointing at a missing file."""
    service.upload_transaction_timeout_ms = 1000
    paused = PausedSave(service)
    monkeypatch.setattr(service.storage, "save", paused)
    errors: list[BaseException] = []

    def run() -> None:
        try:
            upload(service, app_database, owner)
        except BaseException as error:  # collected for assertions
            errors.append(error)

    uploader = threading.Thread(target=run)
    uploader.start()
    assert paused.stored.wait(timeout=30)
    time.sleep(2.0)  # the transaction outlives its 1-second limit
    # Worst case for the clean-up: the file looks old and has no row.
    age(stored_paths(upload_dir), hours=2)
    removed = service.remove_orphaned_files(app_database, older_than_seconds=3600)
    paused.release.set()
    uploader.join(timeout=30)

    assert removed == 1
    # PostgreSQL ended the transaction (SQLSTATE 25P04); reported as 503.
    assert len(errors) == 1 and isinstance(errors[0], UploadTimedOutError)
    assert isinstance(errors[0].__context__, DBAPIError)
    assert getattr(errors[0].__context__.orig, "sqlstate", None) == "25P04"
    with app_database.session() as session:
        assert session.scalar(select(func.count()).select_from(DocumentSource)) == 0
    assert stored_paths(upload_dir) == []
    # The pool recovers: the next upload works normally.
    monkeypatch.undo()
    assert source(app_database, upload(service, app_database, owner, b"after the timeout")).status is IngestionStatus.PENDING


async def test_upload_transaction_timeout_stays_local_to_the_upload(
    service: IngestionService, app_database: Database, owner: Principal, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []
    real_save = service.storage.save

    def save_and_look(*args: Any, **kwargs: Any) -> Any:
        # Runs inside the upload transaction, on its connection.
        with app_database.session() as other:
            seen.append(other.scalar(text("SHOW transaction_timeout")) or "")
        return real_save(*args, **kwargs)

    monkeypatch.setattr(service.storage, "save", save_and_look)
    upload(service, app_database, owner)

    # Hold more sessions than the pool keeps idle, so one of them is the
    # upload's own connection, and look at every one.
    with ExitStack() as stack:
        sessions = [stack.enter_context(app_database.session()) for _ in range(8)]
        after = [session.scalar(text("SHOW transaction_timeout")) for session in sessions]
    assert seen == ["0"]  # other sessions keep the server default
    assert set(after) == {"0"}  # transaction-local: nothing left on pooled connections
    assert service.upload_transaction_timeout_ms == 300_000


# --- Recovery of interrupted processing ---------------------------------------------------------


class SimulatedCrash(BaseException):
    """Escapes process() like a killed worker would (not an Exception)."""


async def test_crashed_worker_is_recovered_after_the_lease(
    service: IngestionService, app_database: Database, owner: Principal, monkeypatch: pytest.MonkeyPatch
) -> None:
    document_id = upload(service, app_database, owner)

    def crash(*args: Any) -> Any:
        raise SimulatedCrash

    monkeypatch.setattr(service, "_prepare_chunks", crash)
    with pytest.raises(SimulatedCrash):
        service.process(app_database, document_id)
    monkeypatch.undo()
    stuck = source(app_database, document_id)
    assert (stuck.status, stuck.attempts) == (IngestionStatus.PROCESSING, 1)
    assert chunk_count(app_database) == 0

    assert service.process_pending(app_database, limit=10) == []  # lease still valid
    expire_claim(app_database, document_id, seconds=service.lease.total_seconds() + 1)
    outcomes = service.process_pending(app_database, limit=10)

    assert [(o.document_id, o.status) for o in outcomes] == [(document_id, IngestionStatus.READY)]
    recovered = source(app_database, document_id)
    assert recovered.attempts == 2 and recovered.processing_token is None
    assert recovered.chunk_count == chunk_count(app_database, document_id)


async def test_lease_boundary(service: IngestionService, app_database: Database, owner: Principal) -> None:
    document_id = upload(service, app_database, owner)
    service._claim(app_database, document_id, uuid.uuid4())
    lease = int(service.lease.total_seconds())

    expire_claim(app_database, document_id, seconds=lease - 30)
    assert service.process(app_database, document_id) is None  # not yet expired
    expire_claim(app_database, document_id, seconds=lease + 30)
    assert service.process(app_database, document_id).status is IngestionStatus.READY  # type: ignore[union-attr]


async def test_extraction_time_limit_fails_the_document(
    service: IngestionService, app_database: Database, owner: Principal, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.rag import extraction

    ticks = iter(range(0, 10_000, 100))  # every clock reading: 100 "seconds" later
    monkeypatch.setattr(extraction, "_clock", lambda: float(next(ticks)))
    with app_database.session() as session:
        view = service.upload(
            session, owner, io.BytesIO(make_pdf([["page"]] * 5)), filename="slow.pdf", media_type="application/pdf", title=None
        )

    outcome = service.process(app_database, view.document.id)

    assert outcome is not None and outcome.error_code is IngestionErrorCode.RESOURCE_LIMIT
    assert service.limits.time_limit_seconds == 120
