"""Indexing within the processing lifecycle, against PostgreSQL.

The embedder and vector store are the in-memory fakes from tests.rag_fakes
(the real clients are tested against real services elsewhere), so failures
and races can be injected deterministically.
"""

import logging
import uuid
from pathlib import Path

import pytest
from sqlalchemy import func, select, text, update

from app.core.config import Settings
from app.core.storage import LocalFileStorage
from app.db.models import DocumentChunk, DocumentSource, IngestionErrorCode, IngestionStatus
from app.db.session import Database
from app.rag.embeddings import EmbeddingResponseError
from app.rag.indexing import Indexer
from app.security.principal import Principal
from app.services.index_maintenance import check_index
from app.services.ingestion import IngestionService
from tests.integration.conftest import Accounts
from tests.integration.test_ingestion_lifecycle import TEXT, chunk_count, expire_claim, source, upload
from tests.rag_fakes import HashEmbedder, MemoryVectorStore, unavailable_embedder, unavailable_store

pytestmark = [pytest.mark.postgres, pytest.mark.anyio]


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder()


@pytest.fixture
def store(embedder: HashEmbedder) -> MemoryVectorStore:
    return MemoryVectorStore(model_id=embedder.model_id)


@pytest.fixture
def service(auth_settings: Settings, upload_dir: Path, embedder: HashEmbedder, store: MemoryVectorStore) -> IngestionService:
    return IngestionService(LocalFileStorage(upload_dir), auth_settings, Indexer(embedder, store))


@pytest.fixture
def owner(accounts: Accounts) -> Principal:
    user_id, _ = accounts.create("owner")
    return accounts.principal(user_id)


def chunk_ids(database: Database, document_id: uuid.UUID) -> set[str]:
    with database.session() as session:
        return {str(i) for i in session.scalars(select(DocumentChunk.id).where(DocumentChunk.document_id == document_id))}


def age_failure(database: Database, document_id: uuid.UUID, seconds: int = 3600) -> None:
    with database.session() as session, session.begin():
        session.execute(
            update(DocumentSource)
            .where(DocumentSource.document_id == document_id)
            .values(processed_at=func.now() - text(f"interval '{seconds} seconds'"))
        )


# --- Ready only after indexing --------------------------------------------------------------------


async def test_ready_only_with_every_chunk_indexed(
    service: IngestionService, app_database: Database, owner: Principal, store: MemoryVectorStore, embedder: HashEmbedder
) -> None:
    document_id = upload(service, app_database, owner)
    outcome = service.process(app_database, document_id)

    record = source(app_database, document_id)
    assert outcome is not None and outcome.status is IngestionStatus.READY
    assert record.embedding_model == embedder.model_id and record.indexed_at is not None
    assert store.vector_ids_of(document_id) == chunk_ids(app_database, document_id)
    vector, metadata = next(iter(store.vectors.values()))
    assert metadata["document_id"] == str(document_id) and len(vector) == embedder.dimensions
    assert all("text" not in m for _, m in store.vectors.values())


async def test_text_only_mode_never_records_a_model(auth_settings: Settings, upload_dir: Path, app_database: Database, owner: Principal) -> None:
    plain = IngestionService(LocalFileStorage(upload_dir), auth_settings)
    document_id = upload(plain, app_database, owner)
    plain.process(app_database, document_id)
    record = source(app_database, document_id)
    assert record.status is IngestionStatus.READY and record.embedding_model is None and record.indexed_at is None


@pytest.mark.parametrize(
    ("failing", "code"),
    [
        ("embedder", IngestionErrorCode.EMBEDDING_UNAVAILABLE),
        ("upsert", IngestionErrorCode.INDEX_UNAVAILABLE),
        ("delete_document", IngestionErrorCode.INDEX_UNAVAILABLE),
        ("vector_ids_of", IngestionErrorCode.INDEX_UNAVAILABLE),
    ],
)
async def test_unavailable_services_fail_the_document_without_chunks(
    service: IngestionService, app_database: Database, owner: Principal,
    embedder: HashEmbedder, store: MemoryVectorStore, failing: str, code: IngestionErrorCode,
) -> None:
    if failing == "embedder":
        embedder.fail = unavailable_embedder()
    else:
        store.failures[failing] = unavailable_store()
    document_id = upload(service, app_database, owner)

    outcome = service.process(app_database, document_id)

    record = source(app_database, document_id)
    assert outcome is not None and outcome.error_code is code
    assert record.status is IngestionStatus.FAILED and record.embedding_model is None
    assert chunk_count(app_database, document_id) == 0


async def test_lost_writes_are_caught_by_verification(
    service: IngestionService, app_database: Database, owner: Principal, store: MemoryVectorStore
) -> None:
    store.drop_writes = True
    document_id = upload(service, app_database, owner)
    outcome = service.process(app_database, document_id)
    assert outcome is not None and outcome.error_code is IngestionErrorCode.INDEX_UNAVAILABLE


async def test_unembeddable_text_is_a_permanent_failure(
    service: IngestionService, app_database: Database, owner: Principal, embedder: HashEmbedder
) -> None:
    embedder.fail = EmbeddingResponseError("input_too_long")
    document_id = upload(service, app_database, owner)
    service.process(app_database, document_id)
    age_failure(app_database, document_id)

    embedder.fail = None
    assert service.process_pending(app_database, limit=10) == []  # not retried automatically
    assert source(app_database, document_id).error_code is IngestionErrorCode.EMBEDDING_FAILED


# --- Retries ---------------------------------------------------------------------------------------


async def test_temporary_failures_are_retried_after_the_delay(
    service: IngestionService, app_database: Database, owner: Principal, embedder: HashEmbedder, store: MemoryVectorStore
) -> None:
    embedder.fail = unavailable_embedder()
    document_id = upload(service, app_database, owner)
    service.process(app_database, document_id)
    embedder.fail = None

    assert service.process_pending(app_database, limit=10) == []  # retry delay not over
    age_failure(app_database, document_id)
    [outcome] = service.process_pending(app_database, limit=10)

    assert outcome.status is IngestionStatus.READY
    record = source(app_database, document_id)
    assert record.attempts == 2 and record.error_code is None
    assert store.vector_ids_of(document_id) == chunk_ids(app_database, document_id)


async def test_retries_stop_after_the_maximum(
    service: IngestionService, app_database: Database, owner: Principal, store: MemoryVectorStore
) -> None:
    store.failures["upsert"] = unavailable_store()
    document_id = upload(service, app_database, owner)
    service.process(app_database, document_id)
    for _ in range(service.max_attempts + 2):
        age_failure(app_database, document_id)
        service.process_pending(app_database, limit=10)

    record = source(app_database, document_id)
    assert record.attempts == service.max_attempts
    assert record.status is IngestionStatus.FAILED


async def test_failed_documents_can_still_be_retried_by_request(
    service: IngestionService, app_database: Database, owner: Principal, store: MemoryVectorStore
) -> None:
    store.failures["upsert"] = unavailable_store()
    document_id = upload(service, app_database, owner)
    service.process(app_database, document_id)
    del store.failures["upsert"]

    with app_database.session() as session:
        service.request_processing(session, owner, document_id)
    assert service.process(app_database, document_id).status is IngestionStatus.READY  # type: ignore[union-attr]


async def test_reprocessing_replaces_all_vectors_of_the_document(
    service: IngestionService, app_database: Database, owner: Principal, store: MemoryVectorStore
) -> None:
    document_id = upload(service, app_database, owner)
    stale = str(uuid.uuid4())
    store.vectors[stale] = ([1.0] + [0.0] * 63, {"document_id": str(document_id), "chunk_index": 99})

    service.process(app_database, document_id)

    assert stale not in store.vectors
    assert store.vector_ids_of(document_id) == chunk_ids(app_database, document_id)


# --- Deletion ----------------------------------------------------------------------------------------


async def test_deleting_a_document_deletes_its_vectors(
    service: IngestionService, app_database: Database, owner: Principal, store: MemoryVectorStore
) -> None:
    keep = upload(service, app_database, owner, b"Kept document text about gardens. " * 50, "keep.txt")
    gone = upload(service, app_database, owner)
    service.process_pending(app_database, limit=10)

    with app_database.session() as session:
        service.delete_document(session, owner, gone)

    assert store.vector_ids_of(gone) == set()
    assert store.vector_ids_of(keep) == chunk_ids(app_database, keep)


async def test_failed_vector_deletion_still_deletes_the_document(
    service: IngestionService, app_database: Database, owner: Principal, store: MemoryVectorStore,
    caplog: pytest.LogCaptureFixture,
) -> None:
    document_id = upload(service, app_database, owner)
    service.process(app_database, document_id)
    store.failures["delete_document"] = unavailable_store()

    with caplog.at_level(logging.ERROR, logger="aegisrag.ingestion"), app_database.session() as session:
        service.delete_document(session, owner, document_id)

    assert "vector_delete_failed" in caplog.messages
    with app_database.session() as session:
        assert session.get(DocumentSource, document_id) is None
    assert store.vector_ids_of(document_id)  # left behind, as orphans
    del store.failures["delete_document"]
    report = check_index(app_database, service, repair=True)
    assert report.orphaned_vectors > 0 and store.vector_ids_of(document_id) == set()


async def test_vectors_of_a_document_deleted_during_processing_are_removed(
    service: IngestionService, app_database: Database, owner: Principal, store: MemoryVectorStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = upload(service, app_database, owner)
    real_index = service._index

    def index_then_delete(doc_id: uuid.UUID, prepared: object) -> None:
        real_index(doc_id, prepared)  # type: ignore[arg-type]
        assert store.vector_ids_of(doc_id)
        with app_database.session() as session:
            service.delete_document(session, owner, doc_id)  # meanwhile, in the API

    # Simulate the deletion's own vector removal failing, so only the
    # worker's clean-up can remove them.
    monkeypatch.setattr(service, "_index", index_then_delete)
    original_remove = service._remove_vectors
    calls: list[uuid.UUID] = []

    def remove(doc_id: uuid.UUID) -> bool:
        calls.append(doc_id)
        if len(calls) == 1:
            return False  # the API's attempt "fails"
        return original_remove(doc_id)

    monkeypatch.setattr(service, "_remove_vectors", remove)
    assert service.process(app_database, document_id).status is None  # type: ignore[union-attr]

    assert calls == [document_id, document_id]
    assert store.vector_ids_of(document_id) == set()


async def test_a_superseded_worker_keeps_the_new_workers_vectors(
    service: IngestionService, app_database: Database, owner: Principal, store: MemoryVectorStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    document_id = upload(service, app_database, owner)
    real_index = service._index

    def slow_worker(doc_id: uuid.UUID, prepared: object) -> None:
        real_index(doc_id, prepared)  # type: ignore[arg-type]
        # While this worker is "stalled", its lease expires and another
        # worker processes the document completely.
        expire_claim(app_database, doc_id)
        monkeypatch.setattr(service, "_index", real_index)
        assert service.process(app_database, doc_id).status is IngestionStatus.READY  # type: ignore[union-attr]

    monkeypatch.setattr(service, "_index", slow_worker)
    assert service.process(app_database, document_id).status is None  # type: ignore[union-attr]

    assert source(app_database, document_id).status is IngestionStatus.READY
    assert store.vector_ids_of(document_id) == chunk_ids(app_database, document_id)


# --- Model changes and consistency ------------------------------------------------------------------


async def test_model_change_requeues_and_reindexes_into_a_new_space(
    auth_settings: Settings, upload_dir: Path, service: IngestionService, app_database: Database, owner: Principal
) -> None:
    document_id = upload(service, app_database, owner)
    service.process(app_database, document_id)

    new_embedder = HashEmbedder(dimensions=32, name="hash-v2")
    new_store = MemoryVectorStore(model_id=new_embedder.model_id)
    upgraded = IngestionService(LocalFileStorage(upload_dir), auth_settings, Indexer(new_embedder, new_store))

    assert upgraded.requeue_outdated(app_database) == 1
    record = source(app_database, document_id)
    assert record.status is IngestionStatus.PENDING and record.embedding_model is None
    assert chunk_count(app_database, document_id) == 0
    assert upgraded.requeue_outdated(app_database) == 0  # nothing ready is outdated now

    upgraded.process_pending(app_database, limit=10)
    assert source(app_database, document_id).embedding_model == new_embedder.model_id
    assert new_store.vector_ids_of(document_id) == chunk_ids(app_database, document_id)


async def test_indexer_refuses_a_store_of_another_model(embedder: HashEmbedder) -> None:
    with pytest.raises(ValueError):
        Indexer(embedder, MemoryVectorStore(model_id="fake/other/64"))


async def test_consistency_check_finds_and_repairs_everything(
    service: IngestionService, app_database: Database, owner: Principal, store: MemoryVectorStore
) -> None:
    missing_doc = upload(service, app_database, owner, b"Alpha document about invoices. " * 60, "a.txt")
    tampered_doc = upload(service, app_database, owner, b"Beta document about payroll. " * 60, "b.txt")
    clean_doc = upload(service, app_database, owner, b"Gamma document about travel. " * 60, "c.txt")
    service.process_pending(app_database, limit=10)

    lost = sorted(store.vector_ids_of(missing_doc))[0]
    del store.vectors[lost]  # missing vector
    tampered = sorted(store.vector_ids_of(tampered_doc))[0]
    store.set_metadata(tampered, document_id=str(clean_doc))  # mismatched metadata
    orphan = str(uuid.uuid4())
    store.vectors[orphan] = ([1.0] + [0.0] * 63, {"document_id": str(uuid.uuid4())})

    report = check_index(app_database, service, repair=False)
    assert (report.missing_vectors, report.mismatched_vectors, report.orphaned_vectors) == (1, 1, 1)
    assert report.documents_to_reindex == {missing_doc, tampered_doc}
    assert not report.consistent and orphan in store.vectors  # report only: nothing changed

    report = check_index(app_database, service, repair=True)
    assert report.vectors_deleted == 2 and report.documents_requeued == 2
    assert orphan not in store.vectors and tampered not in store.vectors
    assert source(app_database, clean_doc).status is IngestionStatus.READY

    service.process_pending(app_database, limit=10)
    assert check_index(app_database, service, repair=False).consistent


async def test_consistency_check_leaves_documents_in_progress_alone(
    service: IngestionService, app_database: Database, owner: Principal, store: MemoryVectorStore
) -> None:
    document_id = upload(service, app_database, owner)
    service._claim(app_database, document_id, uuid.uuid4())  # a worker is on it
    in_flight = str(uuid.uuid4())
    store.vectors[in_flight] = ([1.0] + [0.0] * 63, {"document_id": str(document_id)})

    report = check_index(app_database, service, repair=True)

    assert report.orphaned_vectors == 1 and report.vectors_deleted == 0
    assert in_flight in store.vectors
    assert source(app_database, document_id).status is IngestionStatus.PROCESSING


async def test_consistency_check_requeues_outdated_documents(
    auth_settings: Settings, upload_dir: Path, service: IngestionService, app_database: Database, owner: Principal
) -> None:
    document_id = upload(service, app_database, owner, TEXT.encode())
    service.process(app_database, document_id)
    other = HashEmbedder(name="other")
    upgraded = IngestionService(LocalFileStorage(upload_dir), auth_settings, Indexer(other, MemoryVectorStore(model_id=other.model_id)))

    report = check_index(app_database, upgraded, repair=True)

    assert report.outdated_documents == 1 and report.documents_requeued == 1
    assert source(app_database, document_id).status is IngestionStatus.PENDING


# --- Worker and maintenance commands ----------------------------------------------------------------


class FakeComponents:
    def __init__(self, embedder: HashEmbedder, store: MemoryVectorStore) -> None:
        self.indexer = Indexer(embedder, store)
        self.closed = False

    def close(self) -> None:
        self.closed = True


def rag_script_settings(auth_settings: Settings) -> Settings:
    return auth_settings.model_copy(update={"ollama_base_url": "http://ollama.test:1", "chroma_url": "http://chroma.test:1"})


async def test_worker_processes_and_indexes_until_stopped(
    service: IngestionService, app_database: Database, owner: Principal, store: MemoryVectorStore
) -> None:
    import threading

    from scripts.worker import Worker

    first, second = upload(service, app_database, owner), upload(service, app_database, owner, (TEXT + " second").encode())
    worker = Worker(service, app_database, batch_size=1, poll_interval=0.05)
    thread = threading.Thread(target=worker.run)
    thread.start()
    try:
        for _ in range(200):
            if all(source(app_database, d).status is IngestionStatus.READY for d in (first, second)):
                break
            threading.Event().wait(0.05)
    finally:
        worker.stop()
        thread.join(timeout=10)
    assert not thread.is_alive()
    assert {source(app_database, d).status for d in (first, second)} == {IngestionStatus.READY}
    assert chunk_ids(app_database, first) <= set(store.vectors)


async def test_worker_survives_a_failing_round(service: IngestionService, app_database: Database) -> None:
    import threading

    from scripts.worker import Worker

    calls = {"n": 0}

    def broken(*args: object, **kwargs: object) -> list[uuid.UUID]:
        calls["n"] += 1
        if calls["n"] >= 2:
            worker.stop()
        raise RuntimeError("database down")

    service.claimable_document_ids = broken  # type: ignore[method-assign]
    worker = Worker(service, app_database, batch_size=1, poll_interval=0.01)
    thread = threading.Thread(target=worker.run)
    thread.start()
    thread.join(timeout=10)
    assert not thread.is_alive() and calls["n"] == 2


async def test_maintenance_commands_check_and_repair_the_index(
    service: IngestionService,
    app_database: Database,
    owner: Principal,
    auth_settings: Settings,
    embedder: HashEmbedder,
    store: MemoryVectorStore,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io

    from scripts import ingestion as script

    components = FakeComponents(embedder, store)
    monkeypatch.setattr(script.RagComponents, "from_settings", classmethod(lambda cls, settings: components))
    settings = rag_script_settings(auth_settings)
    document_id = upload(service, app_database, owner)
    out = io.StringIO()

    assert script.run(["process"], settings=settings, out=out) == script.EXIT_OK
    assert script.run(["check-index"], settings=settings, out=out) == script.EXIT_OK
    store.vectors.pop(next(iter(chunk_ids(app_database, document_id))))
    assert script.run(["check-index"], settings=settings, out=out) == script.EXIT_INCONSISTENT
    assert script.run(["check-index", "--repair"], settings=settings, out=out) == script.EXIT_OK
    assert source(app_database, document_id).status is IngestionStatus.PENDING
    assert script.run(["process"], settings=settings, out=out) == script.EXIT_OK
    assert script.run(["check-index"], settings=settings, out=out) == script.EXIT_OK
    assert script.run(["requeue-outdated"], settings=settings, out=out) == script.EXIT_OK

    lines = out.getvalue().splitlines()
    assert "missing: 1" in lines[2] and lines[4].startswith("Deleted 0 vector(s), queued 1 document(s)")
    assert lines[-1] == "Queued 0 document(s) for re-indexing."
    assert components.closed
    assert script.run(["check-index"], settings=auth_settings, out=out) == script.EXIT_ERROR
