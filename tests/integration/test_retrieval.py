"""Secure retrieval against PostgreSQL, with the in-memory embedder and store.

Every test indexes real documents through IngestionService, so chunk IDs,
hashes and metadata are exactly what production writes.
"""

import io
import logging
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pytest
from sqlalchemy import delete, update

from app.core.config import Settings
from app.core.storage import LocalFileStorage
from app.db.models import DocumentSource, Role, User, UserRole
from app.db.session import Database
from app.rag.indexing import Indexer
from app.rag.vector_store import VectorHit
from app.security.permissions import AccessLevel
from app.security.principal import AccountStatus, Principal
from app.services import documents as document_service
from app.services.exceptions import InvalidRequestError, PermissionDeniedError
from app.services.ingestion import IngestionService
from app.services.retrieval import (
    AuthorizedContext,
    QueryNotAllowedError,
    RetrievalResult,
    RetrievalService,
    SearchUnavailableError,
)
from tests.integration.conftest import Accounts
from tests.rag_fakes import HashEmbedder, MemoryVectorStore, unavailable_embedder, unavailable_store

pytestmark = [pytest.mark.postgres, pytest.mark.anyio]

SECRET = "The quarterly payroll for the Zurich office totals four million francs. " * 20
PUBLIC = "The cafeteria opens at eight and serves breakfast until ten every weekday. " * 20


class World:
    """Users, documents and the services under test."""

    def __init__(self, database: Database, accounts: Accounts, ingestion: IngestionService, retrieval: RetrievalService, store: MemoryVectorStore) -> None:
        self.database, self.accounts, self.ingestion, self.retrieval, self.store = database, accounts, ingestion, retrieval, store

    def user(self, name: str, *roles: str) -> uuid.UUID:
        return self.accounts.create(name, *roles)[0]

    def principal(self, user_id: uuid.UUID) -> Principal:
        return self.accounts.principal(user_id)

    def document(self, owner: uuid.UUID, text: str, name: str = "doc.txt") -> uuid.UUID:
        with self.database.session() as session:
            view = self.ingestion.upload(
                session, self.principal(owner), io.BytesIO(text.encode()), filename=name, media_type="text/plain", title=name
            )
        outcome = self.ingestion.process(self.database, view.document.id)
        assert outcome is not None and outcome.error_code is None
        return view.document.id

    def search(self, user_id: uuid.UUID, query: str = "payroll Zurich office francs", **options: object) -> RetrievalResult:
        return self.retrieval.retrieve(self.database, self.principal(user_id), query, **options)  # type: ignore[arg-type]

    def documents_found(self, user_id: uuid.UUID, query: str = "payroll Zurich office francs", **options: object) -> set[uuid.UUID]:
        return {chunk.document_id for chunk in self.search(user_id, query, **options).chunks}

    def loader(self, user_id: uuid.UUID) -> Callable[..., Principal | None]:
        return lambda session: self.accounts.auth.load_principal(session, user_id, datetime(2100, 1, 1, tzinfo=UTC))

    def grant(self, owner: uuid.UUID, document_id: uuid.UUID, user_id: uuid.UUID, level: AccessLevel = AccessLevel.READ) -> None:
        with self.database.session() as session:
            document_service.grant_user(session, self.principal(owner), document_id, user_id, level)

    def revoke(self, owner: uuid.UUID, document_id: uuid.UUID, user_id: uuid.UUID) -> None:
        with self.database.session() as session:
            document_service.revoke_user(session, self.principal(owner), document_id, user_id)

    def set_membership(self, user_id: uuid.UUID, role_name: str, member: bool) -> None:
        with self.database.session() as session, session.begin():
            role_id = session.query(Role.id).filter(Role.name == role_name).scalar()
            if member:
                session.add(UserRole(user_id=user_id, role_id=role_id))
            else:
                session.execute(delete(UserRole).where(UserRole.user_id == user_id, UserRole.role_id == role_id))


@pytest.fixture
def world(auth_settings: Settings, upload_dir: Path, app_database: Database, accounts: Accounts) -> World:
    embedder = HashEmbedder()
    store = MemoryVectorStore(model_id=embedder.model_id)
    ingestion = IngestionService(LocalFileStorage(upload_dir), auth_settings, Indexer(embedder, store))
    retrieval = RetrievalService(embedder, store, auth_settings.model_copy(update={"retrieval_max_distance": 2.0}))
    return World(app_database, accounts, ingestion, retrieval, store)


# --- Basics ------------------------------------------------------------------------------------------


async def test_owner_finds_their_document_with_text_from_postgresql(world: World) -> None:
    alice = world.user("alice")
    document_id = world.document(alice, SECRET, "payroll.txt")

    result = world.search(alice)

    assert result.chunks and {c.document_id for c in result.chunks} == {document_id}
    top = result.chunks[0]
    assert top.text in SECRET and top.document_title == "payroll.txt"
    assert [c.distance for c in result.chunks] == sorted(c.distance for c in result.chunks)
    assert world.store.queries[-1].document_ids == [str(document_id)]


async def test_results_are_ranked_by_similarity(world: World) -> None:
    alice = world.user("alice")
    payroll = world.document(alice, SECRET, "payroll.txt")
    world.document(alice, PUBLIC, "cafeteria.txt")
    assert world.search(alice, top_k=1).chunks[0].document_id == payroll


async def test_a_user_without_readable_documents_never_searches(world: World) -> None:
    alice, mallory = world.user("alice"), world.user("mallory")
    world.document(alice, SECRET)

    result = world.search(mallory)

    assert result.chunks == () and result.stats.searched_documents == 0
    assert world.store.queries == []  # the vector store was not even asked


async def test_query_permission_is_required(world: World, accounts: Accounts) -> None:
    accounts.role("uploader_only", "documents:create")
    uploader = world.user("uploader", "uploader_only")
    with pytest.raises(QueryNotAllowedError):
        world.search(uploader)


@pytest.mark.parametrize(("query", "top_k"), [("", None), ("   ", None), ("x" * 2001, None), ("ok", 0), ("ok", 21), ("ok", True)])
async def test_invalid_requests_are_refused(world: World, query: str, top_k: object) -> None:
    alice = world.user("alice")
    with pytest.raises(InvalidRequestError):
        world.search(alice, query, top_k=top_k)


async def test_services_down_give_a_temporary_error(world: World) -> None:
    alice = world.user("alice")
    world.document(alice, SECRET)
    world.store.failures["query"] = unavailable_store()
    with pytest.raises(SearchUnavailableError):
        world.search(alice)
    del world.store.failures["query"]
    world.retrieval.embedder.fail = unavailable_embedder()  # type: ignore[attr-defined]
    with pytest.raises(SearchUnavailableError):
        world.search(alice)


# --- Access control ------------------------------------------------------------------------------------


async def test_strangers_never_get_other_users_chunks(world: World) -> None:
    alice, bob = world.user("alice"), world.user("bob")
    secret = world.document(alice, SECRET, "secret.txt")
    own = world.document(bob, PUBLIC, "bob.txt")

    assert world.documents_found(bob) == {own}
    assert secret not in world.documents_found(bob, document_ids=[secret])


async def test_naming_an_unreadable_document_looks_like_naming_a_missing_one(world: World) -> None:
    alice, bob = world.user("alice"), world.user("bob")
    secret = world.document(alice, SECRET)
    unreadable = world.search(bob, document_ids=[secret])
    missing = world.search(bob, document_ids=[uuid.uuid4()])
    assert unreadable.chunks == missing.chunks == () and unreadable.stats == missing.stats


async def test_grants_and_revocation_apply_immediately(world: World) -> None:
    alice, bob = world.user("alice"), world.user("bob")
    secret = world.document(alice, SECRET)

    world.grant(alice, secret, bob)
    assert world.documents_found(bob) == {secret}
    world.revoke(alice, secret, bob)
    assert world.documents_found(bob) == set()


async def test_role_grants_follow_role_membership(world: World, accounts: Accounts) -> None:
    accounts.role("finance", "documents:query")
    alice, bob = world.user("alice"), world.user("bob")
    secret = world.document(alice, SECRET)
    with world.database.session() as session:
        document_service.grant_role(session, world.principal(alice), secret, "finance", AccessLevel.READ)

    assert world.documents_found(bob) == set()
    world.set_membership(bob, "finance", True)
    assert world.documents_found(bob) == {secret}
    world.set_membership(bob, "finance", False)
    assert world.documents_found(bob) == set()


async def test_manage_any_never_grants_content(world: World) -> None:
    alice, admin = world.user("alice"), world.user("admin", "admin")
    world.document(alice, SECRET)
    assert "documents:manage_any" in {p.value for p in world.principal(admin).permissions}
    assert world.documents_found(admin) == set()


async def test_read_any_reads_everything(world: World, accounts: Accounts) -> None:
    accounts.role("auditor", "documents:read_any", "documents:query")
    alice, auditor = world.user("alice"), world.user("auditor", "auditor")
    secret = world.document(alice, SECRET)
    assert world.documents_found(auditor) == {secret}


async def test_ownership_transfer_moves_access(world: World) -> None:
    alice, bob = world.user("alice"), world.user("bob")
    secret = world.document(alice, SECRET)

    with world.database.session() as session:
        document_service.transfer_ownership(session, world.principal(alice), secret, bob)

    assert world.documents_found(bob) == {secret}
    assert world.documents_found(alice) == set()


async def test_only_ready_documents_of_the_current_model_are_searched(world: World) -> None:
    alice = world.user("alice")
    ready = world.document(alice, SECRET, "ready.txt")
    outdated = world.document(alice, SECRET + " outdated", "outdated.txt")
    with world.database.session() as session, session.begin():
        session.execute(update(DocumentSource).where(DocumentSource.document_id == outdated).values(embedding_model="fake/old/64"))
    with world.database.session() as session:
        pending = world.ingestion.upload(
            session, world.principal(alice), io.BytesIO((SECRET + " pending").encode()), filename="p.txt", media_type="text/plain", title=None
        ).document.id

    assert world.documents_found(alice) == {ready}
    assert set(world.store.queries[-1].document_ids) == {str(ready)}
    assert str(pending) not in world.store.queries[-1].document_ids


# --- Untrusted vector store --------------------------------------------------------------------------


def hits_for(world: World, document_id: uuid.UUID) -> list[VectorHit]:
    return [VectorHit(v, 0.1, dict(m)) for v, (_, m) in world.store.vectors.items() if m["document_id"] == str(document_id)]


async def test_hits_outside_the_filter_are_discarded(world: World, caplog: pytest.LogCaptureFixture) -> None:
    """A store that ignores the filter (bug, compromise) cannot leak."""
    alice, bob = world.user("alice"), world.user("bob")
    secret = world.document(alice, SECRET)
    own = world.document(bob, PUBLIC)
    world.store.forced_hits = hits_for(world, secret) + hits_for(world, own)

    with caplog.at_level(logging.WARNING, logger="aegisrag.security"):
        result = world.search(bob)

    assert {c.document_id for c in result.chunks} == {own}
    assert result.stats.discarded_unauthorized == len(hits_for(world, secret))
    assert "retrieval_candidate_unauthorized" in caplog.messages


async def test_relabelled_metadata_cannot_smuggle_chunks(world: World) -> None:
    """Metadata claiming a foreign chunk belongs to the requester's document."""
    alice, bob = world.user("alice"), world.user("bob")
    secret = world.document(alice, SECRET)
    own = world.document(bob, PUBLIC)
    for hit in hits_for(world, secret):
        world.store.set_metadata(hit.vector_id, document_id=str(own))

    result = world.search(bob)

    assert all(chunk.document_id == own for chunk in result.chunks)
    assert all(chunk.text not in SECRET for chunk in result.chunks)
    assert result.stats.discarded_stale > 0  # PostgreSQL says the chunk is Alice's


async def test_stale_and_forged_vectors_are_discarded(world: World) -> None:
    alice = world.user("alice")
    document_id = world.document(alice, SECRET)
    [real, *_] = hits_for(world, document_id)
    world.store.forced_hits = [
        VectorHit(str(uuid.uuid4()), 0.0, {"document_id": str(document_id)}),  # no such chunk
        VectorHit("not-a-uuid", 0.0, {}),
        VectorHit(real.vector_id, float("nan"), dict(real.metadata)),
        VectorHit(real.vector_id, -0.5, dict(real.metadata)),
        VectorHit(real.vector_id, 0.1, {**real.metadata, "content_sha256": "0" * 64}),  # content changed
    ]

    result = world.search(alice)

    assert result.chunks == ()
    assert (result.stats.discarded_invalid, result.stats.discarded_stale) == (3, 2)


async def test_distance_threshold(world: World, auth_settings: Settings) -> None:
    alice = world.user("alice")
    world.document(alice, SECRET)
    strict = RetrievalService(world.retrieval.embedder, world.store, auth_settings.model_copy(update={"retrieval_max_distance": 0.01}))
    result = strict.retrieve(world.database, world.principal(alice), "unrelated breakfast cafeteria weekday")
    assert result.chunks == () and result.stats.discarded_distance > 0


async def test_deleted_document_vectors_are_ignored(world: World) -> None:
    alice = world.user("alice")
    document_id = world.document(alice, SECRET)
    hits = hits_for(world, document_id)
    with world.database.session() as session:
        world.ingestion.delete_document(session, world.principal(alice), document_id)
    world.store.forced_hits = hits  # the vector deletion "failed"
    assert world.search(alice).chunks == ()


# --- Final check before generation ---------------------------------------------------------------------


async def test_revalidation_keeps_authorized_chunks(world: World) -> None:
    alice = world.user("alice")
    world.document(alice, SECRET)
    result = world.search(alice)
    context = world.retrieval.revalidate(world.database, world.loader(alice), result)
    assert isinstance(context, AuthorizedContext) and context.chunks == result.chunks


async def test_revocation_between_retrieval_and_generation_removes_chunks(world: World) -> None:
    alice, bob = world.user("alice"), world.user("bob")
    secret = world.document(alice, SECRET)
    own = world.document(bob, PUBLIC)
    world.grant(alice, secret, bob)
    result = world.search(bob, "payroll Zurich cafeteria breakfast")
    assert {c.document_id for c in result.chunks} == {secret, own}

    world.revoke(alice, secret, bob)
    context = world.retrieval.revalidate(world.database, world.loader(bob), result)

    assert {c.document_id for c in context.chunks} == {own}


async def test_document_changed_or_deleted_before_generation(world: World) -> None:
    alice = world.user("alice")
    changed = world.document(alice, SECRET, "a.txt")
    deleted = world.document(alice, SECRET.replace("Zurich", "Geneva"), "b.txt")
    result = world.search(alice, "payroll office francs Zurich Geneva", top_k=10)
    assert {c.document_id for c in result.chunks} == {changed, deleted}

    world.ingestion.requeue_documents(world.database, {changed})  # being re-processed
    with world.database.session() as session:
        world.ingestion.delete_document(session, world.principal(alice), deleted)

    assert world.retrieval.revalidate(world.database, world.loader(alice), result).chunks == ()


async def test_disabled_account_is_refused_before_generation(world: World) -> None:
    alice = world.user("alice")
    world.document(alice, SECRET)
    result = world.search(alice)
    with world.database.session() as session, session.begin():
        session.execute(update(User).where(User.id == alice).values(status=AccountStatus.DISABLED))
    with pytest.raises(PermissionDeniedError):
        world.retrieval.revalidate(world.database, world.loader(alice), result)


async def test_losing_the_query_permission_is_refused_before_generation(world: World, accounts: Accounts) -> None:
    accounts.role("searcher", "documents:query", "documents:create")
    carol = world.user("carol", "searcher")
    world.document(carol, SECRET)
    result = world.search(carol)
    world.set_membership(carol, "searcher", False)
    with pytest.raises(QueryNotAllowedError):
        world.retrieval.revalidate(world.database, world.loader(carol), result)


async def test_a_result_cannot_be_revalidated_for_another_user(world: World) -> None:
    alice, bob = world.user("alice"), world.user("bob")
    world.document(alice, SECRET)
    result = world.search(alice)
    with pytest.raises(PermissionDeniedError):
        world.retrieval.revalidate(world.database, world.loader(bob), result)


async def test_authorized_context_cannot_be_forged(world: World) -> None:
    with pytest.raises(TypeError):
        AuthorizedContext(object(), uuid.uuid4(), ())
