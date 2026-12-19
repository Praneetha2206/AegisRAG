"""PostgreSQL tests of the document access rules themselves (service level).

These are the rules the future retrieval pipeline depends on: effective
levels, the accessible-documents subquery, and the re-check of retrieved
document IDs. Includes cross-user leakage and immediate revocation.
"""

import uuid

import pytest
from sqlalchemy import delete, select

from app.db.models import Document, DocumentPermission, Role, UserRole
from app.db.session import Database
from app.security.permissions import AccessLevel
from app.services.document_access import access_level, accessible_document_ids, authorized_subset
from tests.integration.conftest import Accounts

pytestmark = [pytest.mark.postgres, pytest.mark.anyio]


class World:
    """Alice owns two documents; Bob, Carol and an administrator exist."""

    def __init__(self, accounts: Accounts, database: Database) -> None:
        self.accounts, self.database = accounts, database
        accounts.role("team")
        self.alice, _ = accounts.create("alice")
        self.bob, _ = accounts.create("bob")
        self.carol, _ = accounts.create("carol", "user", "team")
        self.admin, _ = accounts.create("admin", "admin", "user")
        self.report = self.document(self.alice, "Q3 report")
        self.notes = self.document(self.alice, "Private notes")

    def document(self, owner: uuid.UUID, title: str) -> uuid.UUID:
        with self.database.session() as session, session.begin():
            document = Document(owner_id=owner, title=title)
            session.add(document)
            session.flush()
            return document.id

    def grant(self, document_id: uuid.UUID, level: AccessLevel, *, user: uuid.UUID | None = None, role: str | None = None) -> None:
        with self.database.session() as session, session.begin():
            role_id = None if role is None else session.scalars(select(Role.id).where(Role.name == role)).one()
            session.add(DocumentPermission(document_id=document_id, user_id=user, role_id=role_id, access_level=int(level)))

    def level(self, user: uuid.UUID, document_id: uuid.UUID) -> AccessLevel | None:
        principal = self.accounts.principal(user)
        with self.database.session() as session:
            return access_level(session, principal, session.get_one(Document, document_id))

    def accessible(self, user: uuid.UUID, min_level: AccessLevel = AccessLevel.READ) -> set[uuid.UUID]:
        principal = self.accounts.principal(user)
        with self.database.session() as session:
            return set(session.scalars(accessible_document_ids(principal, min_level)))


@pytest.fixture
def world(accounts: Accounts, app_database: Database) -> World:
    return World(accounts, app_database)


async def test_owner_has_full_access_and_others_none(world: World) -> None:
    assert world.level(world.alice, world.report) is AccessLevel.ADMIN
    assert world.level(world.bob, world.report) is None
    assert world.accessible(world.alice, AccessLevel.ADMIN) == {world.report, world.notes}
    assert world.accessible(world.bob) == set()


async def test_user_grant_levels_are_thresholds(world: World) -> None:
    world.grant(world.report, AccessLevel.WRITE, user=world.bob)

    assert world.level(world.bob, world.report) is AccessLevel.WRITE
    assert world.accessible(world.bob, AccessLevel.READ) == {world.report}
    assert world.accessible(world.bob, AccessLevel.WRITE) == {world.report}
    assert world.accessible(world.bob, AccessLevel.DELETE) == set()


async def test_highest_of_user_and_role_grants_wins(world: World) -> None:
    world.grant(world.report, AccessLevel.READ, user=world.carol)
    world.grant(world.report, AccessLevel.DELETE, role="team")

    assert world.level(world.carol, world.report) is AccessLevel.DELETE
    assert world.level(world.bob, world.report) is None  # not in the team


async def test_role_membership_changes_apply_immediately(world: World) -> None:
    world.grant(world.report, AccessLevel.READ, role="team")
    assert world.accessible(world.carol) == {world.report}

    with world.database.session() as session, session.begin():
        team_id = session.scalars(select(Role.id).where(Role.name == "team")).one()
        session.execute(delete(UserRole).where(UserRole.user_id == world.carol, UserRole.role_id == team_id))

    assert world.accessible(world.carol) == set()
    assert world.level(world.carol, world.report) is None


async def test_deleting_a_role_removes_its_grants(world: World) -> None:
    world.grant(world.report, AccessLevel.READ, role="team")
    with world.database.session() as session, session.begin():
        session.execute(delete(UserRole).where(UserRole.user_id == world.carol))
        session.execute(delete(Role).where(Role.name == "team"))
        assert session.scalars(select(DocumentPermission)).first() is None


async def test_administrators_have_no_content_access_by_default(world: World) -> None:
    """D3: the admin role manages documents but cannot read them."""
    assert world.level(world.admin, world.report) is None
    assert world.accessible(world.admin) == set()


async def test_read_any_gives_read_only(world: World, accounts: Accounts) -> None:
    accounts.role("auditor", "documents:read_any")
    auditor, _ = accounts.create("auditor", "auditor")

    assert world.level(auditor, world.report) is AccessLevel.READ
    assert world.accessible(auditor) == {world.report, world.notes}
    assert world.accessible(auditor, AccessLevel.WRITE) == set()


async def test_no_cross_user_leakage(world: World) -> None:
    bobs = world.document(world.bob, "Bob's draft")
    world.grant(world.report, AccessLevel.READ, user=world.bob)

    assert world.accessible(world.bob) == {bobs, world.report}
    assert world.accessible(world.alice) == {world.report, world.notes}
    assert world.notes not in world.accessible(world.bob)
    assert bobs not in world.accessible(world.carol)


async def test_retrieval_recheck_drops_unauthorised_and_unknown_ids(world: World) -> None:
    """What retrieval will do with candidate chunks' document IDs before
    sending anything to the model: keep only what PostgreSQL allows."""
    world.grant(world.report, AccessLevel.READ, user=world.bob)
    bob = world.accounts.principal(world.bob)
    candidates = {world.report, world.notes, uuid.uuid4()}

    with world.database.session() as session:
        assert authorized_subset(session, bob, candidates) == {world.report}
        assert authorized_subset(session, bob, candidates, AccessLevel.WRITE) == set()
        assert authorized_subset(session, bob, []) == set()


async def test_revoked_grant_is_effective_immediately(world: World) -> None:
    world.grant(world.report, AccessLevel.READ, user=world.bob)
    bob = world.accounts.principal(world.bob)
    with world.database.session() as session:
        assert authorized_subset(session, bob, {world.report}) == {world.report}

    with world.database.session() as session, session.begin():
        session.execute(delete(DocumentPermission))
    with world.database.session() as session:
        assert authorized_subset(session, bob, {world.report}) == set()


@pytest.mark.parametrize("values", [{"user_id": None, "role_id": None}, {"access_level": 5}, {"access_level": 0}])
async def test_grant_constraints(world: World, values: dict[str, object]) -> None:
    from sqlalchemy.exc import IntegrityError

    row = {"document_id": world.report, "user_id": world.bob, "role_id": None, "access_level": 1, **values}
    with pytest.raises(IntegrityError), world.database.session() as session, session.begin():
        session.execute(DocumentPermission.__table__.insert().values(**row))


async def test_one_grant_per_grantee(world: World) -> None:
    from sqlalchemy.exc import IntegrityError

    world.grant(world.report, AccessLevel.READ, user=world.bob)
    with pytest.raises(IntegrityError):
        world.grant(world.report, AccessLevel.WRITE, user=world.bob)
