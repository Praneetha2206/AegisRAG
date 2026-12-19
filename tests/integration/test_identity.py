"""PostgreSQL integration tests for the identity and RBAC schema.

Covers the seed migration (and that it matches app.security.permissions),
database constraints, the user-creation service and the create_admin script.
Every test starts from the freshly seeded state (``app_database`` fixture).
"""

import io
import threading
import uuid

import pytest
from alembic import command
from sqlalchemy import delete, func, inspect, select, update
from sqlalchemy.exc import DataError, IntegrityError
from sqlalchemy.orm import selectinload

from app.core.config import Settings
from app.db.models import PermissionRecord, Role, RolePermission, User, UserRole
from app.db.session import Database
from app.security.passwords import PasswordHasher, PasswordPolicyError
from app.security.permissions import (
    PERMISSION_DESCRIPTIONS,
    SYSTEM_ROLE_PERMISSIONS,
    Permission,
    SystemRole,
)
from app.security.principal import AccountStatus
from app.services.exceptions import EmailAlreadyRegisteredError, RoleNotFoundError
from app.services.users import create_user, get_user_by_email
from scripts import create_admin
from tests.support import (
    SeedSnapshot,
    SettingsFactory,
    alembic_config,
    reset_identity_data,
    snapshot_seed_data,
)

pytestmark = pytest.mark.postgres

PASSWORD = "correct horse battery staple"


@pytest.fixture
def hasher() -> PasswordHasher:
    return PasswordHasher(time_cost=1, memory_cost_kib=8, parallelism=1, max_concurrency=8)


@pytest.fixture
def cheap_settings(make_settings: SettingsFactory, test_database_url: str) -> Settings:
    return make_settings(
        database_url=test_database_url, password_hash_time_cost=1, password_hash_memory_kib=8,
        password_hash_parallelism=1,
    )


def role_grants(database: Database) -> dict[str, set[str]]:
    with database.session() as session:
        rows = session.execute(
            select(Role.name, PermissionRecord.code)
            .join(RolePermission, RolePermission.role_id == Role.id)
            .join(PermissionRecord, PermissionRecord.id == RolePermission.permission_id)
        ).all()
        grants: dict[str, set[str]] = {}
        for role, code in rows:
            grants.setdefault(role, set()).add(code)
        return grants


def make_user(database: Database, hasher: PasswordHasher, email: str, **kwargs: object) -> uuid.UUID:
    with database.session() as session, session.begin():
        return create_user(session, email=email, password=PASSWORD, hasher=hasher, **kwargs).id  # type: ignore[arg-type]


# --- Seed migration ----------------------------------------------------------------


def test_seeded_permissions_match_the_code(app_database: Database) -> None:
    with app_database.session() as session:
        stored = dict(session.execute(select(PermissionRecord.code, PermissionRecord.description)).all())

    assert stored == {code.value: text for code, text in PERMISSION_DESCRIPTIONS.items()}


def test_seeded_system_roles_match_the_code(app_database: Database) -> None:
    with app_database.session() as session:
        roles = {role.name: role.is_system for role in session.scalars(select(Role))}

    assert roles == {"admin": True, "user": True}
    assert role_grants(app_database) == {
        role.value: {permission.value for permission in permissions}
        for role, permissions in SYSTEM_ROLE_PERMISSIONS.items()
    }


def test_migration_seed_itself_matches_the_code(
    migrated_test_database: str, app_database: Database
) -> None:
    """Re-run the migration from scratch: the seed, not the test reset, is checked."""
    config = alembic_config(migrated_test_database)
    command.downgrade(config, "6be4f01be321")
    try:
        command.upgrade(config, "head")
        test_seeded_permissions_match_the_code(app_database)
        test_seeded_system_roles_match_the_code(app_database)
        assert Permission.DOCUMENTS_READ_ANY.value not in role_grants(app_database)["admin"]
    finally:
        command.upgrade(config, "head")


def test_models_match_the_migrated_schema(app_database: Database) -> None:
    from alembic.autogenerate import compare_metadata
    from alembic.migration import MigrationContext

    from app.db.models import Base

    with app_database.engine.connect() as connection:
        differences = compare_metadata(MigrationContext.configure(connection), Base.metadata)

    assert differences == []


def test_identity_tables_exist(app_database: Database) -> None:
    tables = set(inspect(app_database.engine).get_table_names())

    assert {"users", "roles", "permissions", "user_roles", "role_permissions"} <= tables


# --- Constraints -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("column", "value", "constraint"),
    [
        ("email", "Upper@Example.com", "ck_users_email_lowercase"),
        ("status", "superuser", "ck_users_account_status"),
        ("failed_login_count", -1, "ck_users_failed_login_count_non_negative"),
    ],
)
def test_user_check_constraints(
    app_database: Database, column: str, value: object, constraint: str
) -> None:
    row = {"email": "x@example.com", "password_hash": "h", column: value}
    with pytest.raises(IntegrityError) as error, app_database.session() as session, session.begin():
        session.execute(User.__table__.insert().values(**row))

    assert error.value.orig.diag.constraint_name == constraint  # type: ignore[union-attr]


@pytest.mark.parametrize("name", ["Admin", "a", "has space", "1st", "x" * 51])
def test_role_name_format(app_database: Database, name: str) -> None:
    # Too long fails on the column length (DataError), the rest on the CHECK.
    with pytest.raises((IntegrityError, DataError)), app_database.session() as session, session.begin():
        session.add(Role(name=name))


def test_assigned_role_cannot_be_deleted(app_database: Database, hasher: PasswordHasher) -> None:
    make_user(app_database, hasher, "alice@example.com")

    with pytest.raises(IntegrityError) as error, app_database.session() as session, session.begin():
        session.execute(delete(Role).where(Role.name == "user"))

    assert error.value.orig.diag.constraint_name == "fk_user_roles_role_id_roles"  # type: ignore[union-attr]


def test_granted_permission_cannot_be_deleted(app_database: Database) -> None:
    with pytest.raises(IntegrityError), app_database.session() as session, session.begin():
        session.execute(delete(PermissionRecord).where(PermissionRecord.code == "documents:create"))


def test_deleting_a_user_removes_assignments_and_keeps_audit_link(
    app_database: Database, hasher: PasswordHasher
) -> None:
    admin_id = make_user(app_database, hasher, "boss@example.com")
    user_id = make_user(app_database, hasher, "alice@example.com", assigned_by_id=admin_id)

    with app_database.session() as session, session.begin():
        session.execute(delete(User).where(User.id == admin_id))
    with app_database.session() as session:
        assignment = session.scalars(select(UserRole).where(UserRole.user_id == user_id)).one()
        assert assignment.assigned_by_id is None  # SET NULL
        assert session.scalar(select(func.count()).select_from(UserRole).where(UserRole.user_id == admin_id)) == 0


def test_updated_at_changes_on_update(app_database: Database, hasher: PasswordHasher) -> None:
    user_id = make_user(app_database, hasher, "alice@example.com")
    with app_database.session() as session:
        before = session.get_one(User, user_id).updated_at

    with app_database.session() as session, session.begin():
        session.execute(update(User).where(User.id == user_id).values(display_name="Alice"))
    with app_database.session() as session:
        assert session.get_one(User, user_id).updated_at > before


# --- User service ------------------------------------------------------------------


def test_create_user_defaults(app_database: Database, hasher: PasswordHasher) -> None:
    user_id = make_user(app_database, hasher, "  Alice@Example.COM ", display_name="Alice")

    with app_database.session() as session:
        user = session.scalars(
            select(User).where(User.id == user_id).options(selectinload(User.roles))
        ).one()
        assert user.email == "alice@example.com"
        assert user.status is AccountStatus.ACTIVE
        assert user.failed_login_count == 0 and user.locked_until is None
        assert [role.name for role in user.roles] == ["user"]
        assert hasher.verify(user.password_hash, PASSWORD)
        assert PASSWORD not in user.password_hash
        assert "alice" not in repr(user) and user.password_hash not in repr(user)


def test_duplicate_email_any_case(app_database: Database, hasher: PasswordHasher) -> None:
    make_user(app_database, hasher, "alice@example.com")

    with pytest.raises(EmailAlreadyRegisteredError):
        make_user(app_database, hasher, "ALICE@example.com")


def test_duplicate_keeps_the_callers_transaction_usable(
    app_database: Database, hasher: PasswordHasher
) -> None:
    make_user(app_database, hasher, "alice@example.com")

    with app_database.session() as session, session.begin():
        with pytest.raises(EmailAlreadyRegisteredError):
            create_user(session, email="alice@example.com", password=PASSWORD, hasher=hasher)
        create_user(session, email="bob@example.com", password=PASSWORD, hasher=hasher)

    with app_database.session() as session:
        assert get_user_by_email(session, "bob@example.com") is not None


def test_simultaneous_registrations_create_one_account(
    app_database: Database, hasher: PasswordHasher
) -> None:
    barrier = threading.Barrier(5)
    outcomes: list[str] = []

    def register() -> None:
        with app_database.session() as session:
            barrier.wait()
            try:
                with session.begin():
                    create_user(session, email="race@example.com", password=PASSWORD, hasher=hasher)
                outcomes.append("created")
            except EmailAlreadyRegisteredError:
                outcomes.append("duplicate")

    threads = [threading.Thread(target=register) for _ in range(5)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(outcomes) == ["created"] + ["duplicate"] * 4
    with app_database.session() as session:
        assert session.scalar(select(func.count()).select_from(User)) == 1


def test_weak_password_creates_nothing(app_database: Database, hasher: PasswordHasher) -> None:
    with pytest.raises(PasswordPolicyError), app_database.session() as session, session.begin():
        create_user(session, email="alice@example.com", password="short", hasher=hasher)

    with app_database.session() as session:
        assert session.scalar(select(func.count()).select_from(User)) == 0


def test_unknown_role_creates_nothing(app_database: Database, hasher: PasswordHasher) -> None:
    with pytest.raises(RoleNotFoundError), app_database.session() as session, session.begin():
        create_user(
            session, email="alice@example.com", password=PASSWORD, hasher=hasher,
            role_names=["user", "superuser"],
        )

    with app_database.session() as session:
        assert session.scalar(select(func.count()).select_from(User)) == 0


def test_roles_are_not_loaded_implicitly(app_database: Database, hasher: PasswordHasher) -> None:
    user_id = make_user(app_database, hasher, "alice@example.com")

    with app_database.session() as session:
        user = session.get_one(User, user_id)
        with pytest.raises(Exception, match="lazy='raise'"):
            _ = user.roles


# --- Test isolation ----------------------------------------------------------------


def test_reset_restores_the_seed_exactly(
    app_database: Database, hasher: PasswordHasher, seed_snapshot: SeedSnapshot
) -> None:
    make_user(app_database, hasher, "alice@example.com")
    with app_database.session() as session, session.begin():
        session.add(Role(name="auditor"))
        session.execute(delete(RolePermission))
        session.execute(update(Role).where(Role.name == "user").values(description="changed"))

    reset_identity_data(app_database.engine, seed_snapshot)

    assert snapshot_seed_data(app_database.engine) == seed_snapshot

    with app_database.session() as session:
        assert session.scalar(select(func.count()).select_from(User)) == 0
        assert set(session.scalars(select(Role.name))) == {"admin", "user"}


# --- create_admin script -------------------------------------------------------------


def run_script(settings: Settings, *args: str, password: str = PASSWORD, repeat: str | None = None) -> tuple[int, str]:
    answers = iter([password, password if repeat is None else repeat])
    out = io.StringIO()
    code = create_admin.run(list(args), settings=settings, prompt=lambda _: next(answers), out=out)
    return code, out.getvalue()


def admin_ids(database: Database) -> set[uuid.UUID]:
    with database.session() as session:
        return set(
            session.scalars(
                select(UserRole.user_id).join(Role).where(Role.name == SystemRole.ADMIN.value)
            )
        )


def test_create_admin(app_database: Database, cheap_settings: Settings) -> None:
    code, output = run_script(cheap_settings, "--email", "Admin@Example.com")

    assert code == 0
    with app_database.session() as session:
        user = get_user_by_email(session, "admin@example.com")
        assert user is not None and admin_ids(app_database) == {user.id}
        assert str(user.id) in output
    assert PASSWORD not in output and "admin@example.com" not in output


def test_create_admin_password_from_stdin(app_database: Database, cheap_settings: Settings) -> None:
    out = io.StringIO()
    code = create_admin.run(
        ["--email", "admin@example.com", "--password-stdin"],
        settings=cheap_settings, stdin=io.StringIO(PASSWORD + "\n"), out=out,
        prompt=lambda _: pytest.fail("must not prompt"),
    )

    assert code == 0 and len(admin_ids(app_database)) == 1


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"repeat": "something different"}, "do not match"),
        ({"password": "short"}, "at least"),
    ],
)
def test_create_admin_rejects_bad_passwords(
    app_database: Database, cheap_settings: Settings, kwargs: dict[str, str], message: str
) -> None:
    code, output = run_script(cheap_settings, "--email", "admin@example.com", **kwargs)

    assert code == 1 and message in output
    assert admin_ids(app_database) == set()


def test_create_admin_rejects_invalid_email(app_database: Database, cheap_settings: Settings) -> None:
    code, output = run_script(cheap_settings, "--email", "not-an-email")

    assert code == 1 and "valid e-mail" in output


def test_existing_account_needs_explicit_promotion(
    app_database: Database, cheap_settings: Settings, hasher: PasswordHasher
) -> None:
    user_id = make_user(app_database, hasher, "alice@example.com")

    code, output = run_script(cheap_settings, "--email", "alice@example.com")
    assert code == 1 and "--promote-existing" in output and admin_ids(app_database) == set()

    for expected in ("promoted to administrator", "already an administrator"):
        code, output = run_script(
            cheap_settings, "--email", "alice@example.com", "--promote-existing",
            password="unused", repeat="unused",
        )
        assert code == 0 and expected in output
    assert admin_ids(app_database) == {user_id}


def test_password_is_not_a_command_line_option() -> None:
    with pytest.raises(SystemExit):
        create_admin.run(["--email", "a@example.com", "--password", PASSWORD], out=io.StringIO())


def test_create_admin_without_database_url(make_settings: SettingsFactory) -> None:
    out = io.StringIO()

    assert create_admin.run(["--email", "a@example.com"], settings=make_settings(), out=out) == 1
    assert "AEGIS_DATABASE_URL" in out.getvalue()
