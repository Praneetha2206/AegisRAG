"""Declarative base and reusable ORM conventions.

Every model inherits from :class:`Base`, so all tables share one
``MetaData`` (which Alembic compares against the database) and one set of
naming conventions.

Conventions:

* Primary keys are UUIDs (:class:`UUIDPrimaryKeyMixin`). UUIDs can be created
  before inserting, are safe to expose in URLs, and do not reveal how many
  rows exist, unlike sequential integers.
* All timestamps are ``timestamptz`` in UTC (``type_annotation_map``).
* Append-only tables (audit events) use :class:`CreatedAtMixin`; tables whose
  rows change use :class:`TimestampMixin`, which adds ``updated_at``.
* Constraint and index names follow :data:`NAMING_CONVENTION`, so Alembic
  can reliably find, alter and drop them later.
"""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, MetaData, func, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

NAMING_CONVENTION: dict[str, str] = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_N_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """Base class for all ORM models."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)
    type_annotation_map = {
        # Store every datetime with its time zone (timestamptz).
        datetime: DateTime(timezone=True),
    }


class UUIDPrimaryKeyMixin:
    """``id`` UUID primary key.

    Generated in Python (``uuid4``) so the ORM knows it before flushing, with
    a database default (``gen_random_uuid()``, built into PostgreSQL 13+) for
    rows inserted outside the ORM.
    """

    id: Mapped[uuid.UUID] = mapped_column(
        primary_key=True,
        sort_order=-100,  # first column in CREATE TABLE
        default=uuid.uuid4,
        server_default=text("gen_random_uuid()"),
    )


class CreatedAtMixin:
    """``created_at``, set by the database when the row is inserted."""

    created_at: Mapped[datetime] = mapped_column(server_default=func.now(), sort_order=100)


class TimestampMixin(CreatedAtMixin):
    """``created_at`` plus ``updated_at``, refreshed on every ORM update.

    ``updated_at`` is maintained by SQLAlchemy, so it changes on updates made
    through the ORM, not on raw SQL ``UPDATE`` statements.
    """

    updated_at: Mapped[datetime] = mapped_column(
        server_default=func.now(),
        onupdate=func.now(),
        sort_order=101,
    )
