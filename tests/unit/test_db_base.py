"""Unit tests for the ORM conventions in app.db.base (no database needed)."""

import uuid

from sqlalchemy import ForeignKey, MetaData, String
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.schema import CreateIndex, CreateTable

from app.db.base import (
    NAMING_CONVENTION,
    Base,
    CreatedAtMixin,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
)


class ScratchBase(DeclarativeBase):
    """Same configuration as Base, but a separate MetaData, so these example
    models never appear in Base.metadata (and therefore never in Alembic)."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)
    type_annotation_map = Base.type_annotation_map


class Article(UUIDPrimaryKeyMixin, TimestampMixin, ScratchBase):
    __tablename__ = "articles"

    slug: Mapped[str] = mapped_column(String(100), unique=True)


class Comment(UUIDPrimaryKeyMixin, CreatedAtMixin, ScratchBase):
    __tablename__ = "comments"

    article_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("articles.id"), index=True)


def ddl(element: object) -> str:
    return str(element.compile(dialect=postgresql.dialect()))  # type: ignore[attr-defined]


def test_base_metadata_uses_the_naming_convention() -> None:
    assert Base.metadata.naming_convention == NAMING_CONVENTION


def test_uuid_primary_key_column() -> None:
    table_ddl = ddl(CreateTable(Article.__table__))  # type: ignore[arg-type]

    assert "id UUID DEFAULT gen_random_uuid() NOT NULL" in table_ddl
    assert "CONSTRAINT pk_articles PRIMARY KEY (id)" in table_ddl


def test_uuid_is_generated_in_python_before_insert() -> None:
    default = Article.__table__.c.id.default

    first = default.arg(None)  # type: ignore[union-attr]
    second = default.arg(None)  # type: ignore[union-attr]

    assert isinstance(first, uuid.UUID)
    assert first != second


def test_timestamps_are_timezone_aware_with_database_defaults() -> None:
    table_ddl = ddl(CreateTable(Article.__table__))  # type: ignore[arg-type]

    assert "created_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL" in table_ddl
    assert "updated_at TIMESTAMP WITH TIME ZONE DEFAULT now() NOT NULL" in table_ddl
    assert Article.__table__.c.updated_at.onupdate is not None


def test_created_at_only_mixin_has_no_updated_at() -> None:
    assert "created_at" in Comment.__table__.c
    assert "updated_at" not in Comment.__table__.c


def test_constraint_and_index_names_follow_the_convention() -> None:
    articles_ddl = ddl(CreateTable(Article.__table__))  # type: ignore[arg-type]
    comments_ddl = ddl(CreateTable(Comment.__table__))  # type: ignore[arg-type]
    [index] = Comment.__table__.indexes

    assert "CONSTRAINT uq_articles_slug UNIQUE (slug)" in articles_ddl
    assert "CONSTRAINT fk_comments_article_id_articles FOREIGN KEY" in comments_ddl
    assert ddl(CreateIndex(index)).startswith("CREATE INDEX ix_comments_article_id ")
