"""rag indexing and query permission

* ``document_sources.embedding_model`` and ``indexed_at``: the embedding
  space a ready document's vectors belong to. A CHECK keeps them set
  together and only on ready documents.
* Three new processing error codes for indexing: ``embedding_unavailable``,
  ``embedding_failed`` and ``index_unavailable``.
* The ``documents:query`` permission (search and questions over readable
  documents), granted to the system roles ``admin`` and ``user``. Custom
  roles do not receive it automatically.

Data: documents that were ``ready`` before were chunked but never indexed.
They are set back to ``pending`` (and their chunks removed), so a worker
processes and indexes them; nothing else changes. Downgrade keeps indexed
documents ready, maps the new error codes to ``internal_error`` and removes
the permission and its grants.

Revision ID: 9c41d7e2a5b8
Revises: 56ef351d0fbe
Create Date: 2026-12-22 16:00:00
"""

import uuid
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op


revision: str = '9c41d7e2a5b8'
down_revision: str | Sequence[str] | None = '56ef351d0fbe'
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

OLD_ERROR_CODES = (
    'content_missing', 'corrupted', 'encrypted', 'no_text', 'too_many_pages',
    'text_too_long', 'resource_limit', 'invalid_encoding', 'internal_error',
)
NEW_ERROR_CODES = OLD_ERROR_CODES + ('embedding_unavailable', 'embedding_failed', 'index_unavailable')

QUERY_PERMISSION = "documents:query"
QUERY_DESCRIPTION = "Search and ask questions across the documents one may read (never others)."
GRANTED_TO = ("admin", "user")


def _error_code_check(codes: tuple[str, ...]) -> None:
    op.drop_constraint(op.f('ck_document_sources_ingestion_error_code'), 'document_sources', type_='check')
    values = ", ".join(f"'{code}'" for code in codes)
    op.create_check_constraint(
        op.f('ck_document_sources_ingestion_error_code'), 'document_sources', f"error_code IN ({values})"
    )


def upgrade() -> None:
    op.add_column('document_sources', sa.Column('embedding_model', sa.String(length=200), nullable=True))
    op.add_column('document_sources', sa.Column('indexed_at', sa.DateTime(timezone=True), nullable=True))
    op.create_check_constraint(
        op.f('ck_document_sources_indexed_only_when_ready'),
        'document_sources',
        "(embedding_model IS NULL) = (indexed_at IS NULL) AND (embedding_model IS NULL OR status = 'ready')",
    )
    _error_code_check(NEW_ERROR_CODES)

    # Previously ready documents are not indexed: process them again.
    op.execute(
        "DELETE FROM document_chunks WHERE document_id IN "
        "(SELECT document_id FROM document_sources WHERE status = 'ready')"
    )
    op.execute("UPDATE document_sources SET status = 'pending', updated_at = now() WHERE status = 'ready'")

    permission_id = uuid.uuid4()
    permissions = sa.table("permissions", sa.column("id", sa.Uuid), sa.column("code"), sa.column("description"))
    op.bulk_insert(permissions, [{"id": permission_id, "code": QUERY_PERMISSION, "description": QUERY_DESCRIPTION}])
    op.execute(
        sa.text(
            "INSERT INTO role_permissions (role_id, permission_id) "
            "SELECT id, :permission_id FROM roles WHERE name IN :names AND is_system"
        ).bindparams(sa.bindparam("names", expanding=True), permission_id=permission_id, names=list(GRANTED_TO))
    )


def downgrade() -> None:
    op.execute(
        sa.text(
            "DELETE FROM role_permissions WHERE permission_id IN (SELECT id FROM permissions WHERE code = :code)"
        ).bindparams(code=QUERY_PERMISSION)
    )
    op.execute(sa.text("DELETE FROM permissions WHERE code = :code").bindparams(code=QUERY_PERMISSION))

    values = ", ".join(f"'{code}'" for code in OLD_ERROR_CODES)
    op.execute(f"UPDATE document_sources SET error_code = 'internal_error' WHERE error_code NOT IN ({values})")
    _error_code_check(OLD_ERROR_CODES)
    op.drop_constraint(op.f('ck_document_sources_indexed_only_when_ready'), 'document_sources', type_='check')
    op.drop_column('document_sources', 'indexed_at')
    op.drop_column('document_sources', 'embedding_model')
