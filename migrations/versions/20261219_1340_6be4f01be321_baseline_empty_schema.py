"""baseline: empty schema

The root of the migration history. It creates no tables: no domain models
exist yet (users, roles, documents and audit events arrive in later
milestones, each with its own migration). Applying it records the database
as managed by Alembic, so every later migration has a fixed starting point.

Revision ID: 6be4f01be321
Revises:
Create Date: 2026-12-19 13:40:58.483831
"""

from collections.abc import Sequence

revision: str = "6be4f01be321"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
