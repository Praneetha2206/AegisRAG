"""ORM models.

Import every model module here, so that importing ``app.db.models``
registers all tables on ``Base.metadata``. Alembic relies on this to
autogenerate migrations.

No domain models exist yet. Planned, each in its own module and milestone:
users, roles, documents, document permissions, document chunks and audit
events. PostgreSQL is the authoritative source for users, document
ownership and access control; ChromaDB will only hold embeddings and must
never be used to make permission decisions.
"""

from app.db.base import Base

__all__ = ["Base"]
