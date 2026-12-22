"""Secure retrieval: which chunk texts may enter an LLM prompt.

The invariant this module exists for: **a chunk of a document the user may
not read never reaches the generation layer.** It does not rely on the
vector store for that; the store only proposes candidates.

``retrieve`` (one request):

1. The caller needs ``documents:query`` (checked again here, not only in
   the endpoint).
2. PostgreSQL: the documents the user may read (``accessible_document_ids``
   at ``read``), that are ready and indexed with the current embedding
   model, optionally narrowed to the documents the request names. None
   left: nothing is searched at all.
3. The question is embedded and the vector store is searched **only among
   those document IDs**. This narrows the search; it is not an access
   check.
4. Every hit is treated as untrusted: its vector ID must be a UUID, its
   distance finite and within ``retrieval_max_distance``.
5. Hits are resolved in PostgreSQL by chunk ID: the chunk must exist and
   belong to a ready document of the current model, its document ID is
   taken from PostgreSQL (the store's metadata is only compared with it),
   and its content hash must match what the store recorded. Anything else
   is discarded (stale or tampered index data).
6. ``authorized_subset`` re-checks every remaining document for the user,
   in the same transaction as step 5. Unauthorised candidates are discarded
   and logged as a security event.

``revalidate`` (immediately before generation):

7. The principal is loaded again from PostgreSQL (account active, token not
   revoked, current roles and permissions, ``documents:query`` still held),
   and every chunk is resolved and access-checked again. Only what passes
   becomes an ``AuthorizedContext``, the only type the generation layer
   accepts. Access revoked during the embedding call or while the request
   waited for a free model slot therefore still takes effect.

``documents:manage_any`` never adds anything here: access comes only from
ownership, grants and ``documents:read_any`` (see document_access).
"""

import logging
import math
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.db.models import Document, DocumentChunk, DocumentSource, IngestionStatus
from app.db.session import Database
from app.rag.embeddings import Embedder, EmbeddingResponseError, EmbeddingUnavailableError
from app.rag.vector_store import VectorHit, VectorStore, VectorStoreError
from app.security.permissions import AccessLevel, Permission
from app.security.principal import Principal
from app.services.document_access import accessible_document_ids, authorized_subset
from app.services.exceptions import InvalidRequestError, PermissionDeniedError, ServiceUnavailableError

security_log = logging.getLogger("aegisrag.security")
retrieval_log = logging.getLogger("aegisrag.retrieval")

# Requests may name at most this many documents to search in.
MAX_REQUESTED_DOCUMENTS = 100

PrincipalLoader = Callable[[Session], Principal | None]


class SearchUnavailableError(ServiceUnavailableError):
    code = "search_unavailable"

    def __init__(self) -> None:
        super().__init__("Search is temporarily unavailable.")


class QueryNotAllowedError(PermissionDeniedError):
    code = "query_not_allowed"

    def __init__(self) -> None:
        super().__init__("You do not have permission to search documents.")


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """A chunk whose text and document come from PostgreSQL."""

    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_title: str
    chunk_index: int
    page_start: int | None
    page_end: int | None
    content_sha256: str
    text: str
    distance: float


@dataclass(frozen=True, slots=True)
class RetrievalStats:
    searched_documents: int = 0
    candidates: int = 0
    discarded_invalid: int = 0
    discarded_distance: int = 0
    discarded_stale: int = 0
    discarded_unauthorized: int = 0


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    user_id: uuid.UUID
    chunks: tuple[RetrievedChunk, ...]
    stats: RetrievalStats = field(default_factory=RetrievalStats)


_SEAL = object()


class AuthorizedContext:
    """Chunks re-checked for one user immediately before generation.

    Only ``RetrievalService.revalidate`` creates these; the generation
    layer accepts nothing else, so a code path that skips the final check
    does not type-check and fails at run time.
    """

    __slots__ = ("user_id", "chunks")

    def __init__(self, seal: object, user_id: uuid.UUID, chunks: tuple[RetrievedChunk, ...]) -> None:
        if seal is not _SEAL:
            raise TypeError("AuthorizedContext is created by RetrievalService.revalidate only")
        self.user_id = user_id
        self.chunks = chunks


class RetrievalService:
    def __init__(self, embedder: Embedder, store: VectorStore, settings: Settings) -> None:
        if embedder.model_id != store.model_id:
            raise ValueError("the vector store belongs to another embedding model")
        self.embedder = embedder
        self.store = store
        self.default_top_k = settings.retrieval_top_k
        self.max_top_k = settings.retrieval_max_top_k
        self.candidate_multiplier = settings.retrieval_candidate_multiplier
        self.max_distance = settings.retrieval_max_distance
        self.max_query_chars = settings.question_max_chars

    @property
    def model_id(self) -> str:
        return self.embedder.model_id

    # --- Retrieval ----------------------------------------------------------------------------

    def retrieve(
        self,
        database: Database,
        principal: Principal,
        query: str,
        *,
        top_k: int | None = None,
        document_ids: Sequence[uuid.UUID] | None = None,
    ) -> RetrievalResult:
        if not principal.has(Permission.DOCUMENTS_QUERY):
            raise QueryNotAllowedError()
        query = self._check_query(query)
        top_k = self._check_top_k(top_k)
        requested = self._check_requested(document_ids)

        with database.session() as session, session.begin():
            searchable = self._searchable_documents(session, principal, requested)
        if not searchable:
            return RetrievalResult(principal.user_id, ())

        try:
            vector = self.embedder.embed_query(query)
            hits = self.store.query(vector, searchable, top_k * self.candidate_multiplier)
        except (EmbeddingUnavailableError, VectorStoreError) as error:
            retrieval_log.warning("retrieval_unavailable", extra={"reason": getattr(error, "reason", "")})
            raise SearchUnavailableError() from None
        except EmbeddingResponseError as error:
            retrieval_log.warning("retrieval_embedding_refused", extra={"reason": error.reason})
            raise InvalidRequestError("The question could not be processed.", code="invalid_query") from None

        candidates, invalid, too_far = self._screen_hits(hits)
        with database.session() as session, session.begin():
            resolved, stale = self._resolve(session, candidates)
            allowed = authorized_subset(session, principal, {chunk.document_id for chunk in resolved})
        authorized = [chunk for chunk in resolved if chunk.document_id in allowed]
        unauthorized = len(resolved) - len(authorized)
        if unauthorized:
            security_log.warning(
                "retrieval_candidate_unauthorized",
                extra={"actor_id": str(principal.user_id), "discarded": unauthorized},
            )
        authorized.sort(key=lambda chunk: chunk.distance)
        stats = RetrievalStats(
            searched_documents=len(searchable),
            candidates=len(hits),
            discarded_invalid=invalid,
            discarded_distance=too_far,
            discarded_stale=stale,
            discarded_unauthorized=unauthorized,
        )
        retrieval_log.info(
            "retrieval_completed",
            extra={"actor_id": str(principal.user_id), "returned": min(len(authorized), top_k), **_stats_fields(stats)},
        )
        return RetrievalResult(principal.user_id, tuple(authorized[:top_k]), stats)

    def revalidate(
        self, database: Database, load_principal: PrincipalLoader, result: RetrievalResult
    ) -> AuthorizedContext:
        """The final check before generation; see the module docstring."""
        with database.session() as session:
            principal = load_principal(session)
        if principal is None or principal.user_id != result.user_id:
            security_log.warning("generation_context_refused", extra={"reason": "principal_invalid"})
            raise PermissionDeniedError("Your session is no longer valid.", code="invalid_session")
        if not principal.has(Permission.DOCUMENTS_QUERY):
            raise QueryNotAllowedError()
        if not result.chunks:
            return AuthorizedContext(_SEAL, principal.user_id, ())

        by_id = {chunk.chunk_id: chunk for chunk in result.chunks}
        with database.session() as session, session.begin():
            current = {
                chunk_id: (document_id, sha256)
                for chunk_id, document_id, sha256 in session.execute(
                    select(DocumentChunk.id, DocumentChunk.document_id, DocumentChunk.content_sha256)
                    .join(DocumentSource, DocumentSource.document_id == DocumentChunk.document_id)
                    .where(
                        DocumentChunk.id.in_(sorted(by_id)),
                        DocumentSource.status == IngestionStatus.READY,
                        DocumentSource.embedding_model == self.model_id,
                    )
                )
            }
            allowed = authorized_subset(session, principal, {document_id for document_id, _ in current.values()})
        kept = tuple(
            chunk
            for chunk in result.chunks
            if current.get(chunk.chunk_id) == (chunk.document_id, chunk.content_sha256)
            and chunk.document_id in allowed
        )
        if len(kept) != len(result.chunks):
            security_log.warning(
                "generation_context_reduced",
                extra={"actor_id": str(principal.user_id), "removed": len(result.chunks) - len(kept)},
            )
        return AuthorizedContext(_SEAL, principal.user_id, kept)

    # --- Steps -----------------------------------------------------------------------------------

    def _check_query(self, query: str) -> str:
        if not isinstance(query, str):
            raise InvalidRequestError("The question must be text.", code="invalid_query")
        query = query.strip()
        if not query:
            raise InvalidRequestError("The question cannot be empty.", code="invalid_query")
        if len(query) > self.max_query_chars:
            raise InvalidRequestError("The question is too long.", code="invalid_query")
        return query

    def _check_top_k(self, top_k: int | None) -> int:
        if top_k is None:
            return self.default_top_k
        if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= self.max_top_k:
            raise InvalidRequestError(f"top_k must be between 1 and {self.max_top_k}.", code="invalid_top_k")
        return top_k

    @staticmethod
    def _check_requested(document_ids: Sequence[uuid.UUID] | None) -> list[uuid.UUID] | None:
        if document_ids is None:
            return None
        unique = list(dict.fromkeys(document_ids))
        if not unique or len(unique) > MAX_REQUESTED_DOCUMENTS:
            raise InvalidRequestError(
                f"Name between 1 and {MAX_REQUESTED_DOCUMENTS} documents.", code="invalid_document_filter"
            )
        return unique

    def _searchable_documents(
        self, session: Session, principal: Principal, requested: list[uuid.UUID] | None
    ) -> list[uuid.UUID]:
        readable = accessible_document_ids(principal, AccessLevel.READ).subquery()
        query = select(DocumentSource.document_id).where(
            DocumentSource.document_id.in_(select(readable.c[0])),
            DocumentSource.status == IngestionStatus.READY,
            DocumentSource.embedding_model == self.model_id,
        )
        if requested is not None:
            # Documents the user cannot read are silently not searched, as
            # if they did not exist: the response cannot be used to probe IDs.
            query = query.where(DocumentSource.document_id.in_(requested))
        return list(session.scalars(query.order_by(DocumentSource.document_id)))

    def _screen_hits(self, hits: Sequence[VectorHit]) -> tuple[dict[uuid.UUID, VectorHit], int, int]:
        candidates: dict[uuid.UUID, VectorHit] = {}
        invalid = too_far = 0
        for hit in hits:
            try:
                chunk_id = uuid.UUID(hit.vector_id)
            except (ValueError, AttributeError, TypeError):
                invalid += 1
                continue
            if not math.isfinite(hit.distance) or hit.distance < 0:
                invalid += 1
            elif hit.distance > self.max_distance:
                too_far += 1
            elif chunk_id not in candidates:
                candidates[chunk_id] = hit
        return candidates, invalid, too_far

    def _resolve(self, session: Session, candidates: dict[uuid.UUID, VectorHit]) -> tuple[list[RetrievedChunk], int]:
        if not candidates:
            return [], 0
        rows = session.execute(
            select(DocumentChunk, Document.title)
            .join(DocumentSource, DocumentSource.document_id == DocumentChunk.document_id)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(
                DocumentChunk.id.in_(sorted(candidates)),
                DocumentSource.status == IngestionStatus.READY,
                DocumentSource.embedding_model == self.model_id,
            )
        ).all()
        resolved: list[RetrievedChunk] = []
        for chunk, title in rows:
            hit = candidates[chunk.id]
            claimed = hit.metadata.get("document_id")
            if claimed != str(chunk.document_id) or hit.metadata.get("content_sha256") != chunk.content_sha256:
                security_log.warning(
                    "vector_metadata_mismatch",
                    extra={"chunk_id": str(chunk.id), "document_id": str(chunk.document_id)},
                )
                continue
            resolved.append(
                RetrievedChunk(
                    chunk_id=chunk.id,
                    document_id=chunk.document_id,
                    document_title=title,
                    chunk_index=chunk.chunk_index,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    content_sha256=chunk.content_sha256,
                    text=chunk.text,
                    distance=hit.distance,
                )
            )
        return resolved, len(candidates) - len(resolved)


def _stats_fields(stats: RetrievalStats) -> dict[str, int]:
    return {
        "searched_documents": stats.searched_documents,
        "candidates": stats.candidates,
        "discarded_invalid": stats.discarded_invalid,
        "discarded_distance": stats.discarded_distance,
        "discarded_stale": stats.discarded_stale,
        "discarded_unauthorized": stats.discarded_unauthorized,
    }
