"""Schemas for search and question answering.

Requests are strict (unknown fields refused). Lengths here are outer limits;
the configured limits (for example ``question_max_chars``) are enforced by
the services. Responses contain only chunks and citations the caller is
authorised to read.
"""

import uuid
from typing import Annotated, Literal

from pydantic import BaseModel, Field, StringConstraints

from app.schemas.auth import StrictRequest

QueryText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=10_000)]
DocumentFilter = Annotated[list[uuid.UUID], Field(min_length=1, max_length=100)]
TopK = Annotated[int, Field(ge=1, le=50)]
AnswerStatusName = Literal["answered", "no_context", "insufficient_context", "uncertain", "refused"]


class SearchRequest(StrictRequest):
    query: QueryText
    top_k: TopK | None = None
    # Search only these documents (those the caller cannot read are ignored).
    document_ids: DocumentFilter | None = None


class SearchHit(BaseModel):
    document_id: uuid.UUID
    document_title: str
    chunk_id: uuid.UUID
    chunk_index: int
    page_start: int | None
    page_end: int | None
    # Cosine similarity, 1 = identical direction.
    score: float
    text: str


class SearchResponse(BaseModel):
    results: list[SearchHit]


class QueryRequest(StrictRequest):
    question: QueryText
    top_k: TopK | None = None
    document_ids: DocumentFilter | None = None


class CitationResponse(BaseModel):
    # The label used in the answer text, for example "S1" in "[S1]".
    label: str
    document_id: uuid.UUID
    document_title: str
    chunk_id: uuid.UUID
    chunk_index: int
    page_start: int | None
    page_end: int | None


class QueryResponse(BaseModel):
    status: AnswerStatusName
    answer: str
    citations: list[CitationResponse]
    # True when the answer was cut off (length limit).
    incomplete: bool
    model: str | None
    sources_considered: int
    # Retrieved excerpts left out because they looked like prompt injection.
    sources_excluded: int
