"""Dependencies for the RAG endpoints: the services, or 503 when the
embedding model and vector store are not configured."""

from typing import Annotated

from fastapi import Depends, Request

from app.core.errors import ApiError
from app.services.answering import AnswerService
from app.services.retrieval import RetrievalService


def _unavailable() -> ApiError:
    return ApiError(503, "Search and question answering are not configured.", code="rag_unavailable")


def get_retrieval_service(request: Request) -> RetrievalService:
    rag = request.app.state.rag
    if rag is None:
        raise _unavailable()
    return rag.retrieval


def get_answer_service(request: Request) -> AnswerService:
    rag = request.app.state.rag
    if rag is None:
        raise _unavailable()
    return rag.answering


Retrieval = Annotated[RetrievalService, Depends(get_retrieval_service)]
Answering = Annotated[AnswerService, Depends(get_answer_service)]
