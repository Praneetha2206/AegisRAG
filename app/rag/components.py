"""Builds the RAG components from settings, once per process.

Nothing here connects to anything: HTTP clients connect on first use, the
vector collection is created on the first write or search, and no model is
loaded until the first embedding or generation. The readiness checks only
ask each server whether it answers (Chroma's heartbeat, Ollama's version);
they never load a model.
"""

import asyncio
from dataclasses import dataclass

from app.core.config import Settings
from app.rag.embeddings import OllamaEmbedder
from app.rag.indexing import Indexer
from app.rag.llm import OllamaChatModel
from app.rag.ollama import OllamaClient
from app.rag.vector_store import ChromaVectorStore
from app.services.answering import AnswerService
from app.services.retrieval import RetrievalService

READINESS_TIMEOUT_SECONDS = 2.0


@dataclass
class RagComponents:
    ollama: OllamaClient
    embedder: OllamaEmbedder
    store: ChromaVectorStore
    indexer: Indexer
    retrieval: RetrievalService
    answering: AnswerService

    @classmethod
    def from_settings(cls, settings: Settings) -> "RagComponents":
        if settings.ollama_base_url is None or settings.chroma_url is None:
            raise ValueError("RAG needs ollama_base_url and chroma_url")
        ollama = OllamaClient(settings.ollama_base_url, connect_timeout=settings.ollama_connect_timeout_seconds)
        embedder = OllamaEmbedder.from_settings(settings, ollama)
        store = ChromaVectorStore.from_settings(settings, model_id=embedder.model_id)
        retrieval = RetrievalService(embedder, store, settings)
        model = OllamaChatModel.from_settings(settings, ollama)
        return cls(
            ollama=ollama,
            embedder=embedder,
            store=store,
            indexer=Indexer(embedder, store),
            retrieval=retrieval,
            answering=AnswerService(retrieval, model, settings),
        )

    async def check_chroma(self) -> None:
        await asyncio.to_thread(self.store.check)

    async def check_ollama(self) -> None:
        await asyncio.to_thread(self.ollama.get, "/api/version", read_timeout=READINESS_TIMEOUT_SECONDS)

    def close(self) -> None:
        self.store.close()
        self.ollama.close()
