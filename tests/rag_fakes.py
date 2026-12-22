"""In-memory stand-ins for the embedding model, the vector store and the LLM.

They implement the same interfaces as the real clients, deterministically,
with hooks to inject failures and to tamper with stored data. Tests of the
real clients against real services live in tests/integration
(``chroma`` and ``ollama`` markers).
"""

import hashlib
import math
import re
import threading
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from app.rag.embeddings import EmbeddingUnavailableError, normalize
from app.rag.vector_store import VectorHit, VectorRecord, VectorStoreUnavailableError

WORD = re.compile(r"[a-z0-9]+")


class HashEmbedder:
    """Bag-of-words vectors: texts sharing words are close (cosine)."""

    def __init__(self, dimensions: int = 64, name: str = "hash") -> None:
        self._dimensions = dimensions
        self._name = name
        self.calls: list[list[str]] = []
        self.fail: Exception | None = None

    @property
    def model_id(self) -> str:
        return f"fake/{self._name}/{self._dimensions}"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self._dimensions
        for word in WORD.findall(text.lower()):
            digest = hashlib.sha256(word.encode()).digest()
            vector[digest[0] % self._dimensions] += 1.0 if digest[1] % 2 else -1.0
        if not any(vector):
            vector[0] = 1.0
        return normalize(vector, self._dimensions)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if self.fail is not None:
            raise self.fail
        self.calls.append(list(texts))
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        if self.fail is not None:
            raise self.fail
        self.calls.append([text])
        return self._vector(text)

    def close(self) -> None:
        pass


@dataclass
class QueryRecord:
    document_ids: list[str]
    n_results: int


@dataclass
class MemoryVectorStore:
    """Exact cosine search with Chroma's ``$in`` filter semantics."""

    model_id: str
    vectors: dict[str, tuple[list[float], dict[str, Any]]] = field(default_factory=dict)
    queries: list[QueryRecord] = field(default_factory=list)
    # operation name -> exception raised by that operation
    failures: dict[str, Exception] = field(default_factory=dict)
    # Simulates a store that accepts writes but loses them.
    drop_writes: bool = False
    # Replaces query results entirely (a compromised or buggy store).
    forced_hits: list[VectorHit] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def _maybe_fail(self, operation: str) -> None:
        if operation in self.failures:
            raise self.failures[operation]

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        self._maybe_fail("upsert")
        if self.drop_writes:
            return
        with self.lock:
            for record in records:
                self.vectors[str(record.chunk_id)] = (list(record.embedding), record.metadata())

    def delete_document(self, document_id: uuid.UUID) -> None:
        self._maybe_fail("delete_document")
        with self.lock:
            for vector_id in [v for v, (_, m) in self.vectors.items() if m.get("document_id") == str(document_id)]:
                del self.vectors[vector_id]

    def delete_vectors(self, vector_ids: Sequence[str]) -> None:
        self._maybe_fail("delete_vectors")
        with self.lock:
            for vector_id in vector_ids:
                self.vectors.pop(vector_id, None)

    def query(self, embedding: Sequence[float], document_ids: Sequence[uuid.UUID], n_results: int) -> list[VectorHit]:
        self._maybe_fail("query")
        allowed = [str(d) for d in dict.fromkeys(document_ids)]
        self.queries.append(QueryRecord(allowed, n_results))
        if self.forced_hits is not None:
            return list(self.forced_hits)
        if not allowed:
            return []
        with self.lock:
            hits = [
                VectorHit(vector_id, 1.0 - sum(a * b for a, b in zip(vector, embedding)), dict(metadata))
                for vector_id, (vector, metadata) in self.vectors.items()
                if metadata.get("document_id") in allowed
            ]
        hits.sort(key=lambda hit: hit.distance)
        return hits[:n_results]

    def vector_ids_of(self, document_id: uuid.UUID) -> set[str]:
        self._maybe_fail("vector_ids_of")
        with self.lock:
            return {v for v, (_, m) in self.vectors.items() if m.get("document_id") == str(document_id)}

    def iter_vector_ids(self) -> list[tuple[str, dict[str, Any]]]:
        self._maybe_fail("iter_vector_ids")
        with self.lock:
            return [(v, dict(m)) for v, (_, m) in self.vectors.items()]

    def check(self) -> None:
        self._maybe_fail("check")

    def close(self) -> None:
        pass

    # --- Tampering helpers (tests only) ---------------------------------------------------------

    def set_metadata(self, vector_id: str, **changes: Any) -> None:
        vector, metadata = self.vectors[vector_id]
        self.vectors[vector_id] = (vector, {**metadata, **changes})

    def copy_vector(self, source_id: str, new_id: str, **metadata: Any) -> None:
        vector, original = self.vectors[source_id]
        self.vectors[new_id] = (list(vector), {**original, **metadata})


def unavailable_embedder(reason: str = "connection_failed") -> EmbeddingUnavailableError:
    return EmbeddingUnavailableError(reason)


def unavailable_store(reason: str = "connection_failed") -> VectorStoreUnavailableError:
    return VectorStoreUnavailableError(reason)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


Responder = Callable[[list[dict[str, str]]], str]


class RecordingChatModel:
    """Records every prompt; answers with ``responder(messages)``.

    The default responder cites the first source label it finds, so tests
    can assert on citations without a real model.
    """

    def __init__(self, responder: Callable[[Sequence[Any]], str] | None = None, *, finish_reason: str = "stop") -> None:
        self.prompts: list[list[Any]] = []
        self.responder = responder or cite_first_source
        self.finish_reason = finish_reason
        self.fail: Exception | None = None
        self.before_generate: Callable[[], None] | None = None

    @property
    def model_name(self) -> str:
        return "fake-llm"

    def generate(self, messages: Sequence[Any]) -> Any:
        from app.rag.llm import Generation

        if self.before_generate is not None:
            self.before_generate()
        self.prompts.append(list(messages))
        if self.fail is not None:
            raise self.fail
        return Generation(self.responder(messages), self.finish_reason, 100, 20)

    def all_prompt_text(self) -> str:
        return "\n".join(message.content for prompt in self.prompts for message in prompt)

    def close(self) -> None:
        pass


SOURCE_LABEL = re.compile(r'id="(S\d+)"')


def cite_first_source(messages: Sequence[Any]) -> str:
    labels = SOURCE_LABEL.findall(messages[-1].content)
    return f"According to the documents, this is the answer [{labels[0]}]." if labels else "No sources."
