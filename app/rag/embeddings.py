"""Embedding generation.

``Embedder`` is the interface the rest of the application uses; it says
nothing about where vectors come from. ``OllamaEmbedder`` implements it with
Ollama's ``/api/embed`` endpoint. Another implementation (for example
Sentence Transformers in a Linux image) only has to provide the same
methods and a distinct ``model_id``.

Guarantees of every vector returned by ``OllamaEmbedder``:

* exactly ``dimensions`` finite numbers, never all zero;
* scaled to unit length, so cosine distance is meaningful and stable;
* one vector per input, in input order.

Anything else from the server is refused (``EmbeddingResponseError``)
rather than stored: a wrong vector in the index silently ruins retrieval.

Input is validated before it is sent: non-empty text no longer than
``max_input_chars``. Longer text is refused rather than truncated, and
Ollama is asked not to truncate either (``truncate: false``), so a vector
always represents its whole chunk.

``model_id`` identifies the embedding space: model name, dimensions and,
when configured, the model digest. It is recorded on every indexed document
and selects the vector collection, so vectors of two models are never
compared with each other. Nothing is loaded or contacted at construction;
the first call talks to Ollama.
"""

import hashlib
import logging
import math
import threading
import time
from collections.abc import Callable, Sequence
from typing import Protocol

from app.core.config import Settings
from app.rag.ollama import OllamaClient, OllamaResponseError, OllamaUnavailableError

log = logging.getLogger("aegisrag.embeddings")


class EmbeddingError(Exception):
    """Base class; ``reason`` is a fixed code, safe to log."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class EmbeddingUnavailableError(EmbeddingError):
    """Temporary: the embedding service could not be used. Retry later."""


class EmbeddingResponseError(EmbeddingError):
    """Permanent for this input: invalid input or an unusable response."""


class Embedder(Protocol):
    @property
    def model_id(self) -> str:
        """Identifier of the embedding space (stored with indexed documents)."""
        ...

    @property
    def dimensions(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Vectors for chunks to be indexed."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Vector for a search query."""
        ...

    def close(self) -> None: ...


def normalize(vector: Sequence[float], dimensions: int) -> list[float]:
    """Check one vector and scale it to unit length.

    Raises EmbeddingResponseError for a wrong length, a non-number, a
    non-finite value or an all-zero vector.
    """
    if len(vector) != dimensions:
        raise EmbeddingResponseError("wrong_dimensions")
    values: list[float] = []
    for value in vector:
        # bool is an int subclass; it is never a valid component.
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise EmbeddingResponseError("not_a_number")
        number = float(value)
        if not math.isfinite(number):
            raise EmbeddingResponseError("not_finite")
        values.append(number)
    length = math.sqrt(math.fsum(v * v for v in values))
    if length == 0 or not math.isfinite(length):
        raise EmbeddingResponseError("zero_vector")
    return [v / length for v in values]


class OllamaEmbedder:
    def __init__(
        self,
        client: OllamaClient,
        *,
        model: str,
        dimensions: int,
        document_prefix: str,
        query_prefix: str,
        batch_size: int,
        max_input_chars: int,
        max_retries: int,
        read_timeout: float,
        expected_digest: str | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = client
        self._model = model
        self._dimensions = dimensions
        self._document_prefix = document_prefix
        self._query_prefix = query_prefix
        self._batch_size = batch_size
        self._max_input_chars = max_input_chars
        self._max_retries = max_retries
        self._read_timeout = read_timeout
        self._expected_digest = expected_digest
        self._sleep = sleep
        self._digest_checked = expected_digest is None
        self._digest_lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Settings, client: OllamaClient) -> "OllamaEmbedder":
        return cls(
            client,
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            document_prefix=settings.embedding_document_prefix,
            query_prefix=settings.embedding_query_prefix,
            batch_size=settings.embedding_batch_size,
            max_input_chars=settings.embedding_max_input_chars,
            max_retries=settings.embedding_max_retries,
            read_timeout=settings.ollama_embed_timeout_seconds,
            expected_digest=settings.embedding_model_digest,
        )

    @property
    def model_id(self) -> str:
        digest = f"@{self._expected_digest}" if self._expected_digest else ""
        # The prefixes change the vectors, so they are part of the space.
        prefixes = f"{self._document_prefix}|{self._query_prefix}"
        return f"ollama/{self._model}{digest}/{self._dimensions}/{_short_hash(prefixes)}"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        for text in texts:
            self._check_input(text)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = [self._document_prefix + text for text in texts[start : start + self._batch_size]]
            vectors.extend(self._embed(batch))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        self._check_input(text)
        return self._embed([self._query_prefix + text])[0]

    def close(self) -> None:
        self._client.close()

    def _check_input(self, text: str) -> None:
        if not isinstance(text, str) or not text.strip():
            raise EmbeddingResponseError("empty_input")
        if len(text) > self._max_input_chars:
            raise EmbeddingResponseError("input_too_long")

    def _embed(self, batch: list[str]) -> list[list[float]]:
        self._verify_digest()
        payload = {"model": self._model, "input": batch, "truncate": False}
        body = self._with_retries(lambda: self._client.post("/api/embed", payload, read_timeout=self._read_timeout))
        embeddings = body.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(batch):
            raise EmbeddingResponseError("wrong_count")
        vectors = []
        for vector in embeddings:
            if not isinstance(vector, list):
                raise EmbeddingResponseError("not_a_vector")
            vectors.append(normalize(vector, self._dimensions))
        return vectors

    def _with_retries(self, request: Callable[[], dict[str, object]]) -> dict[str, object]:
        for attempt in range(self._max_retries + 1):
            try:
                return request()
            except OllamaUnavailableError as error:
                if attempt == self._max_retries or error.reason == "model_not_found":
                    log.warning("embedding_unavailable", extra={"reason": error.reason, "attempts": attempt + 1})
                    raise EmbeddingUnavailableError(error.reason) from None
                self._sleep(min(0.5 * 2**attempt, 8.0))
            except OllamaResponseError as error:
                raise EmbeddingResponseError(error.reason) from None
        raise AssertionError("unreachable")  # pragma: no cover

    def _verify_digest(self) -> None:
        """Refuse a different build of the model than the configured digest."""
        if self._digest_checked:
            return
        with self._digest_lock:
            if self._digest_checked:
                return
            body = self._with_retries(lambda: self._client.get("/api/tags", read_timeout=self._read_timeout))
            models = body.get("models")
            digest = None
            if isinstance(models, list):
                for entry in models:
                    if isinstance(entry, dict) and entry.get("name") in (self._model, f"{self._model}:latest"):
                        digest = entry.get("digest")
            if not isinstance(digest, str) or not digest.startswith(self._expected_digest or ""):
                log.error("embedding_model_digest_mismatch", extra={"model": self._model})
                raise EmbeddingUnavailableError("model_digest_mismatch")
            self._digest_checked = True


def _short_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:8]
