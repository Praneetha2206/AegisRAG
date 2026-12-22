"""Question answering over the documents a user may read.

``AnswerService.answer``:

1. ``RetrievalService.retrieve``: candidates, access-checked (see there).
2. Injection screening (``app.security.prompt_injection``) of every
   retrieved chunk and its title. With the default ``exclude`` policy a
   flagged chunk is left out; with ``annotate`` it stays, marked. Every
   detection is a security event. A flagged question is logged, not
   refused: the user can only steer the model over documents they may
   read anyway.
3. Nothing left: ``no_context``, without calling the model.
4. Wait for a generation slot (``llm_max_concurrency`` per process); a
   request that waits longer than ``llm_queue_timeout_seconds`` gets 503.
5. Inside the slot, immediately before the model is called:
   ``RetrievalService.revalidate`` reloads the user and re-checks every
   chunk. Only its ``AuthorizedContext`` can be turned into a prompt.
6. Generate, then validate the output (``app.rag.answers``). Citations are
   built by the server from the prompt's own label map.

Nothing here logs questions, document text, prompts or answers: only
counts, statuses, IDs and durations.
"""

import dataclasses
import logging
import threading
import time
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from app.core.config import InjectionPolicy, Settings
from app.db.session import Database
from app.rag.answers import AnswerStatus, validate
from app.rag.llm import ChatModel, GenerationError, GenerationUnavailableError
from app.rag.prompting import build_prompt
from app.security.principal import Principal
from app.security.prompt_injection import screen
from app.services.exceptions import ServiceUnavailableError
from app.services.retrieval import PrincipalLoader, RetrievalService

security_log = logging.getLogger("aegisrag.security")
answer_log = logging.getLogger("aegisrag.answers")

NO_CONTEXT_TEXT = "No documents you have access to contain information relevant to this question."


class GenerationBusyError(ServiceUnavailableError):
    code = "generation_busy"

    def __init__(self) -> None:
        super().__init__("The answer service is busy; please try again shortly.")


class AnswerUnavailableError(ServiceUnavailableError):
    code = "generation_unavailable"

    def __init__(self) -> None:
        super().__init__("The language model is temporarily unavailable.")


@dataclass(frozen=True, slots=True)
class Citation:
    label: str
    document_id: uuid.UUID
    document_title: str
    chunk_id: uuid.UUID
    chunk_index: int
    page_start: int | None
    page_end: int | None


@dataclass(frozen=True, slots=True)
class AnswerResult:
    status: AnswerStatus
    answer: str
    citations: tuple[Citation, ...]
    model: str | None
    sources_considered: int
    sources_excluded: int
    incomplete: bool = False


class AnswerService:
    def __init__(self, retrieval: RetrievalService, model: ChatModel, settings: Settings) -> None:
        self.retrieval = retrieval
        self.model = model
        self.policy = settings.injection_policy
        self.max_context_chars = settings.llm_max_context_chars
        self.max_answer_chars = settings.answer_max_chars
        self.queue_timeout = settings.llm_queue_timeout_seconds
        self._slots = threading.BoundedSemaphore(settings.llm_max_concurrency)

    def answer(
        self,
        database: Database,
        principal: Principal,
        load_principal: PrincipalLoader,
        question: str,
        *,
        top_k: int | None = None,
        document_ids: Sequence[uuid.UUID] | None = None,
    ) -> AnswerResult:
        started = time.perf_counter()
        result = self.retrieval.retrieve(database, principal, question, top_k=top_k, document_ids=document_ids)

        question_signals = screen(question).signals
        if question_signals:
            security_log.warning(
                "prompt_injection_detected",
                extra={"actor_id": str(principal.user_id), "source": "question", "signals": list(question_signals)},
            )
        kept, suspicious, excluded = [], set(), 0
        for chunk in result.chunks:
            signals = screen(chunk.text).signals + screen(chunk.document_title).signals
            if signals:
                security_log.warning(
                    "prompt_injection_detected",
                    extra={
                        "actor_id": str(principal.user_id),
                        "source": "document",
                        "document_id": str(chunk.document_id),
                        "chunk_id": str(chunk.chunk_id),
                        "signals": sorted(set(signals)),
                        "action": self.policy.value,
                    },
                )
                if self.policy is InjectionPolicy.EXCLUDE:
                    excluded += 1
                    continue
                suspicious.add(chunk.chunk_id)
            kept.append(chunk)

        if not kept:
            return self._no_context(principal, len(result.chunks), excluded, started)

        if not self._slots.acquire(timeout=self.queue_timeout):
            answer_log.warning("generation_busy", extra={"actor_id": str(principal.user_id)})
            raise GenerationBusyError()
        try:
            context = self.retrieval.revalidate(
                database, load_principal, dataclasses.replace(result, chunks=tuple(kept))
            )
            if not context.chunks:
                return self._no_context(principal, len(result.chunks), excluded, started)
            prompt = build_prompt(
                context, question, max_context_chars=self.max_context_chars, suspicious=frozenset(suspicious)
            )
            generation_started = time.perf_counter()
            try:
                generation = self.model.generate(prompt.messages)
            except GenerationUnavailableError:
                raise AnswerUnavailableError() from None
            except GenerationError as error:
                answer_log.error("generation_failed", extra={"reason": error.reason})
                raise AnswerUnavailableError() from None
            generation_ms = round((time.perf_counter() - generation_started) * 1000)
        finally:
            self._slots.release()

        validated = validate(generation, prompt, max_chars=self.max_answer_chars)
        citations = tuple(
            Citation(
                label=source.label,
                document_id=source.chunk.document_id,
                document_title=source.chunk.document_title,
                chunk_id=source.chunk.chunk_id,
                chunk_index=source.chunk.chunk_index,
                page_start=source.chunk.page_start,
                page_end=source.chunk.page_end,
            )
            for label in validated.cited_labels
            if (source := prompt.source(label)) is not None
        )
        answer_log.info(
            "answer_generated",
            extra={
                "actor_id": str(principal.user_id),
                "status": validated.status.value,
                "sources_in_prompt": len(prompt.sources),
                "citations": len(citations),
                "invalid_citations": validated.invalid_citations,
                "removed_links": validated.removed_links,
                "sources_excluded": excluded,
                "incomplete": validated.incomplete,
                "prompt_tokens": generation.prompt_tokens,
                "completion_tokens": generation.completion_tokens,
                "generation_ms": generation_ms,
                "duration_ms": round((time.perf_counter() - started) * 1000),
            },
        )
        return AnswerResult(
            status=validated.status,
            answer=validated.text,
            citations=citations,
            model=self.model.model_name,
            sources_considered=len(result.chunks),
            sources_excluded=excluded,
            incomplete=validated.incomplete,
        )

    def _no_context(self, principal: Principal, considered: int, excluded: int, started: float) -> AnswerResult:
        answer_log.info(
            "answer_generated",
            extra={
                "actor_id": str(principal.user_id),
                "status": AnswerStatus.NO_CONTEXT.value,
                "sources_excluded": excluded,
                "duration_ms": round((time.perf_counter() - started) * 1000),
            },
        )
        return AnswerResult(AnswerStatus.NO_CONTEXT, NO_CONTEXT_TEXT, (), None, considered, excluded)
