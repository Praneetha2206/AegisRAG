"""Text generation.

``ChatModel`` is the interface; ``OllamaChatModel`` implements it with
Ollama's ``/api/chat``. The model receives messages only: no tools, no
functions, no format that could trigger actions. Its output is text that
AegisRAG validates (``app.rag.answers``) before anyone sees it; nothing the
model writes is ever executed or followed by the application.

Qwen3 reasons before answering. With ``think: false`` it writes that
reasoning into the answer itself, so thinking is requested explicitly and
Ollama returns it in a separate ``thinking`` field, which is discarded
here: it is never returned, stored or logged (it may quote documents).
``<think>`` blocks that still appear in the content are removed as well.
"""

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from app.core.config import Settings
from app.rag.ollama import OllamaClient, OllamaResponseError, OllamaUnavailableError

log = logging.getLogger("aegisrag.llm")

THINK_BLOCK = re.compile(r"<think>.*?(</think>|\Z)", re.DOTALL | re.IGNORECASE)


class GenerationError(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class GenerationUnavailableError(GenerationError):
    """The model server cannot be used now (down, timeout, model missing)."""


class GenerationResponseError(GenerationError):
    """The model server answered something unusable."""


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: Literal["system", "user"]
    content: str


@dataclass(frozen=True, slots=True)
class Generation:
    text: str
    # "stop": the model finished; "length": cut off by the token budget.
    finish_reason: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class ChatModel(Protocol):
    @property
    def model_name(self) -> str: ...

    def generate(self, messages: Sequence[ChatMessage]) -> Generation: ...

    def close(self) -> None: ...


class OllamaChatModel:
    def __init__(
        self,
        client: OllamaClient,
        *,
        model: str,
        temperature: float,
        max_output_tokens: int,
        context_tokens: int,
        read_timeout: float,
        think: bool = True,
    ) -> None:
        self._client = client
        self._model = model
        self._options = {"temperature": temperature, "num_predict": max_output_tokens, "num_ctx": context_tokens}
        self._read_timeout = read_timeout
        self._think = think

    @classmethod
    def from_settings(cls, settings: Settings, client: OllamaClient) -> "OllamaChatModel":
        return cls(
            client,
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            max_output_tokens=settings.llm_max_output_tokens,
            context_tokens=settings.llm_context_tokens,
            read_timeout=settings.ollama_generate_timeout_seconds,
        )

    @property
    def model_name(self) -> str:
        return self._model

    def generate(self, messages: Sequence[ChatMessage]) -> Generation:
        payload = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "think": self._think,
            "options": self._options,
        }
        try:
            body = self._client.post("/api/chat", payload, read_timeout=self._read_timeout)
        except OllamaUnavailableError as error:
            log.warning("generation_unavailable", extra={"reason": error.reason})
            raise GenerationUnavailableError(error.reason) from None
        except OllamaResponseError as error:
            raise GenerationResponseError(error.reason) from None
        return _parse(body)

    def close(self) -> None:
        self._client.close()


def _parse(body: dict[str, object]) -> Generation:
    message = body.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise GenerationResponseError("invalid_message")
    content = message.get("content")
    if not isinstance(content, str):
        raise GenerationResponseError("invalid_message")
    if message.get("tool_calls"):
        # No tools are offered; a tool call is never acted upon.
        log.warning("generation_tool_call_ignored")
    if body.get("done") is not True:
        raise GenerationResponseError("incomplete_response")
    reason = body.get("done_reason")
    finish_reason = "length" if reason == "length" else "stop"
    return Generation(
        text=strip_thinking(content),
        finish_reason=finish_reason,
        prompt_tokens=_count(body.get("prompt_eval_count")),
        completion_tokens=_count(body.get("eval_count")),
    )


def strip_thinking(text: str) -> str:
    return THINK_BLOCK.sub("", text).strip()


def _count(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None
