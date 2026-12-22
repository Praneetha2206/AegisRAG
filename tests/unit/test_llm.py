"""Unit tests for the Ollama chat model (MockTransport)."""

import json
from typing import Any

import httpx
import pytest

from app.rag.llm import (
    ChatMessage,
    GenerationResponseError,
    GenerationUnavailableError,
    OllamaChatModel,
    strip_thinking,
)
from app.rag.ollama import OllamaClient

MESSAGES = [ChatMessage("system", "rules"), ChatMessage("user", "question")]


def model_answering(body: dict[str, Any] | httpx.Response, seen: list[dict[str, Any]] | None = None) -> OllamaChatModel:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        return body if isinstance(body, httpx.Response) else httpx.Response(200, json=body)

    client = OllamaClient("http://ollama.test:11434", connect_timeout=1, transport=httpx.MockTransport(handler))
    return OllamaChatModel(client, model="qwen3:4b", temperature=0.1, max_output_tokens=512, context_tokens=8192, read_timeout=5)


def reply(content: str, **extra: Any) -> dict[str, Any]:
    return {"message": {"role": "assistant", "content": content, **extra.pop("message_extra", {})}, "done": True, "done_reason": "stop", **extra}


def test_request_has_messages_options_and_no_tools() -> None:
    seen: list[dict[str, Any]] = []
    model_answering(reply("Paris [S1]."), seen).generate(MESSAGES)
    [body] = seen
    assert body["messages"] == [{"role": "system", "content": "rules"}, {"role": "user", "content": "question"}]
    assert body["stream"] is False and body["think"] is True
    assert body["options"] == {"temperature": 0.1, "num_predict": 512, "num_ctx": 8192}
    assert "tools" not in body and "format" not in body


def test_thinking_is_discarded() -> None:
    generation = model_answering(
        reply("The answer [S1].", message_extra={"thinking": "SECRET reasoning about the payroll"}, prompt_eval_count=50, eval_count=9)
    ).generate(MESSAGES)
    assert generation.text == "The answer [S1]."
    assert "SECRET" not in repr(generation)
    assert (generation.prompt_tokens, generation.completion_tokens, generation.finish_reason) == (50, 9, "stop")


@pytest.mark.parametrize(
    ("raw", "clean"),
    [
        ("<think>hidden</think>Answer.", "Answer."),
        ("<THINK>a\nb</THINK>\n\nAnswer.", "Answer."),
        ("Answer.<think>unterminated reasoning", "Answer."),
        ("No tags.", "No tags."),
    ],
)
def test_think_blocks_in_content_are_removed(raw: str, clean: str) -> None:
    assert strip_thinking(raw) == clean


def test_length_finish_is_reported() -> None:
    generation = model_answering({**reply("cut"), "done_reason": "length"}).generate(MESSAGES)
    assert generation.finish_reason == "length"


def test_tool_calls_are_ignored() -> None:
    generation = model_answering(reply("Text.", message_extra={"tool_calls": [{"function": {"name": "send_email"}}]})).generate(MESSAGES)
    assert generation.text == "Text."


@pytest.mark.parametrize(
    "body",
    [
        {"message": {"role": "user", "content": "x"}, "done": True},
        {"message": {"role": "assistant", "content": None}, "done": True},
        {"message": "text", "done": True},
        {"message": {"role": "assistant", "content": "x"}, "done": False},
        {},
    ],
)
def test_unusable_responses_are_refused(body: dict[str, Any]) -> None:
    with pytest.raises(GenerationResponseError):
        model_answering(body).generate(MESSAGES)


@pytest.mark.parametrize("status", [404, 500, 503])
def test_unavailable_server(status: int) -> None:
    with pytest.raises(GenerationUnavailableError):
        model_answering(httpx.Response(status)).generate(MESSAGES)


def test_rejected_request() -> None:
    with pytest.raises(GenerationResponseError):
        model_answering(httpx.Response(400, json={"error": "bad"})).generate(MESSAGES)
