"""Minimal HTTP client for the Ollama API, shared by embeddings and generation.

Only what AegisRAG needs: ``POST`` JSON to an endpoint and map failures to
two error kinds that callers handle differently:

* ``OllamaUnavailableError``: the server cannot be reached, timed out,
  answered 5xx or 429, or does not have the model (404). Temporary from the
  application's point of view; worth retrying later.
* ``OllamaResponseError``: the server answered, but the request or the
  response is unusable (other 4xx, malformed JSON). Retrying the same
  request will not help.

Neither error carries the response body or the request: Ollama echoes
input in some error messages, and inputs are document text or questions.
Only the HTTP status and the endpoint are kept.
"""

import logging
from typing import Any

import httpx

log = logging.getLogger("aegisrag.ollama")


class OllamaError(Exception):
    """Base class. ``reason`` is a short fixed code, safe to log."""

    def __init__(self, reason: str, *, status_code: int | None = None) -> None:
        super().__init__(reason)
        self.reason = reason
        self.status_code = status_code


class OllamaUnavailableError(OllamaError):
    pass


class OllamaResponseError(OllamaError):
    pass


class OllamaClient:
    """One connection pool per process (``httpx.Client`` is thread-safe)."""

    def __init__(
        self,
        base_url: str,
        *,
        connect_timeout: float,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._connect_timeout = connect_timeout
        self._client = httpx.Client(
            base_url=base_url,
            transport=transport,
            # Never follow redirects: the configured URL is the only target.
            follow_redirects=False,
            # Ollama needs no proxy; ignoring HTTP(S)_PROXY keeps document
            # text from being sent through an unexpected intermediary.
            trust_env=False,
            headers={"Accept": "application/json"},
        )

    def post(self, path: str, payload: dict[str, Any], *, read_timeout: float) -> dict[str, Any]:
        timeout = httpx.Timeout(read_timeout, connect=self._connect_timeout)
        try:
            response = self._client.post(path, json=payload, timeout=timeout)
        except httpx.TimeoutException:
            raise OllamaUnavailableError("timeout") from None
        except httpx.TransportError:
            raise OllamaUnavailableError("connection_failed") from None
        return self._parse(path, response)

    def get(self, path: str, *, read_timeout: float) -> dict[str, Any]:
        timeout = httpx.Timeout(read_timeout, connect=self._connect_timeout)
        try:
            response = self._client.get(path, timeout=timeout)
        except httpx.TimeoutException:
            raise OllamaUnavailableError("timeout") from None
        except httpx.TransportError:
            raise OllamaUnavailableError("connection_failed") from None
        return self._parse(path, response)

    @staticmethod
    def _parse(path: str, response: httpx.Response) -> dict[str, Any]:
        status = response.status_code
        if status == 404:
            raise OllamaUnavailableError("model_not_found", status_code=status)
        if status == 429 or status >= 500:
            raise OllamaUnavailableError("server_error", status_code=status)
        if status != 200:
            log.warning("ollama_request_rejected", extra={"endpoint": path, "status_code": status})
            raise OllamaResponseError("request_rejected", status_code=status)
        try:
            body = response.json()
        except ValueError:
            raise OllamaResponseError("invalid_json", status_code=status) from None
        if not isinstance(body, dict):
            raise OllamaResponseError("invalid_json", status_code=status)
        return body

    def close(self) -> None:
        self._client.close()
