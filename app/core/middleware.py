"""HTTP middleware: request IDs and request logging.

This is a pure ASGI middleware rather than ``BaseHTTPMiddleware``, which
avoids known problems with streaming responses and context variables.
"""

import logging
import re
import time
import uuid

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.logging import request_id_context

REQUEST_ID_HEADER = "X-Request-ID"

# Accept a client-supplied request ID only if it is short and contains no
# characters that could forge log lines or inject headers.
_VALID_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")

logger = logging.getLogger("aegisrag.request")


def resolve_request_id(incoming: str | None) -> str:
    """Reuse a valid incoming request ID, otherwise generate a new one."""
    if incoming is not None and _VALID_REQUEST_ID.fullmatch(incoming):
        return incoming
    return uuid.uuid4().hex


class RequestContextMiddleware:
    """Assign a request ID, echo it in the response and log each request.

    The ID is stored in ``request.state.request_id`` and in a context
    variable, so handlers and log records can include it. Only the method,
    path (without the query string, which may contain sensitive values),
    status code and duration are logged.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        incoming = None
        for name, value in scope["headers"]:
            if name == b"x-request-id":
                incoming = value.decode("latin-1")
                break
        request_id = resolve_request_id(incoming)
        # Shared with Request.state in every layer, including the 500 handler.
        # That handler usually runs inside this middleware (via
        # UnhandledExceptionMiddleware), but on the fallback path it runs in
        # Starlette's ServerErrorMiddleware, outside it, and reads the ID here.
        scope.setdefault("state", {})["request_id"] = request_id

        # The status actually sent to the client, once headers have gone out.
        sent_status: int | None = None
        started = time.perf_counter()

        async def send_with_request_id(message: Message) -> None:
            nonlocal sent_status
            if message["type"] == "http.response.start":
                sent_status = message["status"]
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        token = request_id_context.set(request_id)
        try:
            await self.app(scope, receive, send_with_request_id)
        except Exception:
            # Log the status the client actually received:
            # * Application errors: UnhandledExceptionMiddleware has already
            #   sent the generic 500 before re-raising, so sent_status is 500.
            # * A stream that failed midway: the original status (e.g. 200)
            #   went out before the error, so that status is logged.
            # * Errors outside UnhandledExceptionMiddleware (CORS or this
            #   middleware): nothing was sent, so 500 is logged and Starlette's
            #   ServerErrorMiddleware sends the 500 response.
            self._log(scope, request_id, sent_status, started, failed=True)
            raise
        else:
            self._log(scope, request_id, sent_status, started, failed=False)
        finally:
            request_id_context.reset(token)

    @staticmethod
    def _log(
        scope: Scope,
        request_id: str,
        sent_status: int | None,
        started: float,
        *,
        failed: bool,
    ) -> None:
        logger.info(
            "request_failed" if failed else "request_completed",
            extra={
                "request_id": request_id,
                "method": scope["method"],
                "path": scope["path"],
                "status_code": sent_status if sent_status is not None else 500,
                "response_started": sent_status is not None,
                "duration_ms": round((time.perf_counter() - started) * 1000, 2),
            },
        )
