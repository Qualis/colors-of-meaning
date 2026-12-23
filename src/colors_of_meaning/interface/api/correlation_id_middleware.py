import logging
import re
from typing import Optional

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from colors_of_meaning.shared.correlation_id import correlation_id_scope

CORRELATION_HEADER = "X-Correlation-ID"
HEADER_ENCODING = "latin-1"

_CORRELATION_HEADER_KEY = CORRELATION_HEADER.lower().encode(HEADER_ENCODING)
_VALID_CORRELATION_ID = re.compile(r"[A-Za-z0-9._-]{1,128}")

logger = logging.getLogger(__name__)


def _valid_or_none(candidate: str) -> Optional[str]:
    return candidate if _VALID_CORRELATION_ID.fullmatch(candidate) else None


def inbound_correlation_id(scope: Scope) -> Optional[str]:
    for name, value in scope.get("headers", []):
        if name == _CORRELATION_HEADER_KEY:
            return _valid_or_none(value.decode(HEADER_ENCODING))
    return None


def with_correlation_header(message: Message, correlation_id: str) -> Message:
    if message["type"] != "http.response.start":
        return message
    correlation_header = (_CORRELATION_HEADER_KEY, correlation_id.encode(HEADER_ENCODING))
    return {**message, "headers": [*message.get("headers", []), correlation_header]}


class CorrelationIdMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        with correlation_id_scope(inbound_correlation_id(scope)) as correlation_id:
            await self._handle_request(scope, receive, send, correlation_id)

    async def _handle_request(self, scope: Scope, receive: Receive, send: Send, correlation_id: str) -> None:
        async def send_with_correlation_header(message: Message) -> None:
            await send(with_correlation_header(message, correlation_id))

        try:
            await self.app(scope, receive, send_with_correlation_header)
        except Exception:
            logger.exception(
                "Unhandled request error",
                extra={"correlation_id": correlation_id, "method": scope.get("method"), "path": scope.get("path")},
            )
            raise
