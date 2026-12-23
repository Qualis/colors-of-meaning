import asyncio
import contextvars
import logging
import uuid
from typing import Any, Dict, List, MutableMapping, Optional

import pytest
from assertpy import assert_that
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.testclient import TestClient

from colors_of_meaning.interface.api.correlation_id_middleware import (
    CORRELATION_HEADER,
    CorrelationIdMiddleware,
)
from colors_of_meaning.shared.correlation_id import bind_correlation_id, current_correlation_id

PROBE_LOGGER_NAME = "colors_of_meaning.tests.correlation_probe"
Message = MutableMapping[str, Any]

probe_logger = logging.getLogger(PROBE_LOGGER_NAME)


def _log_and_echo_current_id() -> PlainTextResponse:
    correlation_id = current_correlation_id()
    probe_logger.warning("probe handled", extra={"correlation_id": correlation_id})
    return PlainTextResponse(correlation_id)


async def _async_endpoint(request: Request) -> PlainTextResponse:
    return _log_and_echo_current_id()


def _sync_endpoint(request: Request) -> PlainTextResponse:
    return _log_and_echo_current_id()


async def _failing_endpoint(request: Request) -> PlainTextResponse:
    raise RuntimeError("request failed")


def _client(raise_server_exceptions: bool = True) -> TestClient:
    application = Starlette(
        routes=[Route("/async", _async_endpoint), Route("/sync", _sync_endpoint), Route("/boom", _failing_endpoint)],
        middleware=[Middleware(CorrelationIdMiddleware)],
    )
    return TestClient(application, raise_server_exceptions=raise_server_exceptions)


async def _respond_with_current_id(scope: Message, receive: Any, send: Any) -> None:
    await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"text/plain")]})
    await send({"type": "http.response.body", "body": current_correlation_id().encode("latin-1")})


async def _raise_downstream(scope: Message, receive: Any, send: Any) -> None:
    raise RuntimeError("downstream failed")


async def _receive() -> Message:
    return {"type": "http.request", "body": b"", "more_body": False}


def _http_scope(inbound: Optional[str]) -> Message:
    headers = [] if inbound is None else [(b"x-correlation-id", inbound.encode("latin-1"))]
    return {"type": "http", "method": "GET", "path": "/", "headers": headers}


async def _drive(downstream: Any, scope: Message) -> List[Message]:
    sent: List[Message] = []

    async def send(message: Message) -> None:
        sent.append(message)

    await CorrelationIdMiddleware(downstream)(scope, _receive, send)
    return sent


def _echoed_header(inbound: Optional[str]) -> Optional[str]:
    sent = asyncio.run(_drive(_respond_with_current_id, _http_scope(inbound)))
    headers: Dict[bytes, bytes] = dict(sent[0]["headers"])
    return headers[b"x-correlation-id"].decode("latin-1")


async def _id_after_request_with_inner_inbound() -> str:
    bind_correlation_id("outer")
    await _drive(_respond_with_current_id, _http_scope("inner"))
    return current_correlation_id()


async def _drive_failing_downstream() -> None:
    await _drive(_raise_downstream, _http_scope("failing-request"))


async def _scope_seen_by_lifespan_downstream() -> List[Message]:
    seen: List[Message] = []

    async def downstream(scope: Message, receive: Any, send: Any) -> None:
        seen.append(scope)

    await CorrelationIdMiddleware(downstream)({"type": "lifespan"}, _receive, _receive)
    return seen


def _middleware_error_records(caplog: pytest.LogCaptureFixture) -> List[logging.LogRecord]:
    return [record for record in caplog.records if record.name.endswith("correlation_id_middleware")]


class TestCorrelationIdThroughClient:
    def test_should_echo_valid_inbound_id_when_request_carries_one(self) -> None:
        response = _client().get("/async", headers={CORRELATION_HEADER: "request-1"})

        assert_that(response.headers[CORRELATION_HEADER]).is_equal_to("request-1")

    def test_should_echo_generated_uuid_when_request_carries_no_id(self) -> None:
        echoed = _client().get("/async").headers[CORRELATION_HEADER]

        assert_that(str(uuid.UUID(echoed))).is_equal_to(echoed)

    def test_should_expose_echoed_id_to_async_endpoint_when_handling_request(self) -> None:
        response = _client().get("/async")

        assert_that(response.text).is_equal_to(response.headers[CORRELATION_HEADER])

    def test_should_expose_echoed_id_to_sync_endpoint_in_thread_pool_when_handling_request(self) -> None:
        response = _client().get("/sync")

        assert_that(response.text).is_equal_to(response.headers[CORRELATION_HEADER])

    def test_should_log_endpoint_record_with_echoed_id_when_handling_request(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.WARNING, logger=PROBE_LOGGER_NAME):
            response = _client().get("/sync", headers={CORRELATION_HEADER: "logged-1"})

        assert_that([record.__dict__["correlation_id"] for record in caplog.records]).contains(
            response.headers[CORRELATION_HEADER]
        )

    def test_should_log_unhandled_error_with_request_id_when_endpoint_raises(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.ERROR):
            _client(raise_server_exceptions=False).get("/boom", headers={CORRELATION_HEADER: "boom-1"})

        assert_that([record.__dict__["correlation_id"] for record in _middleware_error_records(caplog)]).is_equal_to(
            ["boom-1"]
        )

    def test_should_log_unhandled_error_at_error_level_when_endpoint_raises(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.ERROR):
            _client(raise_server_exceptions=False).get("/boom")

        assert_that([record.levelno for record in _middleware_error_records(caplog)]).is_equal_to([logging.ERROR])

    def test_should_leave_the_500_to_starlette_error_middleware_when_endpoint_raises(self) -> None:
        response = _client(raise_server_exceptions=False).get("/boom")

        assert_that(response.text).is_equal_to("Internal Server Error")

    def test_should_propagate_unhandled_error_when_endpoint_raises(self) -> None:
        with pytest.raises(RuntimeError):
            _client().get("/boom")


class TestCorrelationIdDrivenDirectly:
    @pytest.mark.parametrize(
        "invalid_inbound",
        ["x" * 129, "has space", "line\nbreak", "trailing\n", ""],
    )
    def test_should_replace_inbound_id_when_it_is_invalid(self, invalid_inbound: str) -> None:
        echoed = contextvars.Context().run(_echoed_header, invalid_inbound)

        assert_that(echoed).is_not_equal_to(invalid_inbound)

    def test_should_accept_inbound_id_of_maximum_length_when_driven(self) -> None:
        maximum = "a1._-" * 25 + "abc"

        assert_that(contextvars.Context().run(_echoed_header, maximum)).is_equal_to(maximum)

    def test_should_restore_previous_id_when_request_completes(self) -> None:
        after = contextvars.Context().run(asyncio.run, _id_after_request_with_inner_inbound())

        assert_that(after).is_equal_to("outer")

    def test_should_reraise_downstream_error_when_driven_directly(self) -> None:
        with pytest.raises(RuntimeError):
            contextvars.Context().run(asyncio.run, _drive_failing_downstream())

    def test_should_pass_lifespan_scope_through_unchanged_when_driven(self) -> None:
        seen = contextvars.Context().run(asyncio.run, _scope_seen_by_lifespan_downstream())

        assert_that(seen).is_equal_to([{"type": "lifespan"}])
