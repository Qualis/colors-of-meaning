import contextlib
import socket
from typing import Tuple

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from tests.conftest import PROPERTY_TEST_MAX_EXAMPLES, PROPERTY_TEST_PROFILE

EXPECTED_PROFILE_SETTINGS = (True, None, None, True, PROPERTY_TEST_MAX_EXAMPLES, (HealthCheck.too_slow,))
DOCUMENTATION_ADDRESS = ("192.0.2.1", 80)
REFUSAL_MESSAGE = "tests must not reach the network"
UNROUTABLE_TIMEOUT_SECONDS = 0.5


def _active_profile_settings() -> Tuple[object, ...]:
    active = settings.default
    return (
        active.derandomize,
        active.database,
        active.deadline,
        active.print_blob,
        active.max_examples,
        tuple(active.suppress_health_check),
    )


def _tcp_socket() -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(UNROUTABLE_TIMEOUT_SECONDS)
    return sock


class TestPropertyTestProfile:
    def test_should_name_the_project_profile_when_the_suite_is_collected(self) -> None:
        assert settings.get_current_profile_name() == PROPERTY_TEST_PROFILE

    def test_should_run_derandomized_without_a_database_or_deadline_when_the_project_profile_is_active(self) -> None:
        assert _active_profile_settings() == EXPECTED_PROFILE_SETTINGS

    @given(st.none())
    def test_should_apply_the_project_profile_when_a_property_test_runs(self, _: None) -> None:
        assert _active_profile_settings() == EXPECTED_PROFILE_SETTINGS


class TestNetworkGuard:
    def test_should_refuse_a_connection_when_the_address_is_public(self) -> None:
        with _tcp_socket() as sock, pytest.raises(RuntimeError, match=REFUSAL_MESSAGE):
            sock.connect(DOCUMENTATION_ADDRESS)

    def test_should_refuse_a_connection_when_connect_ex_targets_a_public_address(self) -> None:
        with _tcp_socket() as sock, pytest.raises(RuntimeError, match=REFUSAL_MESSAGE):
            sock.connect_ex(DOCUMENTATION_ADDRESS)

    def test_should_refuse_a_connection_when_the_address_is_a_host_name(self) -> None:
        with _tcp_socket() as sock, pytest.raises(RuntimeError, match=REFUSAL_MESSAGE):
            sock.connect(("example.com", 80))

    def test_should_close_the_socket_when_the_guard_refuses_a_connection(self) -> None:
        sock = _tcp_socket()
        with contextlib.suppress(RuntimeError):
            sock.connect(DOCUMENTATION_ADDRESS)

        assert sock.fileno() == -1

    def test_should_connect_when_the_address_is_loopback(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener, _tcp_socket() as client:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)

            assert client.connect_ex(listener.getsockname()) == 0

    def test_should_connect_when_the_host_name_is_localhost(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener, _tcp_socket() as client:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)

            assert client.connect_ex(("localhost", listener.getsockname()[1])) == 0
