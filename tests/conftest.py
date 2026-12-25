import ipaddress
import socket
from typing import Any, Callable, Iterator

import pytest
from hypothesis import HealthCheck, settings

PROPERTY_TEST_PROFILE = "colors_of_meaning"
PROPERTY_TEST_MAX_EXAMPLES = 100
INTERNET_FAMILIES = (socket.AF_INET, socket.AF_INET6)

settings.register_profile(
    PROPERTY_TEST_PROFILE,
    derandomize=True,
    database=None,
    deadline=None,
    print_blob=True,
    max_examples=PROPERTY_TEST_MAX_EXAMPLES,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.load_profile(PROPERTY_TEST_PROFILE)


def _is_loopback(host: str) -> bool:
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return host == "localhost"


def _reaches_the_network(family: int, address: Any) -> bool:
    return family in INTERNET_FAMILIES and not _is_loopback(address[0])


def _guarded(connect: Callable[..., Any]) -> Callable[..., Any]:
    def connect_unless_remote(sock: socket.socket, address: Any) -> Any:
        if _reaches_the_network(sock.family, address):
            sock.close()
            raise RuntimeError(f"tests must not reach the network: {address}")
        return connect(sock, address)

    return connect_unless_remote


@pytest.fixture(scope="session", autouse=True)
def network_guard() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(socket.socket, "connect", _guarded(socket.socket.connect))
        monkeypatch.setattr(socket.socket, "connect_ex", _guarded(socket.socket.connect_ex))
        yield
