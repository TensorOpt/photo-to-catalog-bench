"""The suite-wide guard of tests/conftest.py: no provider keys, no non-loopback connections."""

import os
import socket

import pytest

from tests.conftest import PROVIDER_KEY_VARS, NetworkAccessBlockedError, _is_loopback


@pytest.mark.parametrize("name", PROVIDER_KEY_VARS)
def test_provider_keys_are_absent(name: str) -> None:
    assert name not in os.environ


@pytest.mark.parametrize("address", ["93.184.216.34", "8.8.8.8", "example.com"])
def test_non_loopback_connect_is_blocked(address: str) -> None:
    with socket.socket() as sock, pytest.raises(NetworkAccessBlockedError):
        sock.connect((address, 443))


def test_non_loopback_connect_ex_is_blocked() -> None:
    with socket.socket() as sock, pytest.raises(NetworkAccessBlockedError):
        sock.connect_ex(("93.184.216.34", 443))


def test_create_connection_to_non_loopback_is_blocked() -> None:
    with pytest.raises(NetworkAccessBlockedError):
        socket.create_connection(("93.184.216.34", 443), timeout=1)


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
def test_loopback_connect_still_works(host: str) -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        port = listener.getsockname()[1]
        with socket.create_connection((host, port), timeout=2):
            conn, _ = listener.accept()
            conn.close()


def test_ipv6_loopback_connect_works_when_available() -> None:
    try:
        listener = socket.socket(socket.AF_INET6)
        listener.bind(("::1", 0))
    except OSError:
        pytest.skip("IPv6 loopback unavailable")
    with listener:
        listener.listen(1)
        with socket.create_connection(("::1", listener.getsockname()[1]), timeout=2):
            conn, _ = listener.accept()
            conn.close()


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", True),
        ("127.5.5.5", True),
        ("::1", True),
        ("localhost", True),
        ("2606:4700:4700::1111", False),
        ("10.0.0.1", False),
        ("example.com", False),
    ],
)
def test_loopback_classification(host: str, expected: bool) -> None:
    assert _is_loopback(host) is expected
