"""Suite-wide guard: no test can make a paid or a network call (CLAUDE.md, Guardrails).

Every test runs with the provider API keys removed from the environment and with socket connections
to non-loopback addresses refused. Loopback stays open for the local HTTP test servers.
"""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Iterator
from typing import Any

import pytest

PROVIDER_KEY_VARS = ("COHERE_API_KEY", "VLM_API_KEY")


class NetworkAccessBlockedError(RuntimeError):
    """Raised when a test tries to connect to a non-loopback address."""


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.split("%", 1)[0]).is_loopback
    except ValueError:
        return False  # an unresolved host name is not known to be loopback


def _check_address(address: Any) -> None:
    if isinstance(address, (str, bytes)):  # AF_UNIX path
        return
    host = address[0]
    if not _is_loopback(host):
        raise NetworkAccessBlockedError(
            f"tests may only connect to loopback addresses, not {host!r} "
            "(use a fake client or a local server; see CLAUDE.md, Guardrails)"
        )


@pytest.fixture(autouse=True)
def _no_provider_keys_and_no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for name in PROVIDER_KEY_VARS:
        monkeypatch.delenv(name, raising=False)

    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def guarded_connect(self: socket.socket, address: Any) -> None:
        _check_address(address)
        real_connect(self, address)

    def guarded_connect_ex(self: socket.socket, address: Any) -> int:
        _check_address(address)
        return real_connect_ex(self, address)

    monkeypatch.setattr(socket.socket, "connect", guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_connect_ex)
    yield
