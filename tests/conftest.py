"""Suite-wide guard: no test can make a paid or a network call (CLAUDE.md, Guardrails).

Every test runs with the provider API keys and the proxy variables removed from the environment and
with socket connections to non-loopback addresses refused. Loopback stays open for the local HTTP test
servers. The proxy variables go too: a loopback proxy from the environment would otherwise carry a
``CONNECT`` to any host through a loopback connection.

Known limits: ``sendto`` on an unconnected UDP socket is not guarded; code that runs before the
function-scoped fixture (collection, import time, session fixtures) is not guarded; subprocesses
get no socket guard (they do inherit the removed variables).
"""

from __future__ import annotations

import ipaddress
import os
import socket
from collections.abc import Iterator
from typing import Any

import pytest

PROVIDER_KEY_VARS = ("COHERE_API_KEY", "VLM_API_KEY")
_PROXY_VARS = frozenset({"http_proxy", "https_proxy", "all_proxy", "ftp_proxy", "no_proxy"})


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


def scrub_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove the provider keys and every proxy variable (either case) from the environment."""
    for name in PROVIDER_KEY_VARS:
        monkeypatch.delenv(name, raising=False)
    for name in [n for n in os.environ if n.lower() in _PROXY_VARS]:
        monkeypatch.delenv(name)


@pytest.fixture(autouse=True)
def _no_provider_keys_and_no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    scrub_environment(monkeypatch)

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
