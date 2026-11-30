"""Test-mode guards: no network, no Hub downloads.

``block_network`` patches socket connection functions so any attempted outbound connection raises
:class:`NetworkBlockedError`. The default pytest suite enables it for every test (tests/conftest.py).
"""

from __future__ import annotations

import os
import socket
from contextlib import contextmanager
from typing import Iterator

OFFLINE_ENV = {
    "HF_HUB_OFFLINE": "1",
    "HF_DATASETS_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
}


class NetworkBlockedError(RuntimeError):
    """Raised when code under test attempts a network connection."""


def _refuse(*args, **kwargs):
    raise NetworkBlockedError(f"network access is disabled in the test profile (attempted connect to {args[1:2] or args})")


_DEPTH = 0


def network_blocked() -> bool:
    """True while at least one ``block_network`` context is active in this process."""
    return _DEPTH > 0


@contextmanager
def block_network() -> Iterator[None]:
    """Refuse outbound connections and DNS resolution made through Python's ``socket`` module.

    Scope (documented limitation): this covers in-process Python networking (urllib, requests, httpx,
    huggingface_hub). It cannot cover child processes or native libraries with their own sockets; for those the
    Hugging Face offline variables (``offline_environment``), which child processes inherit, are the defence.
    """
    global _DEPTH
    originals = (socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo)
    original_socketpair = socket.socketpair
    socket.socket.connect = _refuse  # type: ignore[method-assign]
    socket.socket.connect_ex = _refuse  # type: ignore[method-assign]
    socket.create_connection = _refuse  # type: ignore[assignment]
    socket.getaddrinfo = _refuse  # type: ignore[assignment]

    def local_socketpair(*args, **kwargs):
        # In-process IPC, not network: on Windows socketpair() is emulated by a loopback connect (asyncio's event
        # loop self-pipe, used e.g. by fsspec). Only this call may use the real connect.
        current = socket.socket.connect
        socket.socket.connect = originals[0]  # type: ignore[method-assign]
        try:
            return original_socketpair(*args, **kwargs)
        finally:
            socket.socket.connect = current  # type: ignore[method-assign]

    socket.socketpair = local_socketpair  # type: ignore[assignment]
    _DEPTH += 1
    try:
        yield
    finally:
        _DEPTH -= 1
        (socket.socket.connect, socket.socket.connect_ex, socket.create_connection,  # type: ignore[method-assign]
         socket.getaddrinfo) = originals
        socket.socketpair = original_socketpair  # type: ignore[assignment]


@contextmanager
def offline_environment() -> Iterator[None]:
    """Set the Hugging Face offline variables for the duration of the block."""
    previous = {key: os.environ.get(key) for key in OFFLINE_ENV}
    os.environ.update(OFFLINE_ENV)
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


_ORIGINALS = (socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo)
_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def _host_of(args) -> str:
    for a in args:
        if isinstance(a, tuple) and a:
            return str(a[0])
        if isinstance(a, str):
            return a
    return ""


@contextmanager
def allow_loopback() -> Iterator[None]:
    """Inside ``block_network``: permit connections to 127.0.0.1/::1 only (local stub servers in tests)."""
    connect, connect_ex, create_connection, getaddrinfo = _ORIGINALS
    current = (socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo)

    def guard(original):
        def wrapped(*args, **kwargs):
            if _host_of(args[1:2] if original in (connect, connect_ex) else args[:1]) not in _LOOPBACK:
                return _refuse(*args, **kwargs)
            return original(*args, **kwargs)
        return wrapped

    socket.socket.connect = guard(connect)  # type: ignore[method-assign]
    socket.socket.connect_ex = guard(connect_ex)  # type: ignore[method-assign]
    socket.create_connection = guard(create_connection)  # type: ignore[assignment]
    socket.getaddrinfo = guard(getaddrinfo)  # type: ignore[assignment]
    try:
        yield
    finally:
        (socket.socket.connect, socket.socket.connect_ex, socket.create_connection,  # type: ignore[method-assign]
         socket.getaddrinfo) = current
