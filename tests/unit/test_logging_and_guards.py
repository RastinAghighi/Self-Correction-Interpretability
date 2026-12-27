"""Structured logging and the test-profile network/Hub guards."""

from __future__ import annotations

import io
import json
import logging
import os
import socket
from importlib import import_module
from importlib.util import find_spec

import pytest

from selfcorr.logs import configure_logging, get_logger
from selfcorr.testing import guards


def test_logs_are_one_json_object_per_line():
    stream = io.StringIO()
    configure_logging("INFO", stream=stream)
    get_logger("unit").info("stage finished", extra={"run_id": "run_x", "stage": "plan", "count": 3})
    get_logger("unit").debug("not emitted at INFO")
    lines = stream.getvalue().strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["msg"] == "stage finished" and entry["logger"] == "selfcorr.unit" and entry["level"] == "INFO"
    assert (entry["run_id"], entry["stage"], entry["count"]) == ("run_x", "plan", 3)
    assert entry["ts"].endswith("+00:00")


def test_exceptions_are_serialized():
    stream = io.StringIO()
    configure_logging("ERROR", stream=stream)
    try:
        raise ValueError("boom")
    except ValueError:
        get_logger("unit").exception("failed")
    entry = json.loads(stream.getvalue().strip())
    assert "ValueError: boom" in entry["exc"]


def test_configure_logging_is_idempotent():
    for _ in range(3):
        logger = configure_logging("WARNING", stream=io.StringIO())
    owned = [h for h in logger.handlers if getattr(h, "_selfcorr_handler", False)]
    assert len(owned) == 1 and logger.level == logging.WARNING


def test_outbound_connections_are_blocked_in_the_default_suite():
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        with pytest.raises(guards.NetworkBlockedError):
            sock.connect(("127.0.0.1", 9))
        with pytest.raises(guards.NetworkBlockedError):
            sock.connect_ex(("127.0.0.1", 9))
    finally:
        sock.close()
    with pytest.raises(guards.NetworkBlockedError):
        socket.create_connection(("huggingface.co", 443), timeout=1)


def test_block_network_restores_previous_functions():
    # Manual save/restore (not monkeypatch): the autouse fixture's own block must unwind in the right order.
    saved = socket.socket.connect

    def sentinel(*args, **kwargs):  # pragma: no cover - never called
        return None

    socket.socket.connect = sentinel  # type: ignore[method-assign]
    try:
        with guards.block_network():
            assert socket.socket.connect is not sentinel
        assert socket.socket.connect is sentinel
    finally:
        socket.socket.connect = saved  # type: ignore[method-assign]


def test_hugging_face_offline_mode_is_set():
    for key, value in guards.OFFLINE_ENV.items():
        assert os.environ[key] == value


def test_offline_environment_context_restores(monkeypatch):
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    with guards.offline_environment():
        assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert "HF_HUB_OFFLINE" not in os.environ


def test_an_installed_optional_package_is_importable():
    """importorskip also skips when an installed package misses a dependency of its own. Tests may skip for an absent
    package only, so a broken installation fails here."""
    for name in ("numpy", "torch", "transformers", "tokenizers", "safetensors", "pyarrow", "math_verify",
                 "huggingface_hub", "datatrove"):
        if find_spec(name) is not None:
            import_module(name)
