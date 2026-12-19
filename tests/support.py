"""Helpers shared by the test suite."""

import os
from collections.abc import Callable

import httpx
import pytest
from fastapi import FastAPI

from app.core.config import Settings

SettingsFactory = Callable[..., Settings]


def isolate_settings_from_local_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop Settings from reading AEGIS_* variables or the project's .env file."""
    for name in list(os.environ):
        if name.upper().startswith("AEGIS_"):
            monkeypatch.delenv(name)
    monkeypatch.setitem(Settings.model_config, "env_file", None)


def client_for(app: FastAPI, *, raise_app_exceptions: bool = True) -> httpx.AsyncClient:
    """HTTPX client that sends requests straight to the ASGI application."""
    transport = httpx.ASGITransport(app=app, raise_app_exceptions=raise_app_exceptions)
    return httpx.AsyncClient(transport=transport, base_url="http://testserver")
