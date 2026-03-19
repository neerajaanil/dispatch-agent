import os
from pathlib import Path

import pytest

from dispatch.config import DispatchConfig


def _base_env(overrides: dict | None = None) -> dict:
    env = {"OPENAI_API_KEY": "sk-test-key"}
    if overrides:
        env.update(overrides)
    return env


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for k, v in _base_env().items():
        monkeypatch.setenv(k, v)

    config = DispatchConfig()

    assert config.worker_model == "gpt-4o-mini"
    assert config.evaluator_model == "gpt-4o-mini"
    assert config.max_iterations == 10
    assert config.enable_browser is True
    assert config.headless_browser is True
    assert config.enable_file_tools is True
    assert config.enable_code_execution is True
    assert config.enable_search is False
    assert config.enable_notifications is False


def test_model_override(monkeypatch: pytest.MonkeyPatch) -> None:
    for k, v in _base_env({"DISPATCH_WORKER_MODEL": "gpt-4o"}).items():
        monkeypatch.setenv(k, v)

    config = DispatchConfig()
    assert config.worker_model == "gpt-4o"


def test_sandbox_and_log_dirs_are_absolute(monkeypatch: pytest.MonkeyPatch) -> None:
    for k, v in _base_env().items():
        monkeypatch.setenv(k, v)

    config = DispatchConfig()
    assert config.sandbox_dir.is_absolute()
    assert config.log_dir.is_absolute()


def test_notifications_requires_pushover_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _base_env({"DISPATCH_ENABLE_NOTIFICATIONS": "true"})
    for k, v in env.items():
        monkeypatch.setenv(k, v)

    with pytest.raises(Exception, match="DISPATCH_PUSHOVER_USER"):
        DispatchConfig()


def test_search_requires_serper_key(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _base_env({"DISPATCH_ENABLE_SEARCH": "true"})
    for k, v in env.items():
        monkeypatch.setenv(k, v)

    with pytest.raises(Exception, match="SERPER_API_KEY"):
        DispatchConfig()


def test_notifications_valid_when_keys_present(monkeypatch: pytest.MonkeyPatch) -> None:
    env = _base_env(
        {
            "DISPATCH_ENABLE_NOTIFICATIONS": "true",
            "DISPATCH_PUSHOVER_USER": "user123",
            "DISPATCH_PUSHOVER_TOKEN": "token456",
        }
    )
    for k, v in env.items():
        monkeypatch.setenv(k, v)

    config = DispatchConfig()
    assert config.enable_notifications is True
    assert config.pushover_user == "user123"
