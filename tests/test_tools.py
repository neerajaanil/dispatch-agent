from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from dispatch.tools.notify import PushoverTool, build_notify_tool
from dispatch.tools.registry import ToolRegistry


def test_pushover_tool_success() -> None:
    tool = PushoverTool(pushover_user="u123", pushover_token="t456")

    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()

    with patch("dispatch.tools.notify.requests.post", return_value=mock_response) as mock_post:
        result = tool._run("Task complete!")

    mock_post.assert_called_once()
    call_data = mock_post.call_args.kwargs["data"]
    assert call_data["user"] == "u123"
    assert call_data["token"] == "t456"
    assert call_data["message"] == "Task complete!"
    assert result == "Notification sent successfully."


def test_pushover_tool_raises_on_http_error() -> None:
    import requests

    tool = PushoverTool(pushover_user="u123", pushover_token="t456")
    mock_response = MagicMock()
    mock_response.raise_for_status.side_effect = requests.HTTPError("403")

    with patch("dispatch.tools.notify.requests.post", return_value=mock_response):
        with pytest.raises(requests.HTTPError):
            tool._run("fail")


def test_build_notify_tool_returns_pushover_tool() -> None:
    tool = build_notify_tool(pushover_user="u", pushover_token="t")
    assert isinstance(tool, PushoverTool)
    assert tool.name == "send_push_notification"


@pytest.mark.asyncio
async def test_registry_skips_disabled_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")

    from dispatch.config import DispatchConfig

    config = DispatchConfig(
        enable_browser=False,
        enable_file_tools=True,
        enable_code_execution=False,
        enable_search=False,
        enable_notifications=False,
        sandbox_dir=tmp_path / "sandbox",
        log_dir=tmp_path / "logs",
    )

    registry = ToolRegistry()
    tools, browser, playwright = await registry.build(config)

    assert browser is None
    assert playwright is None
    tool_names = [t.name for t in tools]
    # File tools should be present
    assert any("file" in name or "list" in name or "read" in name for name in tool_names)
    # No Python REPL
    assert "Python_REPL" not in tool_names
