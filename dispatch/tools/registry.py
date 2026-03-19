import logging
from typing import Optional

from langchain_core.tools import BaseTool
from playwright.async_api import Browser, Playwright

from dispatch.config import DispatchConfig
from dispatch.tools.browser import build_browser_tools
from dispatch.tools.code import build_code_tools
from dispatch.tools.filesystem import build_file_tools
from dispatch.tools.notify import build_notify_tool
from dispatch.tools.search import build_search_tools

logger = logging.getLogger(__name__)


class ToolRegistry:
    """Assembles the tool list based on DispatchConfig feature flags."""

    async def build(
        self, config: DispatchConfig
    ) -> tuple[list[BaseTool], Optional[Browser], Optional[Playwright]]:
        tools: list[BaseTool] = []
        browser: Optional[Browser] = None
        playwright: Optional[Playwright] = None

        if config.enable_browser:
            browser_tools, browser, playwright = await build_browser_tools(config.headless_browser)
            tools.extend(browser_tools)

        if config.enable_file_tools:
            tools.extend(build_file_tools(config.sandbox_dir))

        if config.enable_search:
            tools.extend(build_search_tools())

        if config.enable_code_execution:
            tools.extend(build_code_tools())

        if config.enable_notifications:
            tools.append(
                build_notify_tool(
                    pushover_user=config.pushover_user,  # type: ignore[arg-type]
                    pushover_token=config.pushover_token,  # type: ignore[arg-type]
                )
            )

        logger.info(
            "Tool registry built: %d tools enabled %s",
            len(tools),
            [t.name for t in tools],
        )
        return tools, browser, playwright
