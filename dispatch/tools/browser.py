import logging

from langchain_community.agent_toolkits import PlayWrightBrowserToolkit
from langchain_core.tools import BaseTool
from playwright.async_api import Browser, Playwright, async_playwright

logger = logging.getLogger(__name__)

_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)


async def build_browser_tools(
    headless: bool = True,
) -> tuple[list[BaseTool], Browser, Playwright]:
    playwright = await async_playwright().start()
    browser = await playwright.chromium.launch(
        headless=headless,
        args=[
            "--no-sandbox",
            "--disable-dev-shm-usage",
            # Removes the `navigator.webdriver` flag that bot detectors key on.
            "--disable-blink-features=AutomationControlled",
        ],
    )

    # Pre-create a context so PlayWrightBrowserToolkit reuses it via
    # get_current_page(), inheriting all the headers and fingerprint settings.
    context = await browser.new_context(
        user_agent=_USER_AGENT,
        viewport={"width": 1280, "height": 800},
        locale="en-US",
        extra_http_headers={"Accept-Language": "en-US,en;q=0.9"},
    )
    await context.new_page()

    toolkit = PlayWrightBrowserToolkit.from_browser(async_browser=browser)
    tools = toolkit.get_tools()
    logger.info("Browser tools initialised (headless=%s, %d tools)", headless, len(tools))
    return tools, browser, playwright
