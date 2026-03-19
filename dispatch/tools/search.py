import logging

from langchain_core.tools import Tool
from langchain_community.tools.wikipedia.tool import WikipediaQueryRun
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_community.utilities.wikipedia import WikipediaAPIWrapper
from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)


def build_search_tools() -> list[BaseTool]:
    serper = GoogleSerperAPIWrapper()
    web_search = Tool(
        name="web_search",
        func=serper.run,
        description=(
            "Search the web for current information. "
            "Input should be a concise search query."
        ),
    )

    wikipedia = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())

    logger.info("Search tools initialised (web_search, wikipedia)")
    return [web_search, wikipedia]
