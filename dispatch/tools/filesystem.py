import logging
from pathlib import Path

from langchain_community.agent_toolkits import FileManagementToolkit
from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)


def build_file_tools(sandbox_dir: Path) -> list[BaseTool]:
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    toolkit = FileManagementToolkit(root_dir=str(sandbox_dir))
    tools = toolkit.get_tools()
    logger.info("File tools initialised (sandbox=%s, %d tools)", sandbox_dir, len(tools))
    return tools
