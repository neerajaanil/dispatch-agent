import logging

from langchain_experimental.tools import PythonREPLTool
from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)


def build_code_tools() -> list[BaseTool]:
    repl = PythonREPLTool()
    logger.info("Code execution tool initialised (Python REPL)")
    return [repl]
