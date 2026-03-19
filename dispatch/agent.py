import logging
from typing import Any, Optional
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage
from langgraph.graph.state import CompiledStateGraph
from playwright.async_api import Browser, Playwright
from tenacity import retry, stop_after_attempt, wait_exponential

from dispatch.config import DispatchConfig
from dispatch.graph import DispatchGraph
from dispatch.state import AgentState, TaskRequest
from dispatch.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


class DispatchAgent:
    """Production-ready autonomous AI task agent.

    Wraps the LangGraph workflow with session management, resource lifecycle,
    and a clean async context-manager interface.

    Usage:
        async with DispatchAgent() as agent:
            history = await agent.run("Summarise the top HN stories", "3 bullet points", [])
    """

    def __init__(self, config: Optional[DispatchConfig] = None) -> None:
        self.config = config or DispatchConfig()
        self.session_id: str = str(uuid4())
        self._graph: Optional[CompiledStateGraph] = None
        self._browser: Optional[Browser] = None
        self._playwright: Optional[Playwright] = None
        self._ready: bool = False

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    async def initialize(self) -> "DispatchAgent":
        """Build tool registry and compile the LangGraph workflow.

        Returns self so callers can chain: agent = await DispatchAgent().initialize()
        """
        registry = ToolRegistry()
        tools, self._browser, self._playwright = await registry.build(self.config)

        forge = DispatchGraph(config=self.config, tools=tools)
        self._graph = await forge.build()
        self._ready = True

        logger.info("DispatchAgent ready (session=%s)", self.session_id)
        return self

    async def close(self) -> None:
        """Gracefully release Playwright resources."""
        try:
            if self._browser:
                await self._browser.close()
            if self._playwright:
                await self._playwright.stop()
        except Exception:
            logger.exception("Error during cleanup (session=%s)", self.session_id)
        finally:
            self._ready = False
            logger.info("DispatchAgent closed (session=%s)", self.session_id)

    async def reset(self) -> None:
        """Start a fresh session, reusing the compiled graph."""
        self.session_id = str(uuid4())
        logger.info("Session reset → new session_id=%s", self.session_id)

    # ── Task execution ─────────────────────────────────────────────────────────

    async def run(
        self,
        message: str,
        success_criteria: str,
        history: list[dict[str, str]],
    ) -> list[dict[str, str]]:
        """Execute a task and return the updated Gradio-compatible chat history.

        Args:
            message: The user's task or question.
            success_criteria: Conditions that define a successful response.
            history: Existing Gradio chat history (list of role/content dicts).

        Returns:
            Updated history with the new exchange appended.
        """
        if not self._ready or self._graph is None:
            raise RuntimeError("Agent not initialised — call initialize() first.")

        request = TaskRequest(message=message, success_criteria=success_criteria)
        config = {"configurable": {"thread_id": self.session_id}}

        logger.info("Task started (session=%s): %s", self.session_id, message[:120])

        try:
            result = await self._invoke_with_retry(request.initial_state(), config)
        except Exception:
            logger.exception("Graph invocation failed (session=%s)", self.session_id)
            return history + [
                {"role": "user", "content": message},
                {"role": "assistant", "content": "An error occurred. Please try again."},
            ]

        reply = self._extract_reply(result["messages"])
        evaluator_note = self._extract_evaluator_note(result["messages"])

        assistant_content = reply
        if evaluator_note:
            assistant_content += f"\n\n_{evaluator_note}_"

        logger.info("Task completed (session=%s)", self.session_id)
        return history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": assistant_content},
        ]

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=10),
        reraise=True,
    )
    async def _invoke_with_retry(
        self, state: dict[str, Any], config: dict[str, Any]
    ) -> AgentState:
        assert self._graph is not None
        return await self._graph.ainvoke(state, config=config)  # type: ignore[return-value]

    def _extract_reply(self, messages: list[BaseMessage]) -> str:
        # The evaluator appends one AIMessage as the last message; the worker's
        # reply is the second-to-last AIMessage with non-empty content.
        ai_messages = [
            m for m in messages if isinstance(m, AIMessage) and m.content
        ]
        if len(ai_messages) >= 2:
            return str(ai_messages[-2].content)
        if ai_messages:
            return str(ai_messages[-1].content)
        return "(no reply generated)"

    def _extract_evaluator_note(self, messages: list[BaseMessage]) -> str:
        # The evaluator always appends an AIMessage starting with "Evaluator:"
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and str(msg.content).startswith("Evaluator:"):
                return str(msg.content)
        return ""

    # ── Context manager ────────────────────────────────────────────────────────

    async def __aenter__(self) -> "DispatchAgent":
        return await self.initialize()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()
