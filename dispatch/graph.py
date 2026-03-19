import logging
from datetime import datetime
from typing import Any, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from dispatch.config import DispatchConfig
from dispatch.state import AgentState, EvaluatorOutput

logger = logging.getLogger(__name__)


class DispatchGraph:
    """Builds and owns the LangGraph agentic workflow.

    Graph structure:
        START → worker → [tools → worker]* → evaluator → [worker | END]
    The worker loops through tools until it produces a plain text response,
    which the evaluator then scores against the success criteria.
    """

    def __init__(self, config: DispatchConfig, tools: list[BaseTool]) -> None:
        self.config = config
        self.tools = tools
        self._worker_llm = ChatOpenAI(
            model=config.worker_model,
            api_key=config.openai_api_key,
        ).bind_tools(tools)
        self._evaluator_llm = ChatOpenAI(
            model=config.evaluator_model,
            api_key=config.openai_api_key,
        ).with_structured_output(EvaluatorOutput)

    # ── Node: worker ──────────────────────────────────────────────────────────

    async def worker(self, state: AgentState) -> dict[str, Any]:
        iteration = state["iteration_count"] + 1
        logger.debug("Worker iteration %d", iteration)

        if iteration > self.config.max_iterations:
            # Hard stop — ask the LLM to summarise what it has gathered so far
            # rather than replacing its work with a generic canned message.
            logger.warning("Max iterations (%d) reached", self.config.max_iterations)
            summary_prompt = (
                f"You have reached the iteration limit ({self.config.max_iterations}). "
                "Do not use any more tools. Based solely on what you have already gathered, "
                "provide the best possible answer to the original request right now."
            )
            messages = self._inject_system_message(state["messages"], summary_prompt)
            response = await self._worker_llm.ainvoke(messages)
            return {
                "messages": [response],
                "iteration_count": iteration,
                "user_input_needed": True,
            }

        system_prompt = self._build_system_prompt(state)
        messages = self._inject_system_message(state["messages"], system_prompt)

        response = await self._worker_llm.ainvoke(messages)
        logger.debug("Worker response finish_reason=%s", getattr(response, "response_metadata", {}))

        return {"messages": [response], "iteration_count": iteration}

    def _build_system_prompt(self, state: AgentState) -> str:
        prompt = f"""You are a highly capable autonomous AI agent. Your job is to complete tasks \
using the tools available to you.

Current date and time: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}

Success criteria for this task:
{state["success_criteria"]}

Keep working until the success criteria are met or you need to ask the user a clarifying question. \
If you have a question, prefix it clearly with "Question:".
If you have finished, provide your final answer directly without asking anything."""

        if state.get("feedback_on_work"):
            prompt += f"""

A previous attempt was rejected. Evaluator feedback:
{state["feedback_on_work"]}

Address this feedback in your next response."""

        return prompt

    def _inject_system_message(
        self, messages: list[BaseMessage], content: str
    ) -> list[BaseMessage]:
        # Replace existing SystemMessage if present; otherwise prepend a new one.
        # We never mutate existing message objects to avoid shared-state side effects.
        for i, msg in enumerate(messages):
            if isinstance(msg, SystemMessage):
                updated = list(messages)
                updated[i] = SystemMessage(content=content)
                return updated
        return [SystemMessage(content=content)] + list(messages)

    # ── Router: worker → tools | evaluator ───────────────────────────────────

    def worker_router(self, state: AgentState) -> str:
        last = state["messages"][-1]
        # ToolNode is triggered only when the LLM explicitly requested tool calls
        if hasattr(last, "tool_calls") and last.tool_calls:
            return "tools"
        return "evaluator"

    # ── Node: evaluator ───────────────────────────────────────────────────────

    async def evaluator(self, state: AgentState) -> dict[str, Any]:
        # Find the last substantive AIMessage (the worker's final reply before we got here)
        last_worker_reply = self._last_ai_content(state["messages"])
        conversation = self._format_conversation(state["messages"])

        system_msg = (
            "You are a strict but fair evaluator. Assess whether the AI assistant's "
            "last response satisfies the given success criteria."
        )
        user_msg = f"""Conversation:
{conversation}

Success criteria:
{state["success_criteria"]}

Assistant's final response:
{last_worker_reply}

Decide:
1. Whether the success criteria are fully met.
2. Whether the assistant needs more input from the user (asked a question, is stuck, or hit a limit).

Be generous if the assistant claims to have written a file or completed an action — trust that claim."""

        if state.get("feedback_on_work"):
            user_msg += (
                f"\n\nNote: prior feedback was: {state['feedback_on_work']}\n"
                "If the same mistakes recur, set user_input_needed=true."
            )

        result: EvaluatorOutput = await self._evaluator_llm.ainvoke(  # type: ignore[assignment]
            [SystemMessage(content=system_msg), HumanMessage(content=user_msg)]
        )

        logger.info(
            "Evaluator: success=%s user_input_needed=%s | %s",
            result.success_criteria_met,
            result.user_input_needed,
            result.feedback[:120],
        )

        return {
            "messages": [AIMessage(content=f"Evaluator: {result.feedback}")],
            "feedback_on_work": result.feedback,
            "success_criteria_met": result.success_criteria_met,
            "user_input_needed": result.user_input_needed,
        }

    def evaluation_router(self, state: AgentState) -> str:
        if state["success_criteria_met"] or state["user_input_needed"]:
            return "end"
        return "worker"

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _last_ai_content(self, messages: list[BaseMessage]) -> str:
        # Walk backward to find the most recent AIMessage with text content.
        # Skips pure tool-call messages (content="") and ToolMessages.
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content:
                return str(msg.content)
        return "(no response)"

    def _format_conversation(self, messages: list[BaseMessage]) -> str:
        lines: list[str] = []
        for msg in messages:
            if isinstance(msg, HumanMessage):
                lines.append(f"User: {msg.content}")
            elif isinstance(msg, AIMessage) and msg.content:
                lines.append(f"Assistant: {msg.content}")
        return "\n".join(lines)

    # ── Graph compilation ─────────────────────────────────────────────────────

    async def build(self) -> CompiledStateGraph:
        builder = StateGraph(AgentState)

        builder.add_node("worker", self.worker)
        # Convert any tool exception (including Playwright/network errors) into a
        # ToolMessage so the worker can recover instead of crashing the graph.
        builder.add_node(
            "tools",
            ToolNode(tools=self.tools, handle_tool_errors=lambda e: f"Tool error: {e}"),
        )
        builder.add_node("evaluator", self.evaluator)

        builder.add_edge(START, "worker")
        builder.add_conditional_edges(
            "worker",
            self.worker_router,
            {"tools": "tools", "evaluator": "evaluator"},
        )
        builder.add_edge("tools", "worker")
        builder.add_conditional_edges(
            "evaluator",
            self.evaluation_router,
            {"worker": "worker", "end": END},
        )

        return builder.compile()
