"""Dispatch — Autonomous AI Task Engine.

Dispatch tasks. AI handles the rest.

    from dispatch import DispatchAgent, DispatchConfig

    async with DispatchAgent() as agent:
        history = await agent.run(
            message="Find the latest news on LangGraph",
            success_criteria="3 bullet points with source links",
            history=[],
        )
"""

from dispatch.agent import DispatchAgent
from dispatch.config import DispatchConfig

__version__ = "0.1.0"
__all__ = ["DispatchAgent", "DispatchConfig"]
