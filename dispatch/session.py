import logging
from typing import Optional

from dispatch.agent import DispatchAgent
from dispatch.config import DispatchConfig

logger = logging.getLogger(__name__)


class SessionManager:
    """Manages per-user DispatchAgent instances.

    Each Gradio session gets its own agent with its own browser, memory, and
    session ID. SessionManager ensures resources are cleaned up on reset or exit.
    """

    def __init__(self, config: Optional[DispatchConfig] = None) -> None:
        self._config = config or DispatchConfig()
        self._sessions: dict[str, DispatchAgent] = {}

    async def get_or_create(self, session_id: str) -> DispatchAgent:
        if session_id not in self._sessions:
            agent = await DispatchAgent(config=self._config).initialize()
            self._sessions[session_id] = agent
            logger.info("New session created: %s (total=%d)", session_id, len(self._sessions))
        return self._sessions[session_id]

    async def reset(self, session_id: str) -> DispatchAgent:
        """Tear down the existing session and create a fresh one."""
        await self.cleanup(session_id)
        return await self.get_or_create(session_id)

    async def cleanup(self, session_id: str) -> None:
        agent = self._sessions.pop(session_id, None)
        if agent:
            await agent.close()
            logger.info("Session cleaned up: %s (remaining=%d)", session_id, len(self._sessions))

    async def cleanup_all(self) -> None:
        for session_id in list(self._sessions):
            await self.cleanup(session_id)
        logger.info("All sessions cleaned up")
