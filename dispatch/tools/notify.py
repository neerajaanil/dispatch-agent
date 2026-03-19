import logging
from typing import Type

import requests
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

_PUSHOVER_URL = "https://api.pushover.net/1/messages.json"


class _PushoverInput(BaseModel):
    message: str = Field(description="The notification message to send to the user's device.")


class PushoverTool(BaseTool):
    name: str = "send_push_notification"
    description: str = (
        "Send a push notification to the user's phone or device. "
        "Use this to surface important results or to alert the user that a long task is done."
    )
    args_schema: Type[BaseModel] = _PushoverInput

    pushover_user: str
    pushover_token: str

    def _run(self, message: str) -> str:
        response = requests.post(
            _PUSHOVER_URL,
            data={"token": self.pushover_token, "user": self.pushover_user, "message": message},
            timeout=10,
        )
        response.raise_for_status()
        logger.info("Push notification sent: %s", message[:80])
        return "Notification sent successfully."

    async def _arun(self, message: str) -> str:
        return self._run(message)


def build_notify_tool(pushover_user: str, pushover_token: str) -> PushoverTool:
    logger.info("Pushover notification tool initialised")
    return PushoverTool(pushover_user=pushover_user, pushover_token=pushover_token)
