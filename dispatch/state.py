from typing import Annotated, Any, Optional

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel
from typing_extensions import TypedDict


class AgentState(TypedDict):
    # add_messages is a reducer: new messages are appended rather than replaced.
    # This keeps the full conversation history intact across graph cycles.
    messages: Annotated[list[BaseMessage], add_messages]
    success_criteria: str
    feedback_on_work: Optional[str]
    success_criteria_met: bool
    user_input_needed: bool
    iteration_count: int


class EvaluatorOutput(BaseModel):
    feedback: str
    success_criteria_met: bool
    user_input_needed: bool


class TaskRequest(BaseModel):
    message: str
    success_criteria: str = "The answer should be clear, accurate, and complete."

    def initial_state(self) -> dict[str, Any]:
        return {
            "messages": self.message,
            "success_criteria": self.success_criteria,
            "feedback_on_work": None,
            "success_criteria_met": False,
            "user_input_needed": False,
            "iteration_count": 0,
        }
