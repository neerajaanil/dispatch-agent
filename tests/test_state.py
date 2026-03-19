import pytest
from pydantic import ValidationError

from dispatch.state import EvaluatorOutput, TaskRequest


def test_evaluator_output_valid() -> None:
    out = EvaluatorOutput(
        feedback="Good answer.",
        success_criteria_met=True,
        user_input_needed=False,
    )
    assert out.success_criteria_met is True
    assert out.user_input_needed is False


def test_evaluator_output_requires_all_fields() -> None:
    with pytest.raises(ValidationError):
        EvaluatorOutput(feedback="oops")  # type: ignore[call-arg]


def test_task_request_default_criteria() -> None:
    req = TaskRequest(message="Hello")
    assert "clear" in req.success_criteria.lower()


def test_task_request_initial_state_structure() -> None:
    req = TaskRequest(message="Do something", success_criteria="It should work")
    state = req.initial_state()

    assert state["messages"] == "Do something"
    assert state["success_criteria"] == "It should work"
    assert state["feedback_on_work"] is None
    assert state["success_criteria_met"] is False
    assert state["user_input_needed"] is False
    assert state["iteration_count"] == 0
