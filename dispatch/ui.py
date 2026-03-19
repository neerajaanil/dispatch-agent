import asyncio
import logging
from uuid import uuid4

import gradio as gr

from dispatch.session import SessionManager

logger = logging.getLogger(__name__)


def build_ui(session_manager: SessionManager) -> gr.Blocks:
    """Construct the Gradio Blocks interface wired to SessionManager."""

    async def process(
        message: str,
        success_criteria: str,
        history: list[dict[str, str]],
        session_id: str,
    ) -> tuple[list[dict[str, str]], str, str]:
        if not message.strip():
            return history, message, success_criteria

        agent = await session_manager.get_or_create(session_id)
        updated = await agent.run(message, success_criteria, history)
        return updated, "", success_criteria

    async def reset(session_id: str) -> tuple[list[dict[str, str]], str, str, str]:
        await session_manager.reset(session_id)
        new_id = str(uuid4())
        logger.info("UI reset: old=%s new=%s", session_id, new_id)
        return [], "", "", new_id

    def new_session_id() -> str:
        return str(uuid4())

    with gr.Blocks(title="Dispatch — Autonomous AI Task Engine") as ui:
        gr.Markdown(
            """# Dispatch
**Autonomous AI Task Engine** — describe a task, set your success criteria, and let the agent handle the rest."""
        )

        session_id = gr.State(new_session_id)

        chatbot = gr.Chatbot(
            label="Agent",
            height=460,
            buttons=["copy"],
            avatar_images=(None, "https://api.dicebear.com/7.x/bottts/svg?seed=dispatch"),
        )

        with gr.Group():
            message = gr.Textbox(
                show_label=False,
                placeholder="Describe the task (e.g. 'Find the top 5 Python repos on GitHub today')",
                lines=2,
            )
            success_criteria = gr.Textbox(
                show_label=False,
                placeholder="Success criteria (e.g. 'Include repo name, stars, and a one-line description')",
                lines=1,
            )

        with gr.Row():
            reset_btn = gr.Button("New session", variant="stop", scale=1)
            go_btn = gr.Button("Dispatch", variant="primary", scale=3)

        # Wire up interactions
        submit_inputs = [message, success_criteria, chatbot, session_id]
        submit_outputs = [chatbot, message, success_criteria]

        go_btn.click(process, submit_inputs, submit_outputs)
        message.submit(process, submit_inputs, submit_outputs)

        reset_btn.click(
            reset,
            inputs=[session_id],
            outputs=[chatbot, message, success_criteria, session_id],
        )

    return ui
