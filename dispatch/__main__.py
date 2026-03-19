"""CLI entry point: `dispatch` or `python -m dispatch`."""

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="dispatch",
        description="Dispatch — Autonomous AI Task Engine",
    )
    parser.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=["run"],
        help="Command to execute (default: run)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host to bind the Gradio server (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port for the Gradio server (default: 7860)",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        help="Create a public Gradio share link",
    )
    args = parser.parse_args()

    if args.command == "run":
        # Import here so CLI startup is fast even if dependencies are missing
        from dotenv import load_dotenv

        load_dotenv(override=True)

        import gradio as gr

        from dispatch.config import DispatchConfig, setup_logging
        from dispatch.session import SessionManager
        from dispatch.ui import build_ui

        config = DispatchConfig()
        setup_logging(config)

        manager = SessionManager(config=config)
        ui = build_ui(manager)

        ui.launch(
            server_name=args.host,
            server_port=args.port,
            share=args.share,
            inbrowser=True,
            theme=gr.themes.Default(primary_hue="blue", neutral_hue="slate"),
        )
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
