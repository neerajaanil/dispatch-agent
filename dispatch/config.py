import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Optional

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_BASE_DIR = Path(__file__).resolve().parent.parent


class DispatchConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="DISPATCH_",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    openai_api_key: str = Field(alias="OPENAI_API_KEY")
    worker_model: str = "gpt-4o-mini"
    evaluator_model: str = "gpt-4o-mini"
    max_iterations: int = Field(default=10, ge=1, le=50)

    # Tool toggles
    enable_browser: bool = True
    headless_browser: bool = True
    enable_file_tools: bool = True
    enable_code_execution: bool = True
    enable_search: bool = False
    enable_notifications: bool = False

    # Pushover (required only when enable_notifications=True)
    pushover_user: Optional[str] = None
    pushover_token: Optional[str] = None

    # Serper (required only when enable_search=True)
    serper_api_key: Optional[str] = Field(default=None, alias="SERPER_API_KEY")

    # Paths
    sandbox_dir: Path = _BASE_DIR / "sandbox"
    log_dir: Path = _BASE_DIR / "logs"

    @model_validator(mode="after")
    def _validate_optional_deps(self) -> "DispatchConfig":
        if self.enable_notifications and not (self.pushover_user and self.pushover_token):
            raise ValueError(
                "DISPATCH_PUSHOVER_USER and DISPATCH_PUSHOVER_TOKEN are required "
                "when DISPATCH_ENABLE_NOTIFICATIONS=true"
            )
        if self.enable_search and not self.serper_api_key:
            raise ValueError("SERPER_API_KEY is required when DISPATCH_ENABLE_SEARCH=true")
        return self


def setup_logging(config: DispatchConfig) -> None:
    config.log_dir.mkdir(parents=True, exist_ok=True)
    config.sandbox_dir.mkdir(parents=True, exist_ok=True)

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    file_handler = RotatingFileHandler(
        config.log_dir / "dispatch.log",
        maxBytes=10 * 1024 * 1024,
        backupCount=5,
        encoding="utf-8",
    )
    file_handler.setFormatter(fmt)
    file_handler.setLevel(logging.DEBUG)

    stream_handler = logging.StreamHandler(sys.stderr)
    stream_handler.setFormatter(fmt)
    stream_handler.setLevel(logging.INFO)

    root = logging.getLogger("dispatch")
    root.setLevel(logging.DEBUG)
    root.addHandler(file_handler)
    root.addHandler(stream_handler)
