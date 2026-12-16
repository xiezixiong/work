"""Read an OpenAI-compatible endpoint from ``.env``."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PLACEHOLDERS = {"", "sk-xxx", "<your-api-key>", "your-api-key"}


@dataclass(frozen=True)
class ModelSettings:
    api_key: str
    base_url: str | None
    model: str
    summary_model: str
    temperature: float


def load_model_settings(env_file: Path | None = None) -> ModelSettings:
    path = Path(env_file) if env_file else PROJECT_ROOT / ".env"
    load_dotenv(path, override=True)

    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if api_key in PLACEHOLDERS:
        raise SystemExit(
            f"还没有配置 API Key。请打开 {path}，填写 OPENAI_API_KEY"
            "（以及 OPENAI_BASE_URL / OPENAI_MODEL）后重新运行。"
        )

    base_url = (os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE") or "").strip()
    model = (os.getenv("OPENAI_MODEL") or "gpt-4o-mini").strip()
    summary_model = (os.getenv("OPENAI_SUMMARY_MODEL") or "").strip() or model
    temperature = float(os.getenv("OPENAI_TEMPERATURE") or "0")

    return ModelSettings(
        api_key=api_key,
        base_url=base_url or None,
        model=model,
        summary_model=summary_model,
        temperature=temperature,
    )


def build_chat_models(settings: ModelSettings) -> tuple[BaseChatModel, BaseChatModel]:
    def make(name: str) -> BaseChatModel:
        kwargs: dict = {
            "model": name,
            "api_key": settings.api_key,
            "temperature": settings.temperature,
            "max_retries": 2,
            "timeout": 120,
        }
        if settings.base_url:
            kwargs["base_url"] = settings.base_url
        return ChatOpenAI(**kwargs)

    primary = make(settings.model)
    if settings.summary_model == settings.model:
        return primary, primary
    return primary, make(settings.summary_model)
