"""Validated, reusable Gemini Developer API configuration and client factory."""

from __future__ import annotations

import math
import os
from pathlib import Path
import re

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ConfigDict, Field, SecretStr


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = "gemini-3.5-flash-lite"
_MODEL_NAME = re.compile(r"gemini-[a-z0-9][a-z0-9.-]*\Z")


class GeminiConfigurationError(ValueError):
    """A safe, credential-free explanation of an invalid Gemini setting."""


class GeminiConfig(BaseModel):
    """Validated settings; Pydantic masks the key in representations."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    api_key: SecretStr
    model: str = Field(pattern=r"^gemini-[a-z0-9][a-z0-9.-]*$")
    temperature: float = Field(ge=0, le=2)
    timeout_seconds: float = Field(ge=1, le=120)
    max_attempts: int = Field(ge=1, le=3)


def _float_setting(name: str, default: str, *, minimum: float, maximum: float) -> float:
    raw = os.getenv(name, default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise GeminiConfigurationError(f"{name} must be a number") from None
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise GeminiConfigurationError(
            f"{name} must be between {minimum:g} and {maximum:g}"
        )
    return value


def load_gemini_config(env_path: Path | None = None) -> GeminiConfig:
    """Read process variables, filling missing ones from the project-local .env."""
    load_dotenv(env_path if env_path is not None else PROJECT_ROOT / ".env", override=False)
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise GeminiConfigurationError(
            "GOOGLE_API_KEY is missing. Set it in the environment or project .env."
        )

    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL).strip()
    if not _MODEL_NAME.fullmatch(model):
        raise GeminiConfigurationError("GEMINI_MODEL must be a Gemini model identifier")
    temperature = _float_setting("GEMINI_TEMPERATURE", "0.2", minimum=0, maximum=2)
    timeout_seconds = _float_setting(
        "GEMINI_TIMEOUT_SECONDS", "30", minimum=1, maximum=120
    )
    raw_attempts = os.getenv("GEMINI_MAX_RETRIES", "2")
    try:
        max_attempts = int(raw_attempts)
    except (TypeError, ValueError):
        raise GeminiConfigurationError("GEMINI_MAX_RETRIES must be an integer from 1 to 3") from None
    if str(max_attempts) != raw_attempts or not 1 <= max_attempts <= 3:
        raise GeminiConfigurationError("GEMINI_MAX_RETRIES must be an integer from 1 to 3")
    return GeminiConfig(
        api_key=SecretStr(api_key),
        model=model,
        temperature=temperature,
        timeout_seconds=timeout_seconds,
        max_attempts=max_attempts,
    )


def create_gemini_client(config: GeminiConfig | None = None) -> ChatGoogleGenerativeAI:
    """Construct a LangChain chat model without issuing an API request."""
    settings = config if config is not None else load_gemini_config()
    try:
        return ChatGoogleGenerativeAI(
            model=settings.model,
            api_key=settings.api_key,
            temperature=settings.temperature,
            request_timeout=settings.timeout_seconds,
            retries=settings.max_attempts,
            vertexai=False,
        )
    except Exception:
        raise GeminiConfigurationError(
            "Gemini client initialization failed. Check the model and settings."
        ) from None
