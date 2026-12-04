"""Validated, reusable Gemini Developer API configuration and client factory."""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
import threading

from dotenv import load_dotenv
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, ConfigDict, Field, SecretStr

try:  # The integration's own list of models that ignore sampling parameters.
    from langchain_google_genai.chat_models import (
        _uses_fixed_sampling_and_disallows_prefill as _library_fixed_sampling,
    )
except ImportError:  # pragma: no cover - older/newer integration layouts
    _library_fixed_sampling = None


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL = "gemini-3.5-flash-lite"
_MODEL_NAME = re.compile(r"gemini-[a-z0-9][a-z0-9.-]*\Z")
# Logger used by the Google GenAI SDK when it sleeps before a retry.
SDK_RETRY_LOGGER = "google_genai._api_client"


def uses_fixed_sampling(model: str) -> bool:
    """True when the model ignores temperature (e.g. gemini-3.5-flash-lite).

    Delegates to langchain-google-genai so this stays in step with the
    integration that actually builds the request.
    """
    if _library_fixed_sampling is None:
        return False
    try:
        return bool(_library_fixed_sampling(model))
    except Exception:
        return False


class GeminiConfigurationError(ValueError):
    """A safe, credential-free explanation of an invalid Gemini setting."""


class GeminiConfig(BaseModel):
    """Validated settings; Pydantic masks the key in representations."""

    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    api_key: SecretStr
    model: str = Field(pattern=r"^gemini-[a-z0-9][a-z0-9.-]*$")
    temperature: float = Field(ge=0, le=2)
    timeout_seconds: float = Field(ge=1, le=120)
    retry_count: int = Field(ge=0, le=2)
    # Client-side pacing shared by all agents in this process; 0 disables it.
    requests_per_minute: float = Field(default=10, ge=0, le=1000)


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
    raw_retries = os.getenv("GEMINI_MAX_RETRIES", "1")
    try:
        retry_count = int(raw_retries)
    except (TypeError, ValueError):
        raise GeminiConfigurationError("GEMINI_MAX_RETRIES must be an integer from 0 to 2") from None
    if str(retry_count) != raw_retries or not 0 <= retry_count <= 2:
        raise GeminiConfigurationError("GEMINI_MAX_RETRIES must be an integer from 0 to 2")
    requests_per_minute = _float_setting(
        "GEMINI_REQUESTS_PER_MINUTE", "10", minimum=0, maximum=1000
    )
    return GeminiConfig(
        api_key=SecretStr(api_key),
        model=model,
        temperature=temperature,
        timeout_seconds=timeout_seconds,
        retry_count=retry_count,
        requests_per_minute=requests_per_minute,
    )


_RATE_LIMITERS: dict[float, InMemoryRateLimiter] = {}
_RATE_LIMITER_LOCK = threading.Lock()


def shared_rate_limiter(requests_per_minute: float) -> InMemoryRateLimiter | None:
    """One limiter per pace, shared by every client in the process.

    Each agent builds its own client, so a per-client limiter would not bound
    the total request rate. Gemini limits apply per project (RPM/TPM/RPD); a
    live 3-attempt run sending 18 calls in about two minutes hit HTTP 429.
    """
    if requests_per_minute <= 0:
        return None
    with _RATE_LIMITER_LOCK:
        limiter = _RATE_LIMITERS.get(requests_per_minute)
        if limiter is None:
            limiter = InMemoryRateLimiter(
                requests_per_second=requests_per_minute / 60,
                check_every_n_seconds=0.1, max_bucket_size=1,
            )
            _RATE_LIMITERS[requests_per_minute] = limiter
        return limiter


def create_gemini_client(config: GeminiConfig | None = None) -> ChatGoogleGenerativeAI:
    """Construct a LangChain chat model without issuing an API request.

    Retries are performed by the Google GenAI SDK inside a single ``invoke``:
    only HTTP 408/429/500/502/503/504 and transient connection errors are
    retried, with exponential backoff and jitter. Authentication, permission,
    invalid-request and not-found errors are never retried.
    """
    settings = config if config is not None else load_gemini_config()
    options: dict[str, object] = {}
    limiter = shared_rate_limiter(settings.requests_per_minute)
    if limiter is not None:
        options["rate_limiter"] = limiter
    if not uses_fixed_sampling(settings.model):
        # Gemini 3.5 Flash-Lite and similar models ignore temperature; sending
        # it only produces a warning, and future models may reject it.
        options["temperature"] = settings.temperature
    try:
        return ChatGoogleGenerativeAI(
            model=settings.model,
            api_key=settings.api_key,
            request_timeout=settings.timeout_seconds,
            # The installed integration passes max_retries to SDK 'attempts'.
            # One initial request plus the configured number of retries.
            max_retries=settings.retry_count + 1,
            vertexai=False,
            **options,
        )
    except Exception:
        raise GeminiConfigurationError(
            "Gemini client initialization failed. Check the model and settings."
        ) from None
