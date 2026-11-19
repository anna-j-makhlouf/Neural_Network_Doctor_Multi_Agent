"""Opt-in, allowlisted metadata for Gemini transport failures.

Never format exception messages, response bodies, headers, or arbitrary provider
details. Google client errors may wrap a structured SDK APIError as ``__cause__``.
"""

from __future__ import annotations

import re

import httpx
from google.genai.errors import APIError
from langchain_google_genai.chat_models import (
    ChatGoogleGenerativeAIError, GoogleAPIError, GoogleAuthenticationError,
    GoogleInvalidRequestError, GoogleModelNotFoundError,
    GooglePermissionDeniedError, GoogleRateLimitError,
)


_SAFE_STATUS = frozenset({
    "ABORTED", "CANCELLED", "DEADLINE_EXCEEDED", "INTERNAL",
    "INVALID_ARGUMENT", "NOT_FOUND", "PERMISSION_DENIED",
    "RESOURCE_EXHAUSTED", "UNAUTHENTICATED", "UNAVAILABLE",
})
_AGENTS = frozenset({"Diagnosis", "Research", "Modification", "Evaluation"})
_CLASS_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,79}\Z")


def _sdk_error(error: Exception) -> APIError | None:
    if isinstance(error, APIError):
        return error
    cause = error.__cause__
    return cause if isinstance(cause, APIError) else None


def _http_status(error: Exception) -> int | None:
    sdk = _sdk_error(error)
    if sdk is not None and type(sdk.code) is int and 100 <= sdk.code <= 599:
        return sdk.code
    if isinstance(error, httpx.HTTPStatusError):
        status = error.response.status_code
        return status if type(status) is int and 100 <= status <= 599 else None
    return None


def _category(error: Exception, status: int | None) -> str:
    sdk = _sdk_error(error)
    if sdk is not None and type(sdk.status) is str and sdk.status in _SAFE_STATUS:
        return sdk.status
    if isinstance(error, GoogleAuthenticationError):
        return "UNAUTHENTICATED"
    if isinstance(error, GooglePermissionDeniedError):
        return "PERMISSION_DENIED"
    if isinstance(error, GoogleRateLimitError):
        return "RESOURCE_EXHAUSTED"
    if isinstance(error, GoogleModelNotFoundError):
        return "NOT_FOUND"
    if isinstance(error, GoogleInvalidRequestError):
        return "INVALID_ARGUMENT"
    if isinstance(error, (TimeoutError, httpx.TimeoutException)):
        return "TIMEOUT"
    if status is not None and 500 <= status <= 599:
        return "SERVER_ERROR"
    if isinstance(error, GoogleAPIError):
        return "SERVER_ERROR"
    if isinstance(error, ChatGoogleGenerativeAIError):
        return "PROVIDER_ERROR"
    return "UNKNOWN"


def _retryable(error: Exception, status: int | None) -> str:
    if status is not None:
        if status in (408, 429) or 500 <= status <= 599 and status != 501:
            return "yes"
        return "no"
    if isinstance(error, (GoogleRateLimitError, GoogleAPIError, TimeoutError, httpx.TimeoutException)):
        return "yes"
    if isinstance(error, (
        GoogleAuthenticationError, GooglePermissionDeniedError,
        GoogleInvalidRequestError, GoogleModelNotFoundError,
    )):
        return "no"
    return "unknown"


def safe_api_diagnostic(agent: str, error: Exception) -> str:
    """Return bounded class/status/category metadata only, never provider prose."""
    if agent not in _AGENTS:
        raise ValueError("Unknown agent")
    name = type(error).__name__
    if not _CLASS_NAME.fullmatch(name):
        name = "UnknownException"
    status = _http_status(error)
    return (
        f"API diagnostic: agent={agent}; exception={name}; "
        f"http_status={status if status is not None else 'unknown'}; "
        f"category={_category(error, status)}; retryable={_retryable(error, status)}"
    )


def api_failure_message(
    production_message: str, agent: str, error: Exception, *, enabled: bool,
) -> str:
    """Keep production errors identical unless the caller opts into metadata."""
    if not enabled:
        return production_message
    return f"{production_message} {safe_api_diagnostic(agent, error)}"
