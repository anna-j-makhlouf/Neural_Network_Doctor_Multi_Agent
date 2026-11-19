"""No-network checks for opt-in, allowlisted Gemini failure metadata."""

from __future__ import annotations

import httpx
import pytest
from google.genai.errors import ClientError
from langchain_google_genai.chat_models import (
    GoogleAPIError, GoogleAuthenticationError, GoogleRateLimitError,
)

from neural_network_doctor.utils.api_diagnostics import (
    api_failure_message, safe_api_diagnostic,
)


def test_server_error_exposes_only_safe_metadata_when_opted_in() -> None:
    error = GoogleAPIError(
        code=503,
        response_json={
            "error": {"status": "UNAVAILABLE", "message": "secret key and prompt"},
            "details": "private raw provider response",
        },
        response=None,
    )
    production = "Gemini service is temporarily unavailable. Try again later."
    assert api_failure_message(production, "Diagnosis", error, enabled=False) == production
    output = api_failure_message(production, "Diagnosis", error, enabled=True)
    assert output == (
        production + " API diagnostic: agent=Diagnosis; exception=GoogleAPIError; "
        "http_status=503; category=UNAVAILABLE; retryable=yes"
    )
    assert "secret" not in output and "private" not in output


def test_wrapped_client_error_uses_numeric_code_without_message_or_body() -> None:
    cause = ClientError(
        429, {"error": {"status": "RESOURCE_EXHAUSTED", "message": "api-key=private"}},
        None,
    )
    error = GoogleRateLimitError("raw provider message contains prompt")
    error.__cause__ = cause
    result = safe_api_diagnostic("Research", error)
    assert result == (
        "API diagnostic: agent=Research; exception=GoogleRateLimitError; "
        "http_status=429; category=RESOURCE_EXHAUSTED; retryable=yes"
    )
    assert "private" not in result and "prompt" not in result


def test_unknown_provider_status_is_not_echoed_and_retryability_is_conservative() -> None:
    error = GoogleAPIError(
        code=501, response_json={"status": "MY_SECRET_PROVIDER_STATUS", "message": "secret"},
        response=None,
    )
    result = safe_api_diagnostic("Modification", error)
    assert "http_status=501" in result
    assert "category=SERVER_ERROR" in result
    assert "retryable=no" in result
    assert "MY_SECRET" not in result and "secret" not in result


def test_timeout_and_authentication_have_safe_categories() -> None:
    timeout = safe_api_diagnostic("Evaluation", httpx.ReadTimeout("secret"))
    assert "exception=ReadTimeout" in timeout
    assert "http_status=unknown; category=TIMEOUT; retryable=yes" in timeout
    auth = safe_api_diagnostic("Diagnosis", GoogleAuthenticationError("secret"))
    assert "http_status=unknown; category=UNAUTHENTICATED; retryable=no" in auth
    assert "secret" not in timeout + auth


def test_status_cannot_be_injected_through_boolean_or_unapproved_text() -> None:
    error = GoogleAPIError(
        code=0, response_json={"status": "UNAVAILABLE\nGOOGLE_API_KEY=private"}, response=None,
    )
    result = safe_api_diagnostic("Diagnosis", error)
    assert "http_status=unknown" in result
    assert "category=SERVER_ERROR" in result
    assert "private" not in result
    with pytest.raises(ValueError, match="Unknown agent"):
        safe_api_diagnostic("Diagnosis\nsecret", error)
