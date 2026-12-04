"""Offline tests for Gemini settings, retries, pacing and client construction."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import warnings
from unittest.mock import MagicMock

import httpx
import pytest
import tenacity.nap
from google.genai import _api_client as genai_api_client
from google.genai import errors as genai_errors
from google.genai._api_client import retry_args
from langchain_core.messages import HumanMessage
from tenacity import Retrying, wait_none

from neural_network_doctor.utils import gemini


@pytest.fixture
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    for name in (
        "GOOGLE_API_KEY", "GEMINI_MODEL", "GEMINI_TEMPERATURE",
        "GEMINI_TIMEOUT_SECONDS", "GEMINI_MAX_RETRIES", "GEMINI_REQUESTS_PER_MINUTE",
    ):
        monkeypatch.delenv(name, raising=False)
    return tmp_path / "absent.env"


def test_missing_or_placeholder_key_raises_safe_error(
    isolated_settings: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for value in (None, "", "your_gemini_api_key_here"):
        if value is None:
            monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        else:
            monkeypatch.setenv("GOOGLE_API_KEY", value)
        with pytest.raises(gemini.GeminiConfigurationError, match="GOOGLE_API_KEY is missing"):
            gemini.load_gemini_config(isolated_settings)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("GEMINI_MODEL", "not-a-gemini-model"),
        ("GEMINI_MODEL", ""),
        ("GEMINI_TEMPERATURE", "nan"),
        ("GEMINI_TEMPERATURE", "2.1"),
        ("GEMINI_TIMEOUT_SECONDS", "0"),
        ("GEMINI_TIMEOUT_SECONDS", "infinite"),
        ("GEMINI_MAX_RETRIES", "-1"),
        ("GEMINI_MAX_RETRIES", "3"),
        ("GEMINI_MAX_RETRIES", "two"),
        ("GEMINI_REQUESTS_PER_MINUTE", "-1"),
        ("GEMINI_REQUESTS_PER_MINUTE", "fast"),
    ],
)
def test_invalid_settings_are_rejected(
    isolated_settings: Path, monkeypatch: pytest.MonkeyPatch,
    name: str, value: str,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-only-key")
    monkeypatch.setenv(name, value)
    with pytest.raises(gemini.GeminiConfigurationError, match=name):
        gemini.load_gemini_config(isolated_settings)


def test_project_env_file_and_process_precedence(
    tmp_path: Path, isolated_settings: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = tmp_path / "local.env"
    env_file.write_text(
        "GOOGLE_API_KEY=test-file-key\nGEMINI_MODEL=gemini-3.5-flash-lite\n"
        "GEMINI_TEMPERATURE=0.4\nGEMINI_TIMEOUT_SECONDS=12\nGEMINI_MAX_RETRIES=1\n",
        encoding="utf-8",
    )
    settings = gemini.load_gemini_config(env_file)
    assert settings.api_key.get_secret_value() == "test-file-key"
    assert settings.temperature == 0.4
    assert settings.timeout_seconds == 12
    assert settings.retry_count == 1
    assert "test-file-key" not in repr(settings)

    monkeypatch.setenv("GOOGLE_API_KEY", "test-process-key")
    assert gemini.load_gemini_config(env_file).api_key.get_secret_value() == "test-process-key"


def test_client_factory_passes_validated_options_without_invoking_model(
    isolated_settings: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-only-key")
    settings = gemini.load_gemini_config(isolated_settings)
    fake_class = MagicMock()
    monkeypatch.setattr(gemini, "ChatGoogleGenerativeAI", fake_class)
    assert fake_class.call_count == 0
    client = gemini.create_gemini_client(settings)
    assert client is fake_class.return_value
    fake_class.assert_called_once()
    kwargs = fake_class.call_args.kwargs
    assert kwargs["model"] == "gemini-3.5-flash-lite"
    # Gemini 3.5 Flash-Lite uses fixed sampling, so temperature is not sent.
    assert "temperature" not in kwargs
    assert kwargs["request_timeout"] == 30
    assert kwargs["max_retries"] == 2
    assert "retries" not in kwargs
    assert kwargs["vertexai"] is False
    assert kwargs["api_key"].get_secret_value() == "test-only-key"
    fake_class.return_value.invoke.assert_not_called()


@pytest.mark.parametrize(
    ("retry_count", "sdk_attempts"),
    [("0", 1), ("1", 2), ("2", 3)],
)
def test_retry_setting_reaches_sdk_as_total_attempts_without_api_call(
    isolated_settings: Path,
    monkeypatch: pytest.MonkeyPatch,
    retry_count: str,
    sdk_attempts: int,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "offline-test-key")
    monkeypatch.setenv("GEMINI_MAX_RETRIES", retry_count)
    settings = gemini.load_gemini_config(isolated_settings)
    client = gemini.create_gemini_client(settings)

    # Build the request configuration without invoking the model. The
    # installed integration forwards this option to Google SDK retry options.
    request = client._prepare_request([HumanMessage(content="offline test")])
    assert settings.retry_count == int(retry_count)
    assert client.max_retries == sdk_attempts
    assert request["config"].http_options.retry_options.attempts == sdk_attempts

    retry_kwargs = retry_args(request["config"].http_options.retry_options)
    retry_kwargs["wait"] = wait_none()
    attempts = 0

    def transient_failure() -> None:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectError("offline simulated failure")

    with pytest.raises(httpx.ConnectError, match="offline simulated failure"):
        Retrying(**retry_kwargs)(transient_failure)
    assert attempts == sdk_attempts


def test_temperature_is_sent_only_to_models_that_accept_it(
    isolated_settings: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-only-key")
    monkeypatch.setenv("GEMINI_TEMPERATURE", "0.4")
    fake_class = MagicMock()
    monkeypatch.setattr(gemini, "ChatGoogleGenerativeAI", fake_class)

    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    assert gemini.uses_fixed_sampling("gemini-2.5-flash") is False
    gemini.create_gemini_client(gemini.load_gemini_config(isolated_settings))
    assert fake_class.call_args.kwargs["temperature"] == 0.4

    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    assert gemini.uses_fixed_sampling("gemini-3.5-flash-lite") is True
    gemini.create_gemini_client(gemini.load_gemini_config(isolated_settings))
    assert "temperature" not in fake_class.call_args.kwargs


def test_default_model_request_builds_without_sampling_warning(
    isolated_settings: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "offline-test-key")
    client = gemini.create_gemini_client(gemini.load_gemini_config(isolated_settings))
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        request = client._prepare_request([HumanMessage(content="offline test")])
    assert request["config"].temperature is None


def _offline_sdk(monkeypatch: pytest.MonkeyPatch, failures: list[Exception]) -> list[int]:
    """Replace one HTTP round trip inside the real SDK; keep its retry policy."""
    calls: list[int] = []
    body = json.dumps({
        "candidates": [{"content": {"role": "model", "parts": [{"text": "recovered"}]},
                        "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 1, "totalTokenCount": 4},
    })

    def request_once(self, http_request, stream=False):
        calls.append(1)
        if len(calls) <= len(failures):
            raise failures[len(calls) - 1]
        return genai_api_client.HttpResponse(headers={}, response_stream=[body])

    monkeypatch.setattr(genai_api_client.BaseApiClient, "_request_once", request_once)
    monkeypatch.setattr(tenacity.nap.time, "sleep", lambda seconds: None)
    return calls


def _unavailable() -> genai_errors.ServerError:
    return genai_errors.ServerError(
        503, {"error": {"code": 503, "status": "UNAVAILABLE", "message": "overloaded"}},
    )


def test_transient_503_is_retried_inside_one_metered_invocation(
    isolated_settings: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.live_doctor_4_agents import InvocationMeter, MeteredClient, install_retry_counter

    monkeypatch.setenv("GOOGLE_API_KEY", "offline-test-key")
    monkeypatch.setenv("GEMINI_REQUESTS_PER_MINUTE", "0")  # no pacing delay offline
    monkeypatch.setenv("GEMINI_MAX_RETRIES", "2")
    calls = _offline_sdk(monkeypatch, [_unavailable()])
    sdk_logger = logging.getLogger(gemini.SDK_RETRY_LOGGER)
    monkeypatch.setattr(sdk_logger, "handlers", [])
    monkeypatch.setattr(sdk_logger, "propagate", True)
    counter = install_retry_counter()
    meter = InvocationMeter(1)
    client = MeteredClient(
        gemini.create_gemini_client(gemini.load_gemini_config(isolated_settings)), meter, "diagnosis",
    )

    reply = client.invoke([HumanMessage(content="offline test")])

    assert reply.content == "recovered"
    assert len(calls) == 2          # one failed HTTP attempt, one successful retry
    assert meter.count == 1         # the invocation budget is charged once
    assert counter.count == 1       # the retry is reported
    assert meter.failures == []


def test_retries_stop_at_configured_limit_and_surface_the_error(
    isolated_settings: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "offline-test-key")
    monkeypatch.setenv("GEMINI_REQUESTS_PER_MINUTE", "0")  # no pacing delay offline
    monkeypatch.setenv("GEMINI_MAX_RETRIES", "1")
    calls = _offline_sdk(monkeypatch, [_unavailable(), _unavailable(), _unavailable()])
    client = gemini.create_gemini_client(gemini.load_gemini_config(isolated_settings))
    with pytest.raises(Exception):
        client.invoke([HumanMessage(content="offline test")])
    assert len(calls) == 2  # initial request + one retry, then the error propagates


def test_invalid_request_400_is_not_retried(
    isolated_settings: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "offline-test-key")
    monkeypatch.setenv("GEMINI_REQUESTS_PER_MINUTE", "0")  # no pacing delay offline
    monkeypatch.setenv("GEMINI_MAX_RETRIES", "2")
    bad_request = genai_errors.ClientError(
        400, {"error": {"code": 400, "status": "INVALID_ARGUMENT", "message": "bad"}},
    )
    calls = _offline_sdk(monkeypatch, [bad_request])
    client = gemini.create_gemini_client(gemini.load_gemini_config(isolated_settings))
    with pytest.raises(Exception):
        client.invoke([HumanMessage(content="offline test")])
    assert len(calls) == 1


def test_client_constructor_failure_has_no_secret_in_error(
    isolated_settings: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test-secret-to-hide")
    settings = gemini.load_gemini_config(isolated_settings)
    monkeypatch.setattr(gemini, "ChatGoogleGenerativeAI", MagicMock(
        side_effect=RuntimeError("test-secret-to-hide")
    ))
    with pytest.raises(gemini.GeminiConfigurationError) as caught:
        gemini.create_gemini_client(settings)
    assert "test-secret-to-hide" not in str(caught.value)


def test_requests_are_paced_by_one_limiter_shared_across_agent_clients(
    isolated_settings: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "offline-test-key")
    settings = gemini.load_gemini_config(isolated_settings)
    assert settings.requests_per_minute == 10  # conservative default
    diagnosis = gemini.create_gemini_client(settings)
    evaluation = gemini.create_gemini_client(settings)
    assert diagnosis.rate_limiter is not None
    assert diagnosis.rate_limiter is evaluation.rate_limiter  # bounds the total rate
    monkeypatch.setenv("GEMINI_REQUESTS_PER_MINUTE", "0")
    assert gemini.create_gemini_client(gemini.load_gemini_config(isolated_settings)).rate_limiter is None


def test_shared_limiter_actually_delays_back_to_back_requests() -> None:
    import time

    limiter = gemini.shared_rate_limiter(600.0)  # 10 per second
    assert gemini.shared_rate_limiter(600.0) is limiter
    assert gemini.shared_rate_limiter(0) is None
    started = time.monotonic()
    for _ in range(3):
        limiter.acquire()
    assert time.monotonic() - started >= 0.18  # at least two 0.1 s intervals
