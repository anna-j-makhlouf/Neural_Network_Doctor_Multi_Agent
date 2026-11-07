"""Offline tests for Gemini settings and the isolated LangGraph call."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
from unittest.mock import MagicMock

import httpx
import pytest
from google.genai._api_client import retry_args
from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai.chat_models import (
    GoogleAPIError,
    GoogleAuthenticationError,
    GoogleInvalidRequestError,
    GooglePermissionDeniedError,
    GoogleRateLimitError,
)
from tenacity import Retrying, wait_none

from neural_network_doctor.graph.gemini_workflow import (
    build_gemini_demo_graph,
    invoke_gemini_demo_graph,
)
from neural_network_doctor.graph.state import DoctorState
from neural_network_doctor.utils import gemini


@pytest.fixture
def isolated_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    for name in (
        "GOOGLE_API_KEY", "GEMINI_MODEL", "GEMINI_TEMPERATURE",
        "GEMINI_TIMEOUT_SECONDS", "GEMINI_MAX_RETRIES",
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
    assert kwargs["temperature"] == 0.2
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


def test_gemini_graph_uses_human_message_and_preserves_state() -> None:
    client = MagicMock()
    response = AIMessage(content="Validation accuracy measures generalization.", id="reply-1")
    client.invoke.return_value = response
    initial = DoctorState(
        model_ref="original.keras",
        dataset_ref="dataset-a",
        warnings=["Existing warning"],
        messages=[HumanMessage(content="First question", id="user-1"),
                  HumanMessage(content="Explain validation accuracy", id="user-2")],
    )
    factory = MagicMock(return_value=client)
    graph = build_gemini_demo_graph(factory)
    factory.assert_not_called()
    client.invoke.assert_not_called()
    result = DoctorState.model_validate(graph.invoke(initial))
    factory.assert_called_once()
    assert result.stage == "finished"
    assert result.errors == []
    assert [type(message) for message in result.messages] == [HumanMessage, HumanMessage, AIMessage]
    assert result.messages[-1].content == response.content
    assert result.model_ref == initial.model_ref
    assert result.dataset_ref == initial.dataset_ref
    assert result.warnings == initial.warnings
    assert len(initial.messages) == 2
    sent = client.invoke.call_args.args[0]
    assert len(sent) == 1 and isinstance(sent[0], HumanMessage)
    assert sent[0].content == "Explain validation accuracy"


@pytest.mark.parametrize("response", [None, HumanMessage(content="wrong type"), AIMessage(content=" ")])
def test_empty_or_malformed_response_records_error_without_fake_answer(response: object) -> None:
    client = MagicMock()
    client.invoke.return_value = response
    initial = DoctorState(messages=[HumanMessage(content="A question")])
    result = invoke_gemini_demo_graph(initial, lambda: client)
    assert len(result.messages) == 1
    assert result.stage == "input"
    assert "invalid AIMessage" in result.errors[-1]


def test_missing_human_prompt_does_not_construct_client() -> None:
    factory = MagicMock()
    result = invoke_gemini_demo_graph(DoctorState(), factory)
    assert "nonempty HumanMessage" in result.errors[-1]
    factory.assert_not_called()


@pytest.mark.parametrize(
    ("failure", "expected"),
    [
        (GoogleAuthenticationError("test-secret-to-hide"), "authentication failed"),
        (GooglePermissionDeniedError("test-secret-to-hide"), "access was denied"),
        (GoogleRateLimitError("test-secret-to-hide"), "rate limit"),
        (TimeoutError("test-secret-to-hide"), "timed out"),
        (httpx.ReadTimeout("test-secret-to-hide"), "timed out"),
        (GoogleInvalidRequestError("test-secret-to-hide"), "request was rejected"),
        (GoogleAPIError(code=503, response_json={"message": "test-secret-to-hide"}, response=None), "temporarily unavailable"),
        (RuntimeError("test-secret-to-hide"), "request failed"),
    ],
)
def test_provider_failures_are_classified_and_sanitized(failure: Exception, expected: str) -> None:
    client = MagicMock()
    client.invoke.side_effect = failure
    state = invoke_gemini_demo_graph(
        DoctorState(messages=[HumanMessage(content="Explain accuracy")]),
        lambda: client,
    )
    assert expected in state.errors[-1]
    assert "test-secret-to-hide" not in state.errors[-1]
    assert len(state.messages) == 1


def test_missing_key_in_graph_is_visible_without_leaking_value() -> None:
    def missing_client() -> None:
        raise gemini.GeminiConfigurationError("test-secret-to-hide")

    state = invoke_gemini_demo_graph(
        DoctorState(messages=[HumanMessage(content="Explain accuracy")]),
        missing_client,
    )
    assert "configuration failed" in state.errors[-1]
    assert "test-secret-to-hide" not in state.errors[-1]


def test_live_script_exits_before_request_when_key_missing(
    project_root: Path,
) -> None:
    environment = dict(os.environ)
    environment["GOOGLE_API_KEY"] = ""
    result = subprocess.run(
        [str(project_root / ".venv" / "bin" / "python"),
         str(project_root / "scripts" / "demo_gemini.py")],
        cwd=project_root,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 2
    assert "GOOGLE_API_KEY is missing" in result.stderr
    assert "Gemini response:" not in result.stdout
