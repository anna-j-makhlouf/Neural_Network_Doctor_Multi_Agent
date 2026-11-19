"""Only allowlisted, schema-valid AIMessage tool calls may execute."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from neural_network_doctor.graph.state import DiagnosisFinding, DoctorState
from neural_network_doctor.tools.agent_tools import (
    OBSERVATION_TOOL, RETRIEVAL_TOOL, build_agent_tool_registry,
)
from neural_network_doctor.tools.tool_execution import ToolExecutionError, execute_tool_calls


def _message(*calls: tuple[str, object, object]) -> AIMessage:
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": args, "id": identifier, "type": "tool_call"}
        for name, args, identifier in calls
    ])


def _registry(counter: list[int]):
    state = DoctorState(diagnosis_findings=[DiagnosisFinding(issue="Possible overfitting", evidence="Observed gap")])

    def retrieve(current: DoctorState):
        counter.append(1)
        return ()

    return build_agent_tool_registry(state, retrieve)


def test_executor_runs_approved_tools_with_matching_langchain_messages() -> None:
    calls: list[int] = []
    registry = _registry(calls)
    response = _message((RETRIEVAL_TOOL, {}, "call_001"), (OBSERVATION_TOOL, {}, "call_002"))
    messages = execute_tool_calls(response, agent="research", registry=registry)
    assert calls == [1]
    assert all(isinstance(item, ToolMessage) for item in messages)
    assert [(item.name, item.tool_call_id) for item in messages] == [
        (RETRIEVAL_TOOL, "call_001"), (OBSERVATION_TOOL, "call_002"),
    ]
    assert json.loads(messages[0].content) == {"sources": []}


@pytest.mark.parametrize("content", [
    [],
    [{"type": "text", "text": "Searching the approved index."}],
    [
        {"type": "thinking", "thinking": "Use the approved retrieval tool.", "signature": "YWJj"},
        {"type": "text", "text": "Requesting research."},
        {"type": "tool_call", "name": RETRIEVAL_TOOL, "args": {}, "id": "call_001"},
    ],
    [{
        "type": "text", "text": "Searching.", "index": "0",
        "annotations": [{"type": "citation", "url": "https://example.com"}],
        "extras": {"signature": "YWJj", "provider": "google_genai"},
    }],
])
def test_gemini_list_content_preserves_real_tool_call_execution(content: list[object]) -> None:
    calls: list[int] = []
    response = AIMessage(
        content=content,
        response_metadata={"model_provider": "google_genai", "model_name": "gemini-3.5-flash-lite"},
        tool_calls=[{"name": RETRIEVAL_TOOL, "args": {}, "id": "call_001", "type": "tool_call"}],
    )
    original = response.model_dump(mode="python")
    messages = execute_tool_calls(response, agent="research", registry=_registry(calls))
    assert calls == [1]
    assert len(messages) == 1 and messages[0].tool_call_id == "call_001"
    assert messages[0].name == RETRIEVAL_TOOL
    assert response.model_dump(mode="python") == original


def test_diagnosis_permission_executes_observation_but_not_retrieval() -> None:
    calls: list[int] = []
    registry = _registry(calls)
    messages = execute_tool_calls(
        _message((OBSERVATION_TOOL, {}, "diagnosis_call")),
        agent="diagnosis", registry=registry,
    )
    assert messages[0].tool_call_id == "diagnosis_call"
    assert json.loads(messages[0].content)["diagnosis_findings"][0]["issue"] == "Possible overfitting"
    assert calls == []


@pytest.mark.parametrize("message,agent,code", [
    (_message(), "research", "no_tool_call"),
    (_message((RETRIEVAL_TOOL, {}, None)), "research", "missing_call_id"),
    (_message((RETRIEVAL_TOOL, {}, "a"), (OBSERVATION_TOOL, {}, "a")), "research", "duplicate_call_id"),
    (_message((RETRIEVAL_TOOL, {}, "a"), (RETRIEVAL_TOOL, {}, "b")), "research", "duplicate_tool"),
    (_message((RETRIEVAL_TOOL, {"top_k": 99}, "a")), "research", "invalid_arguments"),
    (_message((RETRIEVAL_TOOL, {}, "a")), "diagnosis", "unauthorized_tool"),
    (_message(("run_shell", {}, "a")), "research", "unknown_tool"),
    (_message((RETRIEVAL_TOOL, {}, "a"), (OBSERVATION_TOOL, {}, "b"), ("run_shell", {}, "c")), "research", "tool_limit"),
])
def test_invalid_requests_are_rejected_before_any_execution(
    message: AIMessage, agent: str, code: str,
) -> None:
    calls: list[int] = []
    with pytest.raises(ToolExecutionError) as exc:
        execute_tool_calls(message, agent=agent, registry=_registry(calls))
    assert exc.value.code == code
    assert calls == []


def test_one_invalid_call_blocks_otherwise_valid_call() -> None:
    calls: list[int] = []
    with pytest.raises(ToolExecutionError, match="schema"):
        execute_tool_calls(
            _message((RETRIEVAL_TOOL, {}, "a"), (OBSERVATION_TOOL, {"path": "/private"}, "b")),
            agent="research", registry=_registry(calls),
        )
    assert calls == []


def test_tool_exception_is_sanitized() -> None:
    state = DoctorState(diagnosis_findings=[DiagnosisFinding(issue="Issue", evidence="Evidence")])

    def broken(current: DoctorState):
        raise RuntimeError("secret-token private path")

    registry = build_agent_tool_registry(state, broken)
    with pytest.raises(ToolExecutionError) as exc:
        execute_tool_calls(_message((RETRIEVAL_TOOL, {}, "id")), agent="research", registry=registry)
    assert exc.value.code == "tool_failed"
    assert "secret-token" not in str(exc.value)


def test_oversized_request_content_is_rejected_without_execution() -> None:
    calls: list[int] = []
    message = _message((RETRIEVAL_TOOL, {}, "call_001"))
    message.content = "x" * 17_000
    with pytest.raises(ToolExecutionError) as exc:
        execute_tool_calls(message, agent="research", registry=_registry(calls))
    assert exc.value.code == "invalid_tool_content"
    assert calls == []


@pytest.mark.parametrize("content", [
    [{"type": "text", "text": "x" * 17_000}],
    [{"type": "text", "text": 123}],
    [{"type": "file", "file_id": "file://private"}],
    [{"type": "executable_code", "code": "print(1)"}],
    [{"type": "tool_call", "name": "run_shell", "args": {}, "id": "call_001"}],
    [{"type": "thinking", "thinking": object()}],
    [{"type": "text", "text": "search", "annotations": "not a list"}],
    [{"type": "text", "text": "search", "extras": ["not a mapping"]}],
])
def test_malformed_or_oversized_content_blocks_never_execute_tools(content: list[object]) -> None:
    calls: list[int] = []
    response = _message((RETRIEVAL_TOOL, {}, "call_001"))
    response.content = content
    with pytest.raises(ToolExecutionError) as exc:
        execute_tool_calls(response, agent="research", registry=_registry(calls))
    assert exc.value.code == "invalid_tool_content"
    assert calls == []


@pytest.mark.parametrize("name,args,identifier,expected", [
    ("run_shell", {}, "call_001", "unknown_tool"),
    (RETRIEVAL_TOOL, {"path": "/private"}, "call_001", "invalid_arguments"),
    (RETRIEVAL_TOOL, {}, None, "missing_call_id"),
])
def test_structured_content_does_not_bypass_tool_call_guards(
    name: str, args: dict[str, object], identifier: str | None, expected: str,
) -> None:
    calls: list[int] = []
    response = AIMessage(content=[{"type": "text", "text": "I want a tool."}], tool_calls=[
        {"name": name, "args": args, "id": identifier, "type": "tool_call"},
    ])
    with pytest.raises(ToolExecutionError) as exc:
        execute_tool_calls(response, agent="research", registry=_registry(calls))
    assert exc.value.code == expected
    assert calls == []


def test_structured_content_does_not_bypass_duplicate_call_ids() -> None:
    calls: list[int] = []
    response = AIMessage(content=[], tool_calls=[
        {"name": RETRIEVAL_TOOL, "args": {}, "id": "same", "type": "tool_call"},
        {"name": OBSERVATION_TOOL, "args": {}, "id": "same", "type": "tool_call"},
    ])
    with pytest.raises(ToolExecutionError) as exc:
        execute_tool_calls(response, agent="research", registry=_registry(calls))
    assert exc.value.code == "duplicate_call_id"
    assert calls == []


def test_langchain_invalid_tool_call_is_rejected() -> None:
    calls: list[int] = []
    message = AIMessage(content="", invalid_tool_calls=[{
        "name": RETRIEVAL_TOOL, "args": "{malformed", "id": "broken", "error": "parse failed",
    }])
    with pytest.raises(ToolExecutionError) as exc:
        execute_tool_calls(message, agent="research", registry=_registry(calls))
    assert exc.value.code == "invalid_tool_calls"
    assert calls == []
