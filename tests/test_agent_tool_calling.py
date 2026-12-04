"""The optional Research path uses a genuine requested tool and old validators."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest
from google.genai.types import Candidate, Content, FunctionCall, Part
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import GoogleRateLimitError
from langchain_google_genai.chat_models import _parse_chat_history, _parse_response_candidate

from neural_network_doctor.agents.research import ResearchReport, ResearchSource
from neural_network_doctor.graph.research_workflow import (
    NO_RETRIEVED_SOURCES, NO_TOOL_CALL, invoke_research_graph,
)
from neural_network_doctor.graph.state import DiagnosisFinding, DoctorState
from neural_network_doctor.tools.agent_tools import RETRIEVAL_TOOL
from neural_network_doctor.rag.embeddings import EmbeddingSetupError


def _state() -> DoctorState:
    return DoctorState(diagnosis_findings=[DiagnosisFinding(
        issue="Possible overfitting", evidence="A measured training-validation gap exists.",
        certainty="suspected",
    )])


def _source() -> ResearchSource:
    return ResearchSource(
        source_id="keras_dropout_c0", title="Dropout local summary",
        source_reference="https://keras.io/api/layers/regularization_layers/dropout/",
        excerpt="Dropout can help prevent overfitting during training.",
    )


def _request(name: str = RETRIEVAL_TOOL, *, args: dict[str, object] | None = None, identifier: str = "call_001") -> AIMessage:
    return AIMessage(content="", tool_calls=[{
        "name": name, "args": {} if args is None else args,
        "id": identifier, "type": "tool_call",
    }])


def _client(request: AIMessage | Exception, report: object = None) -> MagicMock:
    client = MagicMock()
    if isinstance(request, Exception):
        client.bind_tools.return_value.invoke.side_effect = request
    else:
        client.bind_tools.return_value.invoke.return_value = request
    client.with_structured_output.return_value.invoke.return_value = report or {
        "recommendations": [{
            "source_id": "keras_dropout_c0", "related_issue": "Possible overfitting",
            "recommendation": "Consider testing dropout as a controlled experiment.",
            "supporting_quote": "can help prevent overfitting",
            "supporting_rationale": "The stored local summary presents dropout as a possible option.",
        }],
        "summary": "This suggests an experiment, not a measured improvement.",
    }
    return client


def _invoke(client: MagicMock, retriever=None, state: DoctorState | None = None) -> DoctorState:
    return invoke_research_graph(
        _state() if state is None else state,
        client_factory=lambda: client, tool_calling=True,
        tool_retriever=retriever or (lambda current: (_source(),)),
    )


def test_requested_retrieval_returns_matching_tool_message_and_grounded_report() -> None:
    client = _client(_request())
    observed: list[DoctorState] = []

    def retrieve(state: DoctorState):
        observed.append(state)
        return (_source(),)

    result = _invoke(client, retrieve)
    assert observed and observed[0].diagnosis_findings[0].issue == "Possible overfitting"
    assert not result.errors and not result.warnings
    assert result.research_evidence[0].source.startswith("keras_dropout_c0 |")
    assert "Supporting excerpt: can help prevent overfitting" in result.research_evidence[0].recommendation
    assert [type(item) for item in result.messages] == [AIMessage, ToolMessage]
    assert result.messages[0].tool_calls[0]["id"] == result.messages[1].tool_call_id == "call_001"
    assert json.loads(result.messages[1].content)["sources"] == [_source().model_dump(mode="json")]
    final_messages = client.with_structured_output.return_value.invoke.call_args.args[0]
    assert [type(item).__name__ for item in final_messages] == [
        "SystemMessage", "HumanMessage", "AIMessage", "ToolMessage",
    ]
    assert json.loads(final_messages[1].content)["sources"][0]["source_id"] == "keras_dropout_c0"
    assert client.bind_tools.call_count == client.bind_tools.return_value.invoke.call_count == 1
    assert client.with_structured_output.return_value.invoke.call_count == 1
    assert DoctorState.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize("content", [
    [],
    [{"type": "text", "text": "Searching the local index."}],
])
def test_gemini_list_content_is_forwarded_unchanged_and_final_history_serializes(
    content: list[object],
) -> None:
    request = _request()
    request.content = content
    request.response_metadata = {"model_provider": "google_genai", "model_name": "gemini-3.5-flash-lite"}
    client = _client(request)
    result = _invoke(client)
    assert not result.errors and result.research_evidence
    assert result.messages[0].content == content
    assert result.messages[1].tool_call_id == "call_001"
    final_messages = client.with_structured_output.return_value.invoke.call_args.args[0]
    assert final_messages[-2] is request
    assert final_messages[-1].tool_call_id == request.tool_calls[0]["id"]
    # This installed Gemini adapter uses this serializer for the final model call.
    _, history = _parse_chat_history(final_messages, model="gemini-3.5-flash-lite")
    assert [item.role for item in history] == ["user", "model", "user"]
    assert any(part.function_call and part.function_call.name == RETRIEVAL_TOOL for part in history[1].parts)
    assert any(part.function_response and part.function_response.name == RETRIEVAL_TOOL for part in history[2].parts)
    assert DoctorState.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize("include_text", [False, True])
def test_installed_gemini_parser_tool_response_executes_and_replays_signature(
    include_text: bool,
) -> None:
    parts = [Part(text="Searching the approved index.")] if include_text else []
    parts.append(Part(
        function_call=FunctionCall(
            id="provider_call_001", name=RETRIEVAL_TOOL, args={},
        ),
        thought_signature=b"provider-signature",
    ))
    request = _parse_response_candidate(
        Candidate(content=Content(role="model", parts=parts)),
        model_name="gemini-3.5-flash-lite",
    )
    assert isinstance(request.content, list)
    assert request.tool_calls[0]["id"] == "provider_call_001"
    client = _client(request)
    result = _invoke(client)
    assert not result.errors and result.research_evidence
    assert result.messages[0].tool_calls[0]["id"] == result.messages[1].tool_call_id
    assert result.messages[0].content == request.content
    assert result.messages[0].additional_kwargs == request.additional_kwargs
    final_messages = client.with_structured_output.return_value.invoke.call_args.args[0]
    assert final_messages[-2] is request
    _, history = _parse_chat_history(final_messages, model="gemini-3.5-flash-lite")
    function_parts = [part for part in history[1].parts if part.function_call]
    assert len(function_parts) == 1
    assert function_parts[0].function_call.name == RETRIEVAL_TOOL
    assert function_parts[0].thought_signature == b"provider-signature"
    assert history[2].parts[0].function_response.name == RETRIEVAL_TOOL


def test_installed_structured_output_accepts_tool_history_without_api_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _parse_response_candidate(
        Candidate(content=Content(role="model", parts=[Part(
            function_call=FunctionCall(id="provider_call_001", name=RETRIEVAL_TOOL, args={}),
        )])),
        model_name="gemini-3.5-flash-lite",
    )
    mocked_workflow_client = _client(request)
    result = _invoke(mocked_workflow_client)
    assert not result.errors and result.research_evidence
    final_messages = mocked_workflow_client.with_structured_output.return_value.invoke.call_args.args[0]
    seen: list[list[object]] = []

    def fake_generate(self, messages, *args, **kwargs):
        seen.append(messages)
        _, history = _parse_chat_history(messages, model="gemini-3.5-flash-lite")
        assert history[1].parts[0].function_call.name == RETRIEVAL_TOOL
        assert history[2].parts[0].function_response.name == RETRIEVAL_TOOL
        return ChatResult(generations=[ChatGeneration(message=AIMessage(
            content='{"recommendations": [], "summary": "No model-specific result was measured."}'
        ))])

    monkeypatch.setattr(ChatGoogleGenerativeAI, "_generate", fake_generate)
    installed_client = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite", api_key="unit-test-placeholder"
    )
    parsed = installed_client.with_structured_output(
        ResearchReport, method="json_schema"
    ).invoke(final_messages)
    assert seen and parsed.summary == "No model-specific result was measured."
    assert parsed.recommendations == []


def test_missing_diagnosis_skips_model_and_retriever() -> None:
    client = _client(_request())
    retriever = MagicMock()
    result = _invoke(client, retriever, DoctorState())
    assert result.research_evidence == []
    client.bind_tools.assert_not_called()
    retriever.assert_not_called()


def test_no_tool_call_does_not_invent_sources_or_run_final_model() -> None:
    client = _client(AIMessage(content="I can answer without a tool"))
    retriever = MagicMock()
    result = _invoke(client, retriever)
    assert NO_TOOL_CALL in result.warnings
    assert not result.research_evidence
    retriever.assert_not_called()
    client.with_structured_output.assert_not_called()


def test_empty_retrieval_skips_final_model_but_keeps_message_trace() -> None:
    client = _client(_request())
    result = _invoke(client, lambda state: ())
    assert NO_RETRIEVED_SOURCES in result.warnings
    assert [type(item) for item in result.messages] == [AIMessage, ToolMessage]
    assert not result.research_evidence
    client.with_structured_output.assert_not_called()


@pytest.mark.parametrize("requested_message", [
    _request("run_shell"), _request(args={"query": "https://untrusted.example"}),
    AIMessage(content="", tool_calls=[
        {"name": RETRIEVAL_TOOL, "args": {}, "id": "dup", "type": "tool_call"},
        {"name": RETRIEVAL_TOOL, "args": {}, "id": "dup", "type": "tool_call"},
    ]),
])
def test_invalid_tool_requests_fail_without_retrieval(requested_message: AIMessage) -> None:
    client = _client(requested_message)
    retriever = MagicMock()
    result = _invoke(client, retriever)
    assert result.errors and not result.research_evidence
    retriever.assert_not_called()
    client.with_structured_output.assert_not_called()


def test_invalid_sources_and_tool_failure_are_sanitized() -> None:
    client = _client(_request())

    def failure(state: DoctorState):
        raise RuntimeError("secret-token raw provider body")

    result = _invoke(client, failure)
    assert result.errors and "secret-token" not in result.model_dump_json()
    client.with_structured_output.assert_not_called()


def test_invalid_retrieved_source_cannot_reach_final_model() -> None:
    client = _client(_request())
    result = _invoke(client, lambda state: ({"source_id": "invalid id", "title": "X", "source_reference": "local://x", "excerpt": "X"},))
    assert result.errors and not result.research_evidence
    client.with_structured_output.assert_not_called()


def test_embedding_setup_failure_is_sanitized_inside_tool_execution() -> None:
    client = _client(_request())

    def unavailable(state: DoctorState):
        raise EmbeddingSetupError("private cache location")

    result = _invoke(client, unavailable)
    assert result.errors and "private cache location" not in result.model_dump_json()
    assert not result.research_evidence


@pytest.mark.parametrize("source_id,quote", [
    ("invented", "can help prevent overfitting"),
    ("keras_dropout_c0", "guaranteed model improvement"),
])
def test_invalid_final_output_keeps_tool_trace_but_no_evidence(source_id: str, quote: str) -> None:
    client = _client(_request(), report={
        "recommendations": [{
            "source_id": source_id, "related_issue": "Possible overfitting",
            "recommendation": "Consider testing dropout as a controlled experiment.",
            "supporting_quote": quote,
            "supporting_rationale": "The local passage describes a possible option.",
        }],
        "summary": "This is a proposed test, not a measured result.",
    })
    result = _invoke(client)
    assert result.errors and not result.research_evidence
    assert len(result.messages) == 2


def test_final_quota_failure_keeps_trace_without_retry_or_evidence() -> None:
    client = _client(_request())
    client.with_structured_output.return_value.invoke.side_effect = GoogleRateLimitError("secret quota response")
    result = _invoke(client)
    assert result.errors and "rate limit" in result.errors[0]
    assert "secret quota response" not in result.model_dump_json()
    assert not result.research_evidence and len(result.messages) == 2
    assert client.bind_tools.return_value.invoke.call_count == 1
    assert client.with_structured_output.return_value.invoke.call_count == 1


def test_second_tool_request_from_final_model_is_rejected() -> None:
    client = _client(_request(), report=_request(identifier="call_again"))
    result = _invoke(client)
    assert result.errors and "another tool" in result.errors[0]
    assert not result.research_evidence
    assert client.bind_tools.return_value.invoke.call_count == 1
    assert client.with_structured_output.return_value.invoke.call_count == 1


def test_message_history_is_trimmed_and_repeated_runs_do_not_duplicate_messages() -> None:
    prior = [HumanMessage(content="prior context", id=f"prior-{index}") for index in range(24)]
    first = _invoke(_client(_request()), state=_state().with_updates(messages=prior))
    assert len(first.messages) == 24
    assert first.messages[0].id == "prior-2"
    assert isinstance(first.messages[-2], AIMessage)
    assert isinstance(first.messages[-1], ToolMessage)
    second = _invoke(_client(_request(identifier="call_002")), state=first)
    assert len(second.messages) == 24
    assert second.messages[-2].tool_calls[0]["id"] == "call_002"
    assert len({message.id for message in second.messages}) == 24
    assert DoctorState.model_validate_json(second.model_dump_json()) == second


@pytest.mark.parametrize("error,expected", [
    (TimeoutError("secret"), "timed out"),
    (GoogleRateLimitError("secret"), "rate limit"),
    (RuntimeError("secret"), "research failed"),
])
def test_model_request_failures_do_not_trigger_tool_or_final_call(error: Exception, expected: str) -> None:
    client = _client(error)
    retriever = MagicMock()
    result = _invoke(client, retriever)
    assert result.errors and expected in result.errors[0]
    assert "secret" not in result.model_dump_json()
    retriever.assert_not_called()
    client.with_structured_output.assert_not_called()


def test_tool_mode_is_exclusive_with_manual_and_prefetch_sources() -> None:
    client = _client(_request())
    with pytest.raises(ValueError, match="no manual or automatic sources"):
        invoke_research_graph(_state(), (_source(),), client_factory=lambda: client,
                              tool_calling=True, tool_retriever=lambda state: (_source(),))
    with pytest.raises(ValueError, match="no manual or automatic sources"):
        invoke_research_graph(_state(), client_factory=lambda: client,
                              source_provider=lambda state: (_source(),),
                              tool_calling=True, tool_retriever=lambda state: (_source(),))


# --- Labelled retrieval fallback (used by the improvement loop) ---------------

from neural_network_doctor.graph.research_workflow import (
    NO_RETRIEVAL_TOOL, RETRIEVAL_FALLBACK, make_research_node,
)
from neural_network_doctor.tools.agent_tools import OBSERVATION_TOOL


def _node_result(client: MagicMock, *, fallback: bool, retrieved: list[DoctorState]) -> DoctorState:
    def retrieve(state: DoctorState):
        retrieved.append(state)
        return (_source(),)

    node = make_research_node(client_factory=lambda: client, tool_calling=True,
                              tool_retriever=retrieve, retrieval_fallback=fallback)
    state = _state()
    return state.with_updates(**node(state))


@pytest.mark.parametrize("request_message", [
    _request(OBSERVATION_TOOL),        # live failure mode seen on 2026-12-04
    AIMessage(content="No tool needed."),  # no tool call at all
])
def test_missing_retrieval_falls_back_to_python_query_and_is_labelled(request_message: AIMessage) -> None:
    retrieved: list[DoctorState] = []
    result = _node_result(_client(request_message), fallback=True, retrieved=retrieved)
    assert len(retrieved) == 1  # Python retrieved once with the diagnosis-derived query
    assert result.research_evidence and not result.errors
    assert RETRIEVAL_FALLBACK in result.warnings
    # No ToolMessage is fabricated for the retrieval the model never requested.
    assert not [m for m in result.messages if isinstance(m, ToolMessage) and m.name == RETRIEVAL_TOOL]


def test_without_fallback_missing_retrieval_still_skips() -> None:
    retrieved: list[DoctorState] = []
    result = _node_result(_client(_request(OBSERVATION_TOOL)), fallback=False, retrieved=retrieved)
    assert retrieved == [] and result.research_evidence == []
    assert NO_RETRIEVAL_TOOL in result.warnings


def test_agent_written_query_reaches_the_retriever_interface() -> None:
    queries: list[str] = []

    class QueryRetriever:
        top_k = 4

        def __call__(self, state):
            return ()

        def retrieve(self, state, query):
            queries.append(query)
            return (_source(),)

    client = _client(_request(args={"query": "dropout for a widening generalization gap"}))
    node = make_research_node(client_factory=lambda: client, tool_calling=True,
                              tool_retriever=QueryRetriever(), retrieval_fallback=True)
    state = _state()
    result = state.with_updates(**node(state))
    assert queries == ["dropout for a widening generalization gap"]
    assert result.research_evidence and RETRIEVAL_FALLBACK not in result.warnings
    tool_message = next(m for m in result.messages if isinstance(m, ToolMessage))
    assert json.loads(tool_message.content)["query"]["used"] == "agent"
