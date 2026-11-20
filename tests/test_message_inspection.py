"""Task 18 read-only conversation inspection over Task 17 checkpoints."""

from __future__ import annotations

from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from neural_network_doctor.graph.memory import (
    MemoryError, append_thread_messages, build_memory_graph,
    inspect_thread, restore_thread_state, start_memory_thread,
)
from neural_network_doctor.graph.message_inspection import (
    format_conversation, inspect_messages,
)
from neural_network_doctor.graph.state import DoctorState, ExecutionTrace


def _graph_with_thread():
    graph = build_memory_graph(InMemorySaver())
    start_memory_thread(graph, "session-A", DoctorState(
        stage="finished",
        messages=[
            SystemMessage(content="Local instructions", id="system-A"),
            HumanMessage(content="Inspect this model", id="human-A"),
            AIMessage(content="Calling a tool", id="ai-A", tool_calls=[{
                "name": "retrieve_neural_network_research",
                "args": {"query": "dropout"}, "id": "call-A", "type": "tool_call",
            }]),
            ToolMessage(content="Grounded result", id="tool-A",
                        name="retrieve_neural_network_research", tool_call_id="call-A"),
            AIMessage(content="Final qualitative answer", id="final-A"),
        ],
        execution_trace=[ExecutionTrace(
            node="diagnosis", received_stage="input", note="validated diagnosis recorded",
        )],
    ))
    return graph


def test_reads_order_ids_types_tool_links_and_trace() -> None:
    graph = _graph_with_thread()
    view = inspect_messages(graph, "session-A", include_trace=True)
    assert view.total_messages == 5
    assert [item.kind for item in view.messages] == ["system", "human", "ai", "tool", "ai"]
    assert [item.position for item in view.messages] == [1, 2, 3, 4, 5]
    assert [item.message_id for item in view.messages] == [
        "system-A", "human-A", "ai-A", "tool-A", "final-A",
    ]
    call = view.messages[2].tool_calls[0]
    assert call.name == "retrieve_neural_network_research"
    assert call.call_id == "call-A" and call.response_message_id == "tool-A"
    assert '"query": "dropout"' in call.arguments_preview
    assert view.messages[3].tool_call_id == "call-A"
    assert view.messages[3].request_message_id == "ai-A"
    assert len(view.traces) == 1 and view.traces[0].node == "diagnosis"
    rendered = format_conversation(view)
    assert "response=tool-A" in rendered and "request=ai-A" in rendered
    assert "Execution trace" in rendered


def test_filter_latest_and_bounded_redacted_previews() -> None:
    graph = _graph_with_thread()
    append_thread_messages(graph, "session-A", (
        HumanMessage(content="Earlier human follow-up", id="human-A-2"),
        HumanMessage(content="Bearer secret-token " + "x" * 300, id="human-A-3"),
    ))
    humans = inspect_messages(graph, "session-A", message_type="human", latest=1,
                              max_content_chars=40)
    assert humans.total_messages == 7
    assert len(humans.messages) == 1 and humans.messages[0].position == 7
    assert humans.messages[0].message_id == "human-A-3"
    assert humans.messages[0].content_truncated
    assert "secret-token" not in format_conversation(humans)
    assert "[REDACTED]" in humans.messages[0].content_preview
    assert len(humans.messages[0].content_preview) <= 40
    tools = inspect_messages(graph, "session-A", message_type="tool")
    assert [item.message_id for item in tools.messages] == ["tool-A"]
    assert tools.messages[0].request_message_id == "ai-A"
    ai = inspect_messages(graph, "session-A", message_type="ai", latest=1)
    assert [item.message_id for item in ai.messages] == ["final-A"]


def test_empty_missing_and_invalid_options_are_handled() -> None:
    graph = build_memory_graph(InMemorySaver())
    start_memory_thread(graph, "empty", DoctorState(stage="finished"))
    view = inspect_messages(graph, "empty")
    assert view.total_messages == 0 and view.messages == ()
    assert "(no messages)" in format_conversation(view)
    with pytest.raises(MemoryError, match="No checkpoint"):
        inspect_messages(graph, "missing")
    for options in (
        {"message_type": "unknown"}, {"message_type": []},
        {"latest": 0}, {"latest": True},
        {"max_content_chars": 19}, {"max_content_chars": 1001},
        {"include_trace": 1},
    ):
        with pytest.raises(ValueError):
            inspect_messages(graph, "empty", **options)


def test_tool_argument_secrets_are_redacted_before_preview() -> None:
    graph = build_memory_graph(InMemorySaver())
    start_memory_thread(graph, "secret-fixture", DoctorState(
        stage="finished", messages=[AIMessage(
            content="", id="secret-ai", tool_calls=[{
                "name": "fixture_tool", "id": "secret-call", "type": "tool_call",
                "args": {"api_key": "do-not-display", "proposal_index": 0},
            }],
        )],
    ))
    rendered = format_conversation(inspect_messages(graph, "secret-fixture"))
    assert "do-not-display" not in rendered
    assert "[REDACTED]" in rendered


def test_thread_isolation_and_inspection_does_not_mutate_checkpoints() -> None:
    graph = _graph_with_thread()
    start_memory_thread(graph, "session-B", DoctorState(
        stage="finished", messages=[HumanMessage(content="B only", id="human-B")],
    ))
    before_a = restore_thread_state(graph, "session-A")
    before_b = restore_thread_state(graph, "session-B")
    history_a = inspect_thread(graph, "session-A").checkpoint_ids
    history_b = inspect_thread(graph, "session-B").checkpoint_ids
    with patch.object(graph, "invoke", side_effect=AssertionError("node executed")), \
         patch.object(graph, "update_state", side_effect=AssertionError("checkpoint changed")):
        for _ in range(3):
            assert [item.message_id for item in inspect_messages(graph, "session-B").messages] == ["human-B"]
            assert all(item.message_id != "human-B" for item in inspect_messages(graph, "session-A").messages)
            assert "session-A" not in format_conversation(inspect_messages(graph, "session-B"))
    assert restore_thread_state(graph, "session-A") == before_a
    assert restore_thread_state(graph, "session-B") == before_b
    assert inspect_thread(graph, "session-A").checkpoint_ids == history_a
    assert inspect_thread(graph, "session-B").checkpoint_ids == history_b


def test_inspection_never_calls_training_tools_or_gemini() -> None:
    graph = _graph_with_thread()
    import neural_network_doctor.graph.improvement_loop as loop
    import neural_network_doctor.tools.model_training as training
    import neural_network_doctor.utils.gemini as gemini

    with patch.object(training, "run_controlled_experiment", side_effect=AssertionError("training")) as first, \
         patch.object(training, "run_continued_experiment", side_effect=AssertionError("training")) as later, \
         patch.object(loop, "invoke_experiment_tool_session", side_effect=AssertionError("tool")) as tool, \
         patch.object(gemini, "create_gemini_client", side_effect=AssertionError("Gemini")) as api:
        view = inspect_messages(graph, "session-A")
        assert len(view.messages) == 5
        format_conversation(view)
        assert all(mock.call_count == 0 for mock in (first, later, tool, api))
