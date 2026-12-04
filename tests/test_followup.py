"""Follow-up questions continue a finished investigation on the same checkpoint thread."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from neural_network_doctor.graph.followup import (
    MAX_FOLLOWUPS_PER_THREAD, FollowUpError, ask_followup, build_followup_graph, followup_messages,
)
from neural_network_doctor.graph.improvement_loop import invoke_improvement_loop
from neural_network_doctor.graph.memory import _state_model_types, make_checkpointer, thread_config
from neural_network_doctor.graph.state import DoctorState, OptimizationObjective
from neural_network_doctor.utils.metrics import StandardMetrics

from tests.test_improvement_loop import _evaluation_client, _small_fixture, _tool_client


def _answering_client(*answers: str) -> MagicMock:
    client = MagicMock()
    client.invoke.side_effect = [AIMessage(content=text, id=f"provider-{n}") for n, text in enumerate(answers)]
    return client


def _finished_thread(checkpointer, thread_id: str = "thread-1", **fields) -> None:
    """Seed a finished investigation checkpoint cheaply (no training)."""
    values = dict(
        model_ref="baseline.keras", dataset_ref="digits", stage="finished",
        optimization_objective=OptimizationObjective(metric_name="validation_accuracy", direction="maximize"),
        baseline_metrics=StandardMetrics(validation_accuracy=0.5),
        routing_reason="experiment attempt budget exhausted",
    )
    values.update(fields)
    builder = StateGraph(DoctorState)
    builder.add_node("seed", lambda state: {})
    builder.add_edge(START, "seed")
    builder.add_edge("seed", END)
    builder.compile(checkpointer=checkpointer).invoke(DoctorState(**values), thread_config(thread_id))


def test_followup_continues_the_real_investigation_thread(tmp_path: Path) -> None:
    model, data, state, config, output_dir = _small_fixture(tmp_path, max_experiments=1)
    checkpointer = make_checkpointer()
    loop = invoke_improvement_loop(
        state, source_model=model, data=data, config=config, output_dir=output_dir,
        authorized=True, experiment_client_factory=lambda: _tool_client([0]),
        evaluation_client_factory=lambda: _evaluation_client(["stop"]),
        checkpointer=checkpointer, thread_id="investigation-1",
    )
    measured = loop.state
    assert measured.stage == "finished" and len(measured.experiment_history) == 1

    explainer = _answering_client("The learning-rate candidate was measured once.",
                                  "As I said, only one candidate was trained.")
    graph = build_followup_graph(checkpointer, lambda: explainer)
    first = ask_followup(graph, "investigation-1", "Which change was tested?")

    assert first.answer == "The learning-rate candidate was measured once."
    assert first.checkpoints_after > first.checkpoints_before  # new checkpoints on the same thread
    restored = DoctorState.model_validate(graph.get_state(thread_config("investigation-1")).values)
    # Investigation facts survive unchanged; only the conversation grew.
    for name in ("experiment_history", "best_model_ref", "best_validation_score",
                 "attempted_modifications", "routing_reason", "final_report"):
        assert getattr(restored, name) == getattr(measured, name), name
    assert [m.id for m in restored.messages[-2:]] == ["followup-human-1", "followup-ai-1"]
    assert len(restored.messages) == len(measured.messages) + 2

    sent = explainer.invoke.call_args_list[0].args[0]
    assert isinstance(sent[0], SystemMessage) and "Investigation Explainer" in sent[0].content
    facts = json.loads(sent[1].content.split("\n", 1)[1])
    assert facts["experiments"][0]["modification"] == "learning_rate"
    assert "validation_metrics" in facts["experiments"][0]
    assert str(tmp_path) not in sent[1].content  # no local paths reach the model
    assert sent[-1].content == "Which change was tested?"

    second = ask_followup(graph, "investigation-1", "Could you repeat that?")
    resent = explainer.invoke.call_args_list[1].args[0]
    # Conversation memory: the earlier question and answer are replayed.
    assert [m.content for m in resent[2:]] == [
        "Which change was tested?", "The learning-rate candidate was measured once.", "Could you repeat that?",
    ]
    assert second.history_messages_sent == 3
    assert second.checkpoints_after > first.checkpoints_after


def test_history_is_trimmed_to_budget_and_ends_on_the_new_question() -> None:
    old = []
    for n in range(1, 30):
        old += [HumanMessage(content=f"old question {n} " + "x" * 300, id=f"followup-human-{n}"),
                AIMessage(content=f"old answer {n} " + "y" * 300, id=f"followup-ai-{n}")]
    state = DoctorState(stage="finished", messages=[
        *old, HumanMessage(content="newest?", id="followup-human-30"),
    ])
    messages, kept = followup_messages(state)
    assert 1 <= kept < len(old)
    assert messages[-1].content == "newest?"
    assert isinstance(messages[2], HumanMessage)  # trimmed history starts on a human turn
    assert all("old question 1 " not in str(m.content) for m in messages)


def test_failed_answer_is_recorded_without_fabrication() -> None:
    checkpointer = make_checkpointer()
    _finished_thread(checkpointer)
    broken = MagicMock()
    broken.invoke.side_effect = RuntimeError("private provider detail")
    graph = build_followup_graph(checkpointer, lambda: broken)
    result = ask_followup(graph, "thread-1", "Why?")
    state = DoctorState.model_validate(graph.get_state(thread_config("thread-1")).values)
    assert result.answer is None
    assert not [m for m in state.messages if isinstance(m, AIMessage)]
    assert any("did not return an answer (RuntimeError)" in w for w in state.warnings)
    assert "private provider detail" not in state.model_dump_json()


def test_followups_are_bounded_and_require_a_finished_thread() -> None:
    checkpointer = make_checkpointer()
    graph = build_followup_graph(checkpointer, lambda: _answering_client(*["ok"] * 10))
    with pytest.raises(FollowUpError, match="No checkpoint"):
        ask_followup(graph, "missing", "Why?")
    _finished_thread(checkpointer, "running", stage="training")
    with pytest.raises(FollowUpError, match="only after"):
        ask_followup(graph, "running", "Why?")
    _finished_thread(checkpointer, "done")
    with pytest.raises(FollowUpError, match="characters"):
        ask_followup(graph, "done", "x" * 501)
    for n in range(MAX_FOLLOWUPS_PER_THREAD):
        ask_followup(graph, "done", f"Question {n}?")
    with pytest.raises(FollowUpError, match="At most"):
        ask_followup(graph, "done", "One more?")


def test_checkpointer_allows_every_state_model_without_unregistered_warning(caplog) -> None:
    allowed = set(_state_model_types())
    for name in ("DoctorState", "DiagnosisFinding", "OptimizationObjective", "ExperimentResult"):
        assert ("neural_network_doctor.graph.state", name) in allowed
    assert ("neural_network_doctor.utils.metrics", "StandardMetrics") in allowed
    checkpointer = make_checkpointer()
    with caplog.at_level(logging.WARNING):
        _finished_thread(checkpointer)
        graph = build_followup_graph(checkpointer, lambda: _answering_client("ok"))
        list(graph.get_state_history(thread_config("thread-1")))
        restored = DoctorState.model_validate(graph.get_state(thread_config("thread-1")).values)
    assert restored.baseline_metrics == StandardMetrics(validation_accuracy=0.5)
    assert not [r for r in caplog.records if "unregistered" in r.getMessage() or "Blocked" in r.getMessage()]
