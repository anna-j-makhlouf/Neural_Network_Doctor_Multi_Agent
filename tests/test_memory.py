"""Task 17: real in-memory LangGraph checkpoints without experiment replay."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from neural_network_doctor.graph.memory import (
    MemoryError, append_thread_messages, build_memory_graph, inspect_thread,
    restore_thread_state, start_memory_thread, thread_config,
)
from neural_network_doctor.graph.state import (
    AttemptedModification, DiagnosisFinding, DoctorState, ExperimentProtocol,
    ExperimentResult, FailedExperiment, ModificationProposal,
    OptimizationObjective, ResearchEvidence,
)
from neural_network_doctor.utils.metrics import StandardMetrics


def _state(label: str = "A") -> DoctorState:
    objective = OptimizationObjective(metric_name="validation_accuracy", direction="maximize")
    protocol = ExperimentProtocol(
        dataset_ref=f"digits-{label}", validation_split_ref="split-42",
        optimization_objective=objective, training_epochs=2,
        random_seed=42, initialization="from_scratch",
    )
    first = ModificationProposal(
        kind="learning_rate", parameters={"value": 0.003},
        rationale="Test a measured comparison.", research_evidence_index=0,
    )
    second = ModificationProposal(
        kind="dropout", parameters={"rate": 0.2},
        rationale="Test a measured comparison.", research_evidence_index=0,
    )
    return DoctorState(
        model_ref=f"baseline-{label}.keras", architecture_summary="Small classifier",
        dataset_ref=f"digits-{label}", optimization_objective=objective,
        diagnosis_findings=[DiagnosisFinding(issue="Possible overfitting", evidence="Measured gap.")],
        research_evidence=[ResearchEvidence(source="keras", recommendation="Test dropout.")],
        proposed_modifications=[first, second],
        attempted_modifications=[
            AttemptedModification(experiment_number=1, proposal=first, status="completed"),
            AttemptedModification(experiment_number=2, proposal=second, status="failed"),
        ],
        baseline_metrics=StandardMetrics(validation_accuracy=0.7),
        baseline_protocol=protocol, experiment_protocol=protocol,
        current_experiment=2,
        experiment_history=[ExperimentResult(
            experiment_number=1,
            validation_metrics=StandardMetrics(validation_accuracy=0.8),
            model_ref=f"candidate-{label}.keras", protocol=protocol,
        )],
        failed_experiments=[FailedExperiment(experiment_number=2, error="Training failed safely.")],
        best_model_ref=f"candidate-{label}.keras", best_validation_score=0.8,
        routing_decision="finish", routing_reason="Evaluation recommended stop.",
        stage="finished", final_report="Verified results only.",
        messages=[
            SystemMessage(content="Local fixture", id=f"system-{label}"),
            HumanMessage(content="Inspect model", id=f"human-{label}"),
            AIMessage(content="", id=f"ai-{label}", tool_calls=[{
                "name": "run_verified_experiment", "args": {"proposal_index": 0},
                "id": f"call-{label}", "type": "tool_call",
            }]),
            ToolMessage(content="measured result", id=f"tool-{label}",
                        name="run_verified_experiment", tool_call_id=f"call-{label}"),
        ],
    )


def test_checkpoint_restores_full_validated_state_and_tool_messages() -> None:
    graph = build_memory_graph(InMemorySaver())
    original = _state()
    first = start_memory_thread(graph, "doctor-session-A", original)
    restored = restore_thread_state(graph, "doctor-session-A")
    assert first == restored
    for field in (
        "diagnosis_findings", "research_evidence", "proposed_modifications",
        "attempted_modifications", "baseline_metrics", "experiment_history",
        "failed_experiments", "best_model_ref", "best_validation_score",
        "routing_decision", "routing_reason", "final_report",
    ):
        assert getattr(restored, field) == getattr(original, field)
    assert [message.id for message in restored.messages] == [message.id for message in original.messages]
    assert restored.messages[2].tool_calls[0]["id"] == restored.messages[3].tool_call_id
    assert DoctorState.model_validate_json(restored.model_dump_json()) == restored
    info = inspect_thread(graph, "doctor-session-A")
    assert info.stage == "finished" and info.experiment_count == 2
    assert info.best_model_ref == "candidate-A.keras" and info.message_count == 4
    assert info.checkpoint_ids


def test_same_thread_message_update_preserves_order_and_separate_thread_isolation() -> None:
    saver = InMemorySaver()
    graph = build_memory_graph(saver)
    start_memory_thread(graph, "doctor-session-A", _state("A"))
    before = inspect_thread(graph, "doctor-session-A")
    updated = append_thread_messages(
        graph, "doctor-session-A", (HumanMessage(content="Another question", id="human-A-2"),),
    )
    assert [message.id for message in updated.messages] == [
        "system-A", "human-A", "ai-A", "tool-A", "human-A-2",
    ]
    assert updated.current_experiment == 2
    assert len(inspect_thread(graph, "doctor-session-A").checkpoint_ids) > len(before.checkpoint_ids)
    start_memory_thread(graph, "doctor-session-B", _state("B"))
    second = restore_thread_state(graph, "doctor-session-B")
    assert second.dataset_ref == "digits-B"
    assert second.best_model_ref == "candidate-B.keras"
    assert [item.id for item in second.messages] == ["system-B", "human-B", "ai-B", "tool-B"]
    assert restore_thread_state(graph, "doctor-session-A") == updated


@pytest.mark.parametrize("thread_id", [None, "", " ", "a/b", "a\n", "a" * 129, 7])
def test_invalid_thread_ids_are_rejected(thread_id: object) -> None:
    with pytest.raises(MemoryError):
        thread_config(thread_id)


def test_missing_thread_and_checkpointer_are_rejected() -> None:
    graph = build_memory_graph(InMemorySaver())
    with pytest.raises(MemoryError, match="No checkpoint"):
        restore_thread_state(graph, "unknown")
    with pytest.raises(MemoryError):
        build_memory_graph(None)


def test_replay_and_bad_message_updates_are_rejected() -> None:
    graph = build_memory_graph(InMemorySaver())
    start_memory_thread(graph, "doctor-session-A", _state())
    with pytest.raises(MemoryError, match="already has a checkpoint"):
        start_memory_thread(graph, "doctor-session-A", _state())
    with pytest.raises(MemoryError, match="unique"):
        append_thread_messages(graph, "doctor-session-A", (
            HumanMessage(content="Replace old message", id="human-A"),
        ))
    with pytest.raises(MemoryError, match="match"):
        append_thread_messages(graph, "doctor-session-A", (
            ToolMessage(content="unmatched", id="new-tool", tool_call_id="unknown"),
        ))
    assert restore_thread_state(graph, "doctor-session-A").current_experiment == 2
    assert len(restore_thread_state(graph, "doctor-session-A").messages) == 4


def test_invalid_checkpoint_is_rejected_without_node_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    graph = build_memory_graph(InMemorySaver())
    start_memory_thread(graph, "doctor-session-A", _state())
    import neural_network_doctor.tools.model_training as training
    import neural_network_doctor.utils.gemini as gemini

    def forbidden(*args, **kwargs):
        raise AssertionError("Checkpoint inspection must not train or call Gemini")

    monkeypatch.setattr(training, "run_controlled_experiment", forbidden)
    monkeypatch.setattr(training, "run_continued_experiment", forbidden)
    monkeypatch.setattr(gemini, "create_gemini_client", forbidden)
    assert restore_thread_state(graph, "doctor-session-A").current_experiment == 2
    assert inspect_thread(graph, "doctor-session-A").message_count == 4
    graph.update_state(thread_config("doctor-session-A"), {"current_experiment": 4})
    with pytest.raises(MemoryError, match="valid bounded"):
        restore_thread_state(graph, "doctor-session-A")


def test_non_memory_routing_graph_remains_compatible() -> None:
    from neural_network_doctor.graph.conditional_routing import build_conditional_routing_graph

    graph = build_conditional_routing_graph()
    assert graph.checkpointer is None
    with pytest.raises(MemoryError):
        restore_thread_state(graph, "doctor-session-A")
