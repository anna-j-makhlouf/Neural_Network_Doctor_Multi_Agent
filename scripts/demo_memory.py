"""Offline Task 17 demonstration of real LangGraph in-memory checkpoints."""

from __future__ import annotations

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from neural_network_doctor.graph.memory import (
    append_thread_messages, build_memory_graph, inspect_thread,
    restore_thread_state, start_memory_thread,
)
from neural_network_doctor.graph.state import (
    AttemptedModification, DiagnosisFinding, DoctorState, ExperimentProtocol,
    ExperimentResult, ModificationProposal, OptimizationObjective, ResearchEvidence,
)
from neural_network_doctor.utils.metrics import StandardMetrics


def _completed_fixture(label: str) -> DoctorState:
    objective = OptimizationObjective(metric_name="validation_accuracy", direction="maximize")
    protocol = ExperimentProtocol(
        dataset_ref=f"local-digits-{label}", validation_split_ref="fixed-split",
        optimization_objective=objective, training_epochs=2,
        random_seed=42, initialization="from_scratch",
    )
    proposal = ModificationProposal(
        kind="learning_rate", parameters={"value": 0.003},
        rationale="Scripted demonstration proposal.", research_evidence_index=0,
    )
    return DoctorState(
        model_ref=f"saved-baseline-{label}.keras", dataset_ref=f"local-digits-{label}",
        architecture_summary="Small supported classifier",
        optimization_objective=objective,
        diagnosis_findings=[DiagnosisFinding(
            issue="Possible optimization issue", evidence="Synthetic fixture evidence.",
        )],
        research_evidence=[ResearchEvidence(
            source="local-fixture", recommendation="Test a learning rate change.",
        )],
        proposed_modifications=[proposal],
        attempted_modifications=[AttemptedModification(
            experiment_number=1, proposal=proposal, status="completed",
        )],
        baseline_metrics=StandardMetrics(validation_accuracy=0.7),
        baseline_protocol=protocol, experiment_protocol=protocol,
        current_experiment=1,
        experiment_history=[ExperimentResult(
            experiment_number=1,
            validation_metrics=StandardMetrics(validation_accuracy=0.8),
            model_ref=f"saved-candidate-{label}.keras", protocol=protocol,
        )],
        best_model_ref=f"saved-candidate-{label}.keras", best_validation_score=0.8,
        routing_decision="finish", routing_reason="Scripted decision to stop.",
        stage="finished", final_report="Synthetic metadata fixture; no training occurred.",
        messages=[HumanMessage(content="Initial local message", id=f"human-{label}-1")],
    )


def main() -> int:
    saver = InMemorySaver()
    graph = build_memory_graph(saver)
    first = start_memory_thread(graph, "doctor-session-A", _completed_fixture("A"))
    restored = restore_thread_state(graph, "doctor-session-A")
    assert restored == first and restored.current_experiment == 1
    updated = append_thread_messages(graph, "doctor-session-A", (
        HumanMessage(content="Follow-up local message", id="human-A-2"),
    ))
    assert [message.id for message in updated.messages] == ["human-A-1", "human-A-2"]
    assert updated.experiment_history == first.experiment_history
    second = start_memory_thread(graph, "doctor-session-B", _completed_fixture("B"))
    assert second.dataset_ref != updated.dataset_ref
    assert [message.id for message in second.messages] == ["human-B-1"]
    assert restore_thread_state(graph, "doctor-session-A") == updated
    info = inspect_thread(graph, "doctor-session-A")

    print("TASK 17 — LANGGRAPH MEMORY")
    print("Memory backend: InMemorySaver; process lifetime only")
    print(f"Thread A: checkpoint saved={bool(info.checkpoint_ids)}; stage={info.stage}; attempts={info.experiment_count}")
    print(f"Thread A: diagnosis={len(updated.diagnosis_findings)}; research={len(updated.research_evidence)}; completed={len(updated.experiment_history)}")
    print(f"Thread A: best model reference preserved={updated.best_model_ref == first.best_model_ref}; messages={info.message_count}")
    print(f"Thread B: independent={second.dataset_ref != updated.dataset_ref}; messages={len(second.messages)}")
    print("Checkpoint reads triggered training: no; Gemini API calls: 0")
    print("All experiment results above are synthetic checkpoint fixtures, not new measurements.")
    print("Memory demonstration passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
