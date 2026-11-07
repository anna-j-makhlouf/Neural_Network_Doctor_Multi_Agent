"""Run the deterministic LangGraph foundation without external services."""

from __future__ import annotations

from neural_network_doctor.graph.state import DoctorState
from neural_network_doctor.graph.workflow import build_doctor_graph, invoke_doctor_graph


def main() -> None:
    initial_state = DoctorState()
    graph = build_doctor_graph()
    result = invoke_doctor_graph(initial_state, graph)

    stages = [entry.node for entry in result.execution_trace]
    print("Task 2B placeholder workflow (no model or LLM work)")
    print("Executed stages: " + " -> ".join(stages))
    print(
        "Final state: "
        f"stage={result.stage}, current_experiment={result.current_experiment}, "
        f"experiment_history={len(result.experiment_history)}, "
        f"diagnoses={len(result.diagnosis_findings)}, "
        f"research_evidence={len(result.research_evidence)}, "
        f"modifications={len(result.proposed_modifications)}"
    )
    print("Execution trace:")
    for entry in result.execution_trace:
        print(f"- {entry.node} received stage '{entry.received_stage}': {entry.note}")


if __name__ == "__main__":
    main()
