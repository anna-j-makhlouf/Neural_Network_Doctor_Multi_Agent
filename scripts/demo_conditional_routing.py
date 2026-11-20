"""Show real LangGraph continue/finish edges with synthetic state fixtures."""

from __future__ import annotations

from neural_network_doctor.graph.conditional_routing import invoke_conditional_routing_graph
from neural_network_doctor.graph.state import (
    DiagnosisFinding, DoctorState, ExperimentProtocol, ExperimentResult,
    ModificationProposal, OptimizationObjective, ResearchEvidence,
)
from neural_network_doctor.utils.metrics import StandardMetrics


def _first() -> DoctorState:
    issue = "Possible optimization issue"
    return DoctorState(
        model_ref="synthetic-source-reference",
        architecture_summary="Supplied Dense classifier summary.",
        dataset_ref="synthetic-dataset-reference",
        optimization_objective=OptimizationObjective(
            metric_name="validation_accuracy", direction="maximize",
        ),
        diagnosis_findings=[DiagnosisFinding(issue=issue, evidence="Supplied fixture evidence.")],
        research_evidence=[ResearchEvidence(
            source="local fixture",
            recommendation=f"For {issue}: Consider testing a learning rate change as an experiment.",
        )],
        proposed_modifications=[ModificationProposal(
            kind="learning_rate", parameters={"value": 0.003},
            rationale="Test one supported setting under a comparable protocol.",
            research_evidence_index=0,
        )],
    )


def _measured_fixture(*, attempts: int, decision: str) -> DoctorState:
    first = _first()
    protocol = ExperimentProtocol(
        dataset_ref=first.dataset_ref, validation_split_ref="synthetic-fixed-split",
        optimization_objective=first.optimization_objective,
        training_epochs=5, random_seed=42, initialization="from_scratch",
    )
    results = [ExperimentResult(
        experiment_number=number,
        validation_metrics=StandardMetrics(validation_accuracy=0.7 + number * 0.05),
        model_ref=f"synthetic-candidate-{number}", protocol=protocol,
    ) for number in range(1, attempts + 1)]
    return first.with_updates(
        baseline_metrics=StandardMetrics(validation_accuracy=0.7),
        baseline_protocol=protocol, experiment_protocol=protocol,
        current_experiment=attempts, experiment_history=results,
        evaluation_decision=decision, stage="evaluation",
    )


def main() -> int:
    first = _first()
    scenarios = [
        ("first experiment ready", first),
        ("evaluated continue", _measured_fixture(attempts=1, decision="continue")),
        ("explicit stop", _measured_fixture(attempts=1, decision="stop")),
        ("budget exhausted", _measured_fixture(attempts=3, decision="continue")),
        ("missing proposal", first.with_updates(proposed_modifications=[])),
        ("unresolved attempt", _measured_fixture(attempts=1, decision="continue").with_updates(
            current_experiment=2,
        )),
    ]
    print("Task 15: conditional LangGraph routing")
    print("All model references and measurements below are synthetic routing fixtures.")
    for label, state in scenarios:
        result = invoke_conditional_routing_graph(state)
        print(f"{label}: {result.routing_decision}; {result.routing_reason}")
        print(f"  attempts={result.current_experiment}/{result.max_experiments}; edge={result.execution_trace[-1].note}")
        if result.current_experiment != state.current_experiment or result.experiment_history != state.experiment_history:
            raise AssertionError("Routing changed experiment records")
    print("No models were trained. No experiment tool or Gemini API call was made.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
