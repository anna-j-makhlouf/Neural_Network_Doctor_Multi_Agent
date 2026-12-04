"""Task 15 routing uses real conditional edges without training or Gemini."""

from __future__ import annotations

import pytest
from unittest.mock import MagicMock
from pydantic import ValidationError

from neural_network_doctor.agents.research import ResearchSource
from neural_network_doctor.graph.conditional_routing import (
    build_conditional_routing_graph, decide_next_route, invoke_conditional_routing_graph,
)
from agent_chain import invoke_integrated_graph
from neural_network_doctor.graph.state import (
    DiagnosisFinding, DoctorState, ExperimentProtocol, ExperimentResult,
    FailedExperiment, ModificationProposal, OptimizationObjective, ResearchEvidence,
)
from neural_network_doctor.utils.metrics import StandardMetrics


def _first() -> DoctorState:
    issue = "Possible optimization issue"
    return DoctorState(
        model_ref="trusted-source-model", architecture_summary="Supported Dense classifier.",
        dataset_ref="fixture-dataset",
        optimization_objective=OptimizationObjective(
            metric_name="validation_accuracy", direction="maximize",
        ),
        diagnosis_findings=[DiagnosisFinding(
            issue=issue, evidence="A supplied local observation supports testing.",
        )],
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


def _evaluated(*, attempts: int = 1, decision: str = "continue") -> DoctorState:
    first = _first()
    protocol = ExperimentProtocol(
        dataset_ref=first.dataset_ref,
        validation_split_ref="fixed-split",
        optimization_objective=first.optimization_objective,
        training_epochs=5, random_seed=42, initialization="from_scratch",
    )
    history = [ExperimentResult(
        experiment_number=number,
        validation_metrics=StandardMetrics(validation_accuracy=0.7 + number * 0.05),
        model_ref=f"candidate-{number}.keras", protocol=protocol,
    ) for number in range(1, attempts + 1)]
    return first.with_updates(
        baseline_metrics=StandardMetrics(validation_accuracy=0.7),
        baseline_protocol=protocol, experiment_protocol=protocol,
        current_experiment=attempts, experiment_history=history,
        evaluation_decision=decision, stage="evaluation",
    )


def test_first_experiment_readiness_uses_actual_continue_branch() -> None:
    initial = _first()
    result = invoke_conditional_routing_graph(initial)
    assert decide_next_route(initial) == "continue"
    assert result.routing_decision == "continue"
    assert "first proposal" in result.routing_reason
    assert result.stage == initial.stage
    assert result.execution_trace[-1].node == "routing"
    assert result.current_experiment == 0 and result.experiment_history == []
    assert result.proposed_modifications == initial.proposed_modifications
    assert DoctorState.model_validate_json(result.model_dump_json()) == result


@pytest.mark.parametrize("attempts", [1, 2])
def test_evaluated_continue_with_remaining_budget(attempts: int) -> None:
    initial = _evaluated(attempts=attempts)
    result = invoke_conditional_routing_graph(initial)
    assert result.routing_decision == "continue"
    assert f"{3 - attempts} attempts remain" in result.routing_reason
    assert result.current_experiment == attempts
    assert result.experiment_history == initial.experiment_history


@pytest.mark.parametrize("initial,reason", [
    (_evaluated(decision="stop"), "recommends stopping"),
    (_evaluated(attempts=3), "budget exhausted"),
    (_first().with_updates(proposed_modifications=[]), "no usable"),
    (_first().with_updates(research_evidence=[]), "evidence is missing"),
    (_first().with_updates(errors=["An agent failed."]), "blocking errors"),
    (_evaluated().with_updates(evaluation_decision=None), "unavailable"),
    (_evaluated().with_updates(current_experiment=2), "unresolved"),
    (_first().with_updates(evaluation_decision="continue"), "cannot authorize"),
])
def test_finish_routes_are_deterministic_and_preserve_records(
    initial: DoctorState, reason: str,
) -> None:
    result = invoke_conditional_routing_graph(initial)
    assert decide_next_route(initial) == "finish"
    assert result.routing_decision == "finish" and reason in result.routing_reason
    assert result.stage == "finished"
    assert result.execution_trace[-1].node == "routing"
    assert result.current_experiment == initial.current_experiment
    assert result.experiment_history == initial.experiment_history
    assert result.failed_experiments == initial.failed_experiments
    assert result.baseline_metrics == initial.baseline_metrics
    assert result.best_model_ref == initial.best_model_ref


def test_invalid_proposal_and_incompatible_protocol_finish() -> None:
    invalid = _first().proposed_modifications[0].model_copy(
        update={"parameters": {"value": -0.1}},
    )
    assert invoke_conditional_routing_graph(
        _first().with_updates(proposed_modifications=[invalid]),
    ).routing_decision == "finish"
    measured = _evaluated()
    incompatible = measured.baseline_protocol.model_copy(update={"training_epochs": 6})
    result = invoke_conditional_routing_graph(measured.with_updates(baseline_protocol=incompatible))
    assert result.routing_decision == "finish"
    assert "protocols are not comparable" in result.routing_reason


def test_all_failed_attempts_and_missing_decision_finish() -> None:
    first = _first()
    result = invoke_conditional_routing_graph(first.with_updates(
        current_experiment=2,
        failed_experiments=[FailedExperiment(experiment_number=1, error="Failed."),
                            FailedExperiment(experiment_number=2, error="Failed.")],
    ))
    assert result.routing_decision == "finish"
    assert result.failed_experiments[1].experiment_number == 2


def test_best_model_and_measured_scores_survive_route() -> None:
    initial = _evaluated().with_updates(
        best_model_ref="candidate-1.keras", best_validation_score=0.75,
    )
    result = invoke_conditional_routing_graph(initial)
    assert result.routing_decision == "continue"
    assert result.best_model_ref == initial.best_model_ref
    assert result.best_validation_score == initial.best_validation_score
    assert result.experiment_history == initial.experiment_history


def test_graph_exposes_both_real_conditional_edges_and_terminates() -> None:
    graph = build_conditional_routing_graph()
    edges = graph.get_graph().edges
    destinations = {edge.target for edge in edges}
    assert {"routing_continue", "routing_finish"}.issubset(destinations)
    for state in (_first(), _evaluated(decision="stop")):
        result = invoke_conditional_routing_graph(state)
        assert len(result.execution_trace) == 1


def test_routing_never_runs_training_or_experiment_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    import tensorflow as tf
    from neural_network_doctor.tools.experiment_tool import ExperimentToolContext

    def forbidden(*args, **kwargs):
        raise AssertionError("Routing must not execute a model or experiment tool")

    monkeypatch.setattr(tf.keras.Model, "fit", forbidden)
    monkeypatch.setattr(ExperimentToolContext, "execute", forbidden)
    assert invoke_conditional_routing_graph(_first()).routing_decision == "continue"


def test_invalid_state_is_rejected_at_graph_boundary() -> None:
    with pytest.raises(ValidationError):
        invoke_conditional_routing_graph({"current_experiment": 4, "max_experiments": 3})


def test_integrated_opt_in_routes_without_changing_default() -> None:
    initial = DoctorState()
    factories = {
        f"{name}_client_factory": lambda: (_ for _ in ()).throw(AssertionError("Unexpected Gemini call"))
        for name in ("diagnosis", "research", "modification", "evaluation")
    }
    ordinary = invoke_integrated_graph(initial, **factories)
    routed = invoke_integrated_graph(initial, conditional_routing=True, **factories)
    assert ordinary.routing_decision is None
    assert routed.routing_decision == "finish"
    assert routed.stage == "finished"
    assert routed.execution_trace[-1].node == "routing"
    assert [item.node for item in routed.execution_trace[:-1]] == [
        "diagnosis", "research", "modification", "evaluation",
    ]


def test_integrated_opt_in_runs_four_agents_then_continue_edge() -> None:
    source = ResearchSource(
        source_id="keras_dropout", title="Keras Dropout documentation",
        source_reference="https://keras.io/api/layers/regularization_layers/dropout/",
        excerpt="Dropout randomly sets input units to zero during training and can help prevent overfitting.",
    )
    responses = {
        "diagnosis": {
            "findings": [{
                "issue": "Possible overfitting",
                "evidence": "Training accuracy is 0.97 and latest validation accuracy is 0.71.",
                "certainty": "suspected",
            }],
            "summary": "The observed gap may be consistent with overfitting.",
        },
        "research": {
            "recommendations": [{
                "source_id": "keras_dropout", "related_issue": "Possible overfitting",
                "recommendation": "Consider testing dropout as a regularization option.",
                "supporting_quote": "can help prevent overfitting",
                "supporting_rationale": "The source describes a possible option; its effect here is unknown.",
            }],
            "summary": "The source suggests an experiment, not a measured improvement.",
        },
        "modification": {
            "proposals": [{
                "kind": "dropout", "parameters": {"rate": 0.25},
                "rationale": "Test this supported change for a suspected issue.",
                "research_evidence_index": 0,
            }],
            "summary": "A controlled experiment is proposed; improvement is unmeasured.",
        },
        "evaluation": {
            "interpretation": "improvement_observed",
            "findings": ["A single measured run needs confirmation."],
            "summary": "The evidence warrants cautious interpretation.",
            "recommended_decision": "continue",
            "rationale": "Another controlled attempt may help assess repeatability.",
        },
    }
    factories = {}
    for name, response in responses.items():
        client = MagicMock()
        client.with_structured_output.return_value.invoke.return_value = response
        factories[f"{name}_client_factory"] = lambda client=client: client
    initial = _evaluated().with_updates(evaluation_metrics=StandardMetrics(
        training_accuracy=0.97, validation_accuracy=0.71,
        training_loss=0.10, validation_loss=0.88,
    ))
    result = invoke_integrated_graph(
        initial, research_sources=(source,), conditional_routing=True, **factories,
    )
    assert result.routing_decision == "continue"
    assert [item.node for item in result.execution_trace] == [
        "diagnosis", "research", "modification", "evaluation", "routing",
    ]
    assert result.current_experiment == initial.current_experiment
    assert result.experiment_history == initial.experiment_history


def test_deliberately_empty_proposals_after_an_experiment_get_a_clear_reason() -> None:
    initial = _evaluated().with_updates(
        proposed_modifications=[], modification_summary="No further change is worth testing.",
    )
    result = invoke_conditional_routing_graph(initial)
    assert result.routing_decision == "finish"
    assert result.routing_reason == "the Modification agent found no further experiment worth testing"
