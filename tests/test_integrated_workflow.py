"""Offline Task 8 checks for the four real, validated agent nodes."""

from __future__ import annotations

import json
from unittest.mock import MagicMock

import httpx
from langchain_core.messages import HumanMessage
from langchain_google_genai.chat_models import GoogleAPIError, GoogleRateLimitError
from pydantic import ValidationError
import pytest

from neural_network_doctor.agents.research import ResearchSource
from neural_network_doctor.graph.integrated_workflow import (
    MAX_INTEGRATED_TRACE_ENTRIES, build_integrated_graph, invoke_integrated_graph,
)
from neural_network_doctor.graph.state import (
    DiagnosisFinding, DoctorState, ExperimentProtocol, ExperimentResult,
    FailedExperiment, ModificationProposal, OptimizationObjective, ResearchEvidence,
)
from neural_network_doctor.utils.metrics import StandardMetrics


def _source() -> ResearchSource:
    return ResearchSource(
        source_id="keras_dropout",
        title="Keras Dropout documentation",
        source_reference="https://keras.io/api/layers/regularization_layers/dropout/",
        excerpt="Dropout randomly sets input units to zero during training and can help prevent overfitting.",
    )


def _state(*, history: bool = True, limit: int = 3) -> DoctorState:
    objective = OptimizationObjective(metric_name="validation_accuracy", direction="maximize")
    protocol = ExperimentProtocol(
        dataset_ref="synthetic-data", validation_split_ref="fixed-validation",
        optimization_objective=objective, training_epochs=10, random_seed=42,
        initialization="from_scratch",
    )
    return DoctorState(
        model_ref="baseline.keras", architecture_summary="Two dense hidden layers.",
        dataset_ref="synthetic-data", optimization_objective=objective,
        evaluation_metrics=StandardMetrics(
            training_accuracy=0.97, validation_accuracy=0.71,
            training_loss=0.10, validation_loss=0.88,
        ),
        baseline_metrics=StandardMetrics(validation_accuracy=0.72),
        baseline_protocol=protocol, experiment_protocol=protocol,
        experiment_history=[ExperimentResult(
            experiment_number=1, validation_metrics=StandardMetrics(validation_accuracy=0.79),
            model_ref="preexisting-trial.keras", protocol=protocol,
        )] if history else [],
        current_experiment=1 if history else 0, max_experiments=limit,
        messages=[HumanMessage(content="offline test", id="user-1")],
    )


def _diagnosis() -> dict[str, object]:
    return {
        "findings": [{
            "issue": "Possible overfitting",
            "evidence": "Training accuracy is 0.97 and latest validation accuracy is 0.71.",
            "certainty": "suspected",
        }],
        "summary": "The observed accuracy gap may be consistent with overfitting.",
    }


def _research() -> dict[str, object]:
    return {
        "recommendations": [{
            "source_id": "keras_dropout",
            "related_issue": "Possible overfitting",
            "recommendation": "Consider testing dropout as a regularization option.",
            "supporting_quote": "can help prevent overfitting",
            "supporting_rationale": "The excerpt discusses dropout for overfitting; the model-specific effect is unknown.",
        }],
        "summary": "This source suggests a possible experiment, not a measured improvement.",
    }


def _modification() -> dict[str, object]:
    return {
        "proposals": [{
            "kind": "dropout", "parameters": {"rate": 0.25},
            "rationale": "Test this supported change for a suspected issue.",
            "research_evidence_index": 0,
        }],
        "summary": "A controlled experiment is proposed; improvement is unmeasured.",
    }


def _evaluation(decision: str = "continue") -> dict[str, object]:
    return {
        "interpretation": "improvement_observed",
        "findings": ["A single measured run needs confirmation."],
        "summary": "The evidence warrants cautious interpretation.",
        "recommended_decision": decision,
        "rationale": "Another controlled attempt may help assess repeatability.",
    }


def _mock_stage(
    response: object = None, *, error: Exception | None = None,
    name: str = "", order: list[str] | None = None,
) -> tuple[MagicMock, MagicMock]:
    client = MagicMock()
    runnable = client.with_structured_output.return_value

    def invoke(messages: object, **kwargs: object) -> object:
        if order is not None:
            order.append(name)
        if error is not None:
            raise error
        return response

    runnable.invoke.side_effect = invoke
    return MagicMock(return_value=client), runnable


def _factories(
    *, diagnosis: object = None, research: object = None,
    modification: object = None, evaluation: object = None,
    errors: dict[str, Exception] | None = None,
    order: list[str] | None = None,
) -> dict[str, tuple[MagicMock, MagicMock]]:
    responses = {
        "diagnosis": _diagnosis() if diagnosis is None else diagnosis,
        "research": _research() if research is None else research,
        "modification": _modification() if modification is None else modification,
        "evaluation": _evaluation() if evaluation is None else evaluation,
    }
    return {
        name: _mock_stage(response, error=(errors or {}).get(name), name=name, order=order)
        for name, response in responses.items()
    }


def _invoke(
    state: DoctorState, mocks: dict[str, tuple[MagicMock, MagicMock]],
    *, sources: tuple[ResearchSource, ...] = (_source(),), debug_api: bool = False,
) -> DoctorState:
    return invoke_integrated_graph(
        state, research_sources=sources,
        diagnosis_client_factory=mocks["diagnosis"][0],
        research_client_factory=mocks["research"][0],
        modification_client_factory=mocks["modification"][0],
        evaluation_client_factory=mocks["evaluation"][0],
        debug_api=debug_api,
    )


def _statuses(state: DoctorState) -> list[str]:
    return [entry.note.split(":", 1)[0] for entry in state.execution_trace[-4:]]


def test_all_four_agents_run_in_order_with_real_intermediate_state() -> None:
    order: list[str] = []
    mocks = _factories(order=order)
    original = _state()
    before = original.model_dump_json()
    result = _invoke(original, mocks)

    assert order == ["diagnosis", "research", "modification", "evaluation"]
    assert [item.node for item in result.execution_trace] == order
    assert _statuses(result) == ["executed"] * 4
    assert [item.received_stage for item in result.execution_trace] == [
        "input", "diagnosis", "research", "modification",
    ]
    assert result.stage == "evaluation"
    assert result.diagnosis_findings[0].issue == "Possible overfitting"
    assert "keras_dropout | Keras Dropout documentation" in result.research_evidence[0].source
    assert result.proposed_modifications[0].research_evidence_index == 0
    assert result.proposed_modifications[0].kind == "dropout"
    assert result.best_model_ref == "preexisting-trial.keras"
    assert result.best_validation_score == 0.79
    assert result.evaluation_decision == "continue"
    assert any("+0.07 (+7 percentage points)" in item for item in result.evaluation_findings)
    assert result.current_experiment == original.current_experiment
    assert result.experiment_history == original.experiment_history
    assert result.failed_experiments == original.failed_experiments
    assert result.baseline_protocol == original.baseline_protocol
    assert result.experiment_protocol == original.experiment_protocol
    assert result.optimization_objective == original.optimization_objective
    assert original.model_dump_json() == before

    research_payload = json.loads(mocks["research"][1].invoke.call_args.args[0][1].content)
    assert research_payload["diagnosis_findings"][0]["issue"] == "Possible overfitting"
    assert research_payload["diagnosis_summary"] == result.diagnosis_summary
    assert research_payload["sources"][0]["source_id"] == "keras_dropout"
    modification_payload = json.loads(mocks["modification"][1].invoke.call_args.args[0][1].content)
    assert modification_payload["research_evidence"][0]["source"] == result.research_evidence[0].source
    evaluation_payload = json.loads(mocks["evaluation"][1].invoke.call_args.args[0][1].content)
    assert evaluation_payload["baseline_score"] == "0.72"
    assert evaluation_payload["completed_experiments"][0]["score"] == "0.79"
    assert "proposed_modifications" not in evaluation_payload
    assert len(result.messages) == 1 and result.messages[0].id == "user-1"
    assert DoctorState.model_validate_json(result.model_dump_json()) == result


def test_first_three_agents_run_but_evaluation_skips_without_history() -> None:
    order: list[str] = []
    mocks = _factories(order=order)
    original = _state(history=False)
    result = _invoke(original, mocks)
    assert order == ["diagnosis", "research", "modification"]
    mocks["evaluation"][0].assert_not_called()
    assert _statuses(result) == ["executed", "executed", "executed", "skipped"]
    assert result.proposed_modifications
    assert result.evaluation_summary == "No completed experiment has a measured result."
    assert result.evaluation_decision is None
    assert result.experiment_history == [] and result.current_experiment == 0
    assert result.best_model_ref is None and result.best_validation_score is None


def test_no_diagnostic_measurements_skips_all_llm_stages_and_clears_stale_outputs() -> None:
    mocks = _factories()
    state = _state(history=False).with_updates(
        evaluation_metrics=None, baseline_metrics=None,
        diagnosis_findings=[DiagnosisFinding(issue="Old", evidence="Old")],
        diagnosis_summary="Old", research_evidence=[ResearchEvidence(source="old", recommendation="old")],
        research_summary="Old", proposed_modifications=[ModificationProposal(
            kind="dropout", parameters={"rate": 0.25}, rationale="old", research_evidence_index=0,
        )], modification_summary="Old", errors=["Inspection: unrelated failure"],
    )
    result = _invoke(state, mocks)
    assert _statuses(result) == ["skipped"] * 4
    assert not result.diagnosis_findings and not result.research_evidence
    assert not result.proposed_modifications
    assert result.errors == ["Inspection: unrelated failure"]
    for factory, _ in mocks.values():
        factory.assert_not_called()


def test_empty_diagnosis_findings_do_not_trigger_downstream_inference() -> None:
    mocks = _factories(diagnosis={"findings": [], "summary": "No supported diagnosis was established."})
    result = _invoke(_state(history=False), mocks)
    mocks["research"][0].assert_not_called()
    mocks["modification"][0].assert_not_called()
    mocks["evaluation"][0].assert_not_called()
    assert _statuses(result) == ["executed", "skipped", "skipped", "skipped"]
    assert result.diagnosis_findings == []


def test_missing_sources_skip_research_and_modification_without_fabrication() -> None:
    mocks = _factories()
    result = _invoke(_state(history=False), mocks, sources=())
    assert _statuses(result) == ["executed", "skipped", "skipped", "skipped"]
    mocks["research"][0].assert_not_called()
    mocks["modification"][0].assert_not_called()
    assert result.research_evidence == [] and result.proposed_modifications == []


@pytest.mark.parametrize("bad_research", [
    {"recommendations": [{**_research()["recommendations"][0], "source_id": "invented"}], "summary": "Unverified."},
    {"recommendations": [{**_research()["recommendations"][0], "supporting_quote": "not in excerpt"}], "summary": "Unverified."},
])
def test_invalid_research_never_reaches_modification(bad_research: dict[str, object]) -> None:
    mocks = _factories(research=bad_research)
    result = _invoke(_state(history=False), mocks)
    assert _statuses(result) == ["executed", "failed", "skipped", "skipped"]
    assert result.research_evidence == [] and result.proposed_modifications == []
    assert result.errors == ["Research: Gemini returned invalid or unsupported research evidence."]
    mocks["modification"][0].assert_not_called()


def test_research_recommendation_wording_is_preserved_for_modification() -> None:
    response = {
        "recommendations": [{
            **_research()["recommendations"][0],
            "recommendation": "Apply dropout now if validation loss rises.",
        }],
        "summary": "A source-grounded option was found.",
    }
    mocks = _factories(research=response)
    result = _invoke(_state(history=False), mocks)
    assert _statuses(result) == ["executed", "executed", "executed", "skipped"]
    assert response["recommendations"][0]["recommendation"] in result.research_evidence[0].recommendation
    assert not result.errors


def test_valid_empty_research_and_modification_outputs_are_not_failure() -> None:
    mocks = _factories(research={"recommendations": [], "summary": "No relevant excerpt."})
    result = _invoke(_state(history=False), mocks)
    assert _statuses(result) == ["executed", "executed", "skipped", "skipped"]
    assert not result.errors
    mocks["modification"][0].assert_not_called()

    mocks = _factories(modification={
        "proposals": [], "summary": "No responsible modification is supported by the supplied evidence.",
    })
    result = _invoke(_state(history=False), mocks)
    assert _statuses(result) == ["executed", "executed", "executed", "skipped"]
    assert result.proposed_modifications == []


def test_invalid_modification_is_cleared_but_independent_history_is_evaluated() -> None:
    bad = _modification()
    bad["proposals"] = [{**bad["proposals"][0], "parameters": {"rate": 0.9}}]
    mocks = _factories(modification=bad)
    result = _invoke(_state(), mocks)
    assert _statuses(result) == ["executed", "executed", "failed", "executed"]
    assert result.proposed_modifications == []
    assert result.best_model_ref == "preexisting-trial.keras"
    assert result.evaluation_decision == "continue"
    assert any(error.startswith("Modification: ") for error in result.errors)


@pytest.mark.parametrize(("stage", "error"), [
    ("diagnosis", GoogleRateLimitError("secret provider details")),
    ("research", httpx.ReadTimeout("secret provider details")),
    ("modification", GoogleRateLimitError("secret provider details")),
    ("evaluation", httpx.ReadTimeout("secret provider details")),
])
def test_provider_failures_are_sanitized_and_downstream_guards_apply(
    stage: str, error: Exception,
) -> None:
    mocks = _factories(errors={stage: error})
    result = _invoke(_state(), mocks)
    assert "secret provider details" not in result.model_dump_json()
    assert any(item.note.startswith("failed:") for item in result.execution_trace)
    assert any(item.startswith(stage.capitalize() + ": ") for item in result.errors)
    if stage == "diagnosis":
        mocks["research"][0].assert_not_called()
        mocks["modification"][0].assert_not_called()
        assert not result.diagnosis_findings
    if stage == "research":
        mocks["modification"][0].assert_not_called()
        assert not result.research_evidence
    if stage == "modification":
        assert not result.proposed_modifications
    if stage == "evaluation":
        assert result.best_model_ref == "preexisting-trial.keras"
        assert result.evaluation_decision is None


@pytest.mark.parametrize("stage", ["diagnosis", "research", "modification", "evaluation"])
def test_opt_in_api_diagnostic_identifies_failing_agent_and_server_status(stage: str) -> None:
    error = GoogleAPIError(
        code=503,
        response_json={"status": "UNAVAILABLE", "message": "secret key and private prompt"},
        response=None,
    )
    mocks = _factories(errors={stage: error})
    result = _invoke(_state(), mocks, debug_api=True)
    own_error = next(item for item in result.errors if item.startswith(stage.capitalize() + ": "))
    assert own_error.endswith(
        f"API diagnostic: agent={stage.capitalize()}; exception=GoogleAPIError; "
        "http_status=503; category=UNAVAILABLE; retryable=yes"
    )
    assert "secret" not in result.model_dump_json()
    assert "private prompt" not in result.model_dump_json()
    assert all("API diagnostic" not in item.note for item in result.execution_trace)
    if stage == "diagnosis":
        mocks["research"][0].assert_not_called()
        mocks["modification"][0].assert_not_called()


def test_api_diagnostic_is_absent_by_default_for_same_server_error() -> None:
    error = GoogleAPIError(
        code=503, response_json={"status": "UNAVAILABLE", "message": "secret"},
        response=None,
    )
    result = _invoke(_state(), _factories(errors={"diagnosis": error}))
    assert result.errors[0] == "Diagnosis: Gemini service is temporarily unavailable. Try again later."
    assert "API diagnostic" not in result.model_dump_json()


@pytest.mark.parametrize("stage", ["diagnosis", "research", "modification", "evaluation"])
def test_connection_failure_is_actionable_and_does_not_expose_details(stage: str) -> None:
    result = _invoke(_state(), _factories(errors={stage: httpx.ConnectError("private details")}))
    assert any(error == f"{stage.capitalize()}: Could not connect to Gemini. Check network access."
               for error in result.errors)
    assert "private details" not in result.model_dump_json()


def test_integrated_graph_forwards_optional_evaluation_correction_only() -> None:
    mocks = _factories()
    evaluation = mocks["evaluation"][1]
    evaluation.invoke.side_effect = [
        {**_evaluation(), "summary": " "},
        _evaluation(),
    ]
    result = invoke_integrated_graph(
        _state(), research_sources=(_source(),),
        diagnosis_client_factory=mocks["diagnosis"][0],
        research_client_factory=mocks["research"][0],
        modification_client_factory=mocks["modification"][0],
        evaluation_client_factory=mocks["evaluation"][0],
        evaluation_retry_invalid_response=True,
    )
    assert result.errors == []
    assert result.evaluation_decision == "continue"
    assert evaluation.invoke.call_count == 2
    for stage in ("diagnosis", "research", "modification"):
        assert mocks[stage][1].invoke.call_count == 1


def test_agent_interpretations_are_preserved_without_changing_verified_state() -> None:
    mocks = _factories(diagnosis={"findings": [{
        "issue": "Possible overfitting", "evidence": "Validation accuracy is 0.99.",
        "certainty": "suspected",
    }], "summary": "Unsupported."})
    result = _invoke(_state(history=False), mocks)
    assert _statuses(result) == ["executed", "executed", "executed", "skipped"]
    assert result.diagnosis_findings[0].evidence == "Validation accuracy is 0.99."
    assert result.research_evidence

    mocks = _factories(evaluation={**_evaluation(), "interpretation": "no_improvement"})
    result = _invoke(_state(), mocks)
    assert _statuses(result) == ["executed", "executed", "executed", "executed"]
    assert result.best_model_ref == "preexisting-trial.keras"
    assert result.evaluation_summary == _evaluation()["summary"]
    assert any("+0.07" in finding for finding in result.evaluation_findings)
    assert all("secret" not in entry.note for entry in result.execution_trace)


@pytest.mark.parametrize("stage", ["diagnosis", "research", "modification", "evaluation"])
def test_malformed_structured_response_fails_only_its_stage(stage: str) -> None:
    mocks = _factories(**{stage: {}})
    result = _invoke(_state(), mocks)
    assert result.execution_trace[[
        "diagnosis", "research", "modification", "evaluation",
    ].index(stage)].note.startswith("failed:")
    assert any(error.startswith(stage.capitalize() + ": ") for error in result.errors)
    if stage in ("diagnosis", "research"):
        mocks["modification"][0].assert_not_called()
    if stage == "evaluation":
        assert result.best_model_ref == "preexisting-trial.keras"


@pytest.mark.parametrize("change", [
    {"baseline_metrics": None},
    {"baseline_protocol": None},
    {"baseline_protocol": "mismatch"},
])
def test_evaluation_blocks_missing_or_incompatible_baseline(
    change: dict[str, object],
) -> None:
    state = _state()
    if change.get("baseline_protocol") == "mismatch":
        change = {"baseline_protocol": state.baseline_protocol.model_copy(update={
            "validation_split_ref": "different-split",
        })}
    state = state.with_updates(**change)
    mocks = _factories()
    result = _invoke(state, mocks)
    mocks["evaluation"][0].assert_not_called()
    assert _statuses(result)[-1] == "skipped"
    assert result.best_model_ref is None and result.best_validation_score is None
    assert result.experiment_history == state.experiment_history


def test_attempt_limit_and_failed_records_survive_integration() -> None:
    state = _state(limit=2).with_updates(
        current_experiment=2,
        failed_experiments=[FailedExperiment(experiment_number=2, error="pre-existing failed run")],
    )
    mocks = _factories(evaluation=_evaluation(decision="continue"))
    result = _invoke(state, mocks)
    assert result.current_experiment == 2 and result.max_experiments == 2
    assert result.failed_experiments == state.failed_experiments
    assert result.evaluation_decision == "stop"
    assert "limit" in result.evaluation_summary.lower()


def test_retry_clears_stale_outputs_and_errors_without_mutating_original() -> None:
    mocks = _factories()
    successful = _invoke(_state(), mocks)
    original = successful.model_dump_json()
    retry_mocks = _factories(errors={"diagnosis": GoogleRateLimitError("secret")})
    retried = _invoke(successful, retry_mocks)
    assert successful.model_dump_json() == original
    assert not retried.diagnosis_findings and not retried.research_evidence
    assert not retried.proposed_modifications
    assert retried.research_summary and retried.modification_summary
    assert retried.best_model_ref == "preexisting-trial.keras"
    assert _statuses(retried) == ["failed", "skipped", "skipped", "executed"]
    assert len(retried.messages) == 1

    recovered = _invoke(retried, _factories())
    assert _statuses(recovered) == ["executed"] * 4
    assert not recovered.errors
    assert len(recovered.messages) == 1


def test_research_failure_after_success_clears_evidence_and_proposals() -> None:
    successful = _invoke(_state(), _factories())
    mocks = _factories(errors={"research": httpx.ReadTimeout("private provider response")})
    retried = _invoke(successful, mocks)
    assert retried.diagnosis_findings and retried.diagnosis_summary
    assert not retried.research_evidence and not retried.proposed_modifications
    assert retried.research_summary is None
    assert _statuses(retried) == ["executed", "failed", "skipped", "executed"]
    mocks["modification"][0].assert_not_called()
    assert retried.experiment_history == successful.experiment_history
    assert "private provider response" not in retried.model_dump_json()


def test_success_preserves_unrelated_error_without_marking_agent_failure() -> None:
    state = _state().with_updates(errors=["Inspection: pre-existing issue"])
    result = _invoke(state, _factories())
    assert result.errors == ["Inspection: pre-existing issue"]
    assert _statuses(result) == ["executed"] * 4


def test_trace_is_compact_and_does_not_repeat_sensitive_prior_text() -> None:
    state = _state(history=False).with_updates(
        execution_trace=[{
            "node": "inspection", "received_stage": "input", "note": f"prior {number}",
        } for number in range(MAX_INTEGRATED_TRACE_ENTRIES)],
    )
    result = _invoke(state, _factories())
    assert len(result.execution_trace) == MAX_INTEGRATED_TRACE_ENTRIES
    assert [entry.node for entry in result.execution_trace[-4:]] == [
        "diagnosis", "research", "modification", "evaluation",
    ]
    assert all("api_key" not in entry.note.lower() for entry in result.execution_trace[-4:])


def test_source_ids_and_input_state_are_validated_before_any_call() -> None:
    mocks = _factories()
    with pytest.raises(ValueError, match="unique"):
        _invoke(_state(), mocks, sources=(_source(), _source()))
    with pytest.raises(ValidationError):
        invoke_integrated_graph(
            {**_state().model_dump(mode="python"), "current_experiment": 4},
            research_sources=(_source(),),
            diagnosis_client_factory=mocks["diagnosis"][0],
            research_client_factory=mocks["research"][0],
            modification_client_factory=mocks["modification"][0],
            evaluation_client_factory=mocks["evaluation"][0],
        )
    for factory, _ in mocks.values():
        factory.assert_not_called()


def test_graph_structure_uses_four_agent_nodes_not_placeholders() -> None:
    graph = build_integrated_graph(
        (_source(),),
        diagnosis_client_factory=MagicMock(), research_client_factory=MagicMock(),
        modification_client_factory=MagicMock(), evaluation_client_factory=MagicMock(),
    )
    assert set(graph.nodes) == {"__start__", "diagnosis", "research", "modification", "evaluation"}
    edges = {(edge.source, edge.target) for edge in graph.get_graph().edges}
    assert edges == {
        ("__start__", "diagnosis"), ("diagnosis", "research"),
        ("research", "modification"), ("modification", "evaluation"),
        ("evaluation", "__end__"),
    }
