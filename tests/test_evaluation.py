"""Offline tests for deterministic Task 7 experiment evaluation."""

from __future__ import annotations

import json
import warnings
from contextlib import contextmanager
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_google_genai.chat_models import (
    GoogleAPIError, GoogleAuthenticationError, GooglePermissionDeniedError, GoogleRateLimitError,
)
from pydantic import SecretStr, ValidationError

from neural_network_doctor.agents.evaluation import (
    MAX_RECORDED_ATTEMPTS, EvaluationEvidenceError, EvaluationReport,
    assess_evaluation, evaluation_messages,
    validate_evaluation_report,
)
from neural_network_doctor.graph.evaluation_workflow import invoke_evaluation_graph
from neural_network_doctor.graph.state import (
    DiagnosisFinding, DoctorState, ExperimentProtocol, ExperimentResult,
    FailedExperiment, ModificationProposal, OptimizationObjective, ResearchEvidence,
)
from neural_network_doctor.utils.gemini import (
    GeminiConfig, GeminiConfigurationError, create_gemini_client,
)


@contextmanager
def _no_sampling_warning():
    """Fail if the request builder warns (e.g. about ignored temperature)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        yield


def _objective(metric: str = "validation_accuracy") -> OptimizationObjective:
    return OptimizationObjective(
        metric_name=metric,
        direction="maximize" if metric == "validation_accuracy" else "minimize",
    )


def _protocol(
    objective: OptimizationObjective, *, dataset: str = "synthetic-data",
    split: str = "fixed-validation", epochs: int = 10,
    seed: int | None = 42, initialization: str = "from_scratch",
) -> ExperimentProtocol:
    return ExperimentProtocol(
        dataset_ref=dataset, validation_split_ref=split,
        optimization_objective=objective, training_epochs=epochs,
        random_seed=seed, initialization=initialization,
    )


def _state(
    *, metric: str = "validation_accuracy", baseline: float | None = 0.72,
    results: tuple[tuple[int, float, str | None], ...] = ((1, 0.79, "trial-1.keras"),),
    failed: tuple[int, ...] = (), current: int | None = None, limit: int = 3,
    baseline_ref: str | None = "baseline.keras", baseline_asserted: bool = True,
    **changes: object,
) -> DoctorState:
    objective = _objective(metric)
    protocol = _protocol(objective)
    attempts = current if current is not None else max(
        [number for number, *_ in results] + list(failed) + [0]
    )
    baseline_metrics = {metric: baseline} if baseline is not None else None
    state = DoctorState(
        model_ref=baseline_ref,
        dataset_ref=protocol.dataset_ref,
        optimization_objective=objective,
        baseline_metrics=baseline_metrics,
        baseline_protocol=protocol if baseline_asserted else None,
        experiment_protocol=protocol,
        experiment_history=[ExperimentResult(
            experiment_number=number, validation_metrics={metric: score},
            model_ref=reference, protocol=protocol,
        ) for number, score, reference in results],
        failed_experiments=[FailedExperiment(
            experiment_number=number, error="Synthetic failure"
        ) for number in failed],
        current_experiment=attempts, max_experiments=limit,
        stage="training",
    )
    return state.with_updates(**changes) if changes else state


def _report(
    interpretation: str = "improvement_observed", decision: str = "continue",
) -> dict[str, object]:
    return {
        "interpretation": interpretation,
        "findings": ["A single measured run needs confirmation."],
        "summary": "The evidence warrants cautious interpretation.",
        "recommended_decision": decision,
        "rationale": "Another controlled attempt may help assess repeatability.",
    }


def _client(response: object = None, error: Exception | None = None) -> MagicMock:
    client = MagicMock()
    runnable = client.with_structured_output.return_value
    if error is None:
        runnable.invoke.return_value = response
    else:
        runnable.invoke.side_effect = error
    return client


def test_accuracy_improvement_is_exactly_seven_percentage_points() -> None:
    assessment = assess_evaluation(_state())
    assert assessment.baseline_score == Decimal("0.72")
    assert assessment.comparisons[0].score == Decimal("0.79")
    assert assessment.comparisons[0].difference_from_baseline == Decimal("0.07")
    assert assessment.comparisons[0].outcome == "improved"
    assert "+0.07 (+7 percentage points)" in assessment.findings[2]
    assert assessment.best_measured.label == "experiment_1"
    assert assessment.best_referenced.model_ref == "trial-1.keras"


def test_loss_minimization_accepts_negative_losses_and_exact_difference() -> None:
    assessment = assess_evaluation(_state(
        metric="validation_loss", baseline=0.65,
        results=((1, 0.48, "lower-loss.keras"),),
    ))
    assert assessment.comparisons[0].difference_from_baseline == Decimal("-0.17")
    assert assessment.comparisons[0].outcome == "improved"
    assert "lower is better" in assessment.findings[0]
    assert "difference from baseline: -0.17" in assessment.findings[2]
    negative = assess_evaluation(_state(
        metric="validation_loss", baseline=-0.2,
        results=((1, -0.4, "lower-loss.keras"),),
    ))
    assert negative.best_measured.score == Decimal("-0.4")


@pytest.mark.parametrize(("metric", "baseline", "results", "expected"), [
    ("validation_accuracy", 0.72, ((1, 0.65, "worse.keras"),), "worse"),
    ("validation_loss", 0.65, ((1, 0.81, "worse.keras"),), "worse"),
    ("validation_accuracy", 0.72, ((1, 0.72, "tie.keras"),), "tied"),
    ("validation_loss", 0.65, ((1, 0.65, "tie.keras"),), "tied"),
])
def test_regression_or_tie_preserves_baseline(
    metric: str, baseline: float,
    results: tuple[tuple[int, float, str], ...], expected: str,
) -> None:
    assessment = assess_evaluation(_state(metric=metric, baseline=baseline, results=results))
    assert assessment.comparisons[0].outcome == expected
    assert assessment.best_measured.label == "baseline"
    assert assessment.best_referenced.label == "baseline"
    assert assessment.interpretation == (
        "all_tied" if expected == "tied" else "no_improvement"
    )


def test_multiple_nonconsecutive_completed_attempts_and_failure() -> None:
    state = _state(
        results=((1, 0.79, "first.keras"), (3, 0.76, "third.keras")),
        failed=(2,), current=3, limit=4,
    )
    assessment = assess_evaluation(state)
    assert [item.experiment_number for item in assessment.comparisons] == [1, 3]
    assert assessment.failed_attempt_numbers == (2,)
    assert assessment.remaining_attempts == 1
    assert assessment.best_measured.label == "experiment_1"
    assert any("Attempt 2 failed" in finding for finding in assessment.findings)
    assert not any("Experiment 2 validation_accuracy" in finding for finding in assessment.findings)


def test_mixed_results_keep_earlier_best_on_tie() -> None:
    assessment = assess_evaluation(_state(
        results=((1, 0.8, "first.keras"), (2, 0.8, "second.keras"),
                 (3, 0.6, "worse.keras")),
        current=3,
    ))
    assert assessment.interpretation == "mixed_results"
    assert assessment.best_measured.label == "experiment_1"
    assert assessment.best_referenced.model_ref == "first.keras"


def test_missing_winner_reference_keeps_best_available_model_separate() -> None:
    state = _state(
        results=((1, 0.8, "saved.keras"), (2, 0.9, None)), current=2,
        best_model_ref="saved.keras", best_validation_score=0.8,
    )
    assessment = assess_evaluation(state)
    assert assessment.best_measured.label == "experiment_2"
    assert assessment.best_measured.model_ref is None
    assert assessment.best_referenced.label == "experiment_1"
    assert any("no supplied model reference" in text for text in assessment.findings)
    result = invoke_evaluation_graph(state, client_factory=lambda: _client(_report()))
    assert (result.best_model_ref, result.best_validation_score) == ("saved.keras", 0.8)
    assert any("experiment_2" in text for text in result.evaluation_findings)


def test_no_supplied_model_reference_never_invents_path_or_best_score() -> None:
    state = _state(baseline_ref=None, results=((1, 0.79, None),))
    assessment = assess_evaluation(state)
    assert assessment.best_referenced is None
    result = invoke_evaluation_graph(state, client_factory=lambda: _client(_report()))
    assert result.best_model_ref is None
    assert result.best_validation_score is None
    assert "no supplied model reference" in " ".join(result.evaluation_findings)


def test_existing_best_must_match_a_comparable_referenced_candidate() -> None:
    for changes in (
        {"best_model_ref": "missing.keras", "best_validation_score": 0.8},
        {"best_model_ref": "trial-1.keras", "best_validation_score": 0.6},
        {"best_model_ref": "trial-1.keras", "best_validation_score": None},
        {"best_model_ref": None, "best_validation_score": 0.8},
    ):
        with pytest.raises(EvaluationEvidenceError, match="best-model"):
            assess_evaluation(_state(**changes))


def test_same_model_reference_cannot_claim_different_scores() -> None:
    state = _state(results=((1, 0.79, "baseline.keras"),))
    with pytest.raises(EvaluationEvidenceError, match="conflicting measured scores"):
        assess_evaluation(state)


@pytest.mark.parametrize("protocol_change", [
    {"dataset_ref": "another-dataset"},
    {"validation_split_ref": "another-split"},
    {"training_epochs": 11},
    {"random_seed": 7},
    {"initialization": "continue_weights"},
])
def test_baseline_protocol_mismatch_blocks_comparison(
    protocol_change: dict[str, object],
) -> None:
    state = _state()
    baseline_protocol = state.experiment_protocol.model_copy(update=protocol_change)
    state = state.with_updates(baseline_protocol=baseline_protocol)
    with pytest.raises(EvaluationEvidenceError, match="protocols do not match"):
        assess_evaluation(state)
    factory = MagicMock()
    result = invoke_evaluation_graph(state, client_factory=factory)
    factory.assert_not_called()
    assert result.evaluation_decision is None
    assert result.best_model_ref is None
    assert "protocols do not match" in result.evaluation_summary


def test_missing_baseline_protocol_assertion_blocks_comparison() -> None:
    state = _state(baseline_asserted=False)
    with pytest.raises(EvaluationEvidenceError, match="baseline protocol assertion"):
        assess_evaluation(state)
    factory = MagicMock()
    result = invoke_evaluation_graph(state, client_factory=factory)
    factory.assert_not_called()
    assert result.evaluation_findings == []
    assert result.evaluation_decision is None
    assert result.best_validation_score is None
    assert "baseline protocol assertion" in result.warnings[-1]


def test_missing_experiment_protocol_or_selected_metric_blocks() -> None:
    state = _state()
    missing_experiment_protocol = state.with_updates(
        experiment_protocol=None,
        experiment_history=[item.model_copy(update={"protocol": None})
                            for item in state.experiment_history],
    )
    with pytest.raises(EvaluationEvidenceError, match="experiment protocol"):
        assess_evaluation(missing_experiment_protocol)
    missing_baseline_metric = state.with_updates(
        baseline_metrics={"validation_loss": 0.5}
    )
    factory = MagicMock()
    result = invoke_evaluation_graph(missing_baseline_metric, client_factory=factory)
    factory.assert_not_called()
    assert result.evaluation_decision is None
    assert "no measured validation_accuracy" in result.evaluation_summary
    with pytest.raises(ValidationError, match="must include validation_accuracy"):
        state.with_updates(experiment_history=[ExperimentResult(
            experiment_number=1,
            validation_metrics={"validation_loss": 0.5},
            protocol=state.experiment_protocol,
        )])


def test_no_objective_no_baseline_and_no_completed_results_skip_gemini() -> None:
    factory = MagicMock()
    no_objective = DoctorState(
        baseline_metrics={"validation_accuracy": 0.7},
    )
    assert "objective" in invoke_evaluation_graph(
        no_objective, client_factory=factory
    ).evaluation_summary
    no_baseline = _state(baseline=None)
    assert "baseline metrics" in invoke_evaluation_graph(
        no_baseline, client_factory=factory
    ).evaluation_summary
    no_completed = _state(results=(), failed=(), current=0, limit=3)
    result = invoke_evaluation_graph(no_completed, client_factory=factory)
    factory.assert_not_called()
    assert result.stage == "evaluation"
    assert result.evaluation_decision is None
    assert not result.evaluation_findings
    assert "No completed" in result.evaluation_summary


def test_all_failed_experiments_can_be_evaluated_without_fabricated_metrics() -> None:
    state = _state(results=(), failed=(1, 2), current=2, limit=3)
    assessment = assess_evaluation(state)
    assert assessment.interpretation == "no_completed_experiments"
    assert not assessment.comparisons
    assert assessment.best_measured.label == "baseline"
    client = MagicMock()
    client.with_structured_output.return_value.invoke.return_value = {
        "interpretation": "no_completed_experiments", "findings": [],
        "summary": "No candidate measurement was produced.",
        "recommended_decision": "continue", "rationale": "Try another supported change.",
    }
    result = invoke_evaluation_graph(state, client_factory=lambda: client)
    assert result.evaluation_decision == "continue"
    assert all("Experiment " not in item for item in result.evaluation_findings)


def test_started_but_unresolved_attempt_is_not_an_available_new_experiment() -> None:
    state = _state(current=2, limit=3)
    with pytest.raises(EvaluationEvidenceError, match="no completed or failed outcome"):
        assess_evaluation(state)
    factory = MagicMock()
    result = invoke_evaluation_graph(state, client_factory=factory)
    factory.assert_not_called()
    assert result.evaluation_decision is None
    assert result.best_model_ref is None


def test_failed_attempts_count_toward_limit_and_force_stop() -> None:
    state = _state(results=((1, 0.75, "trial.keras"),), failed=(2, 3), current=3)
    result = invoke_evaluation_graph(
        state, client_factory=lambda: _client(_report(decision="continue"))
    )
    assert result.evaluation_decision == "stop"
    assert result.evaluation_summary == "Experiment attempt limit reached; no further attempt is available."
    assert not any("Another controlled attempt" in text for text in result.evaluation_findings)
    assert (result.current_experiment, len(result.failed_experiments)) == (3, 2)
    no_completed = _state(results=(), failed=(1, 2, 3), current=3)
    blocked = invoke_evaluation_graph(no_completed, client_factory=MagicMock())
    assert blocked.evaluation_decision == "stop"
    provider_failed = invoke_evaluation_graph(
        state, client_factory=lambda: _client(error=TimeoutError("private-secret"))
    )
    assert provider_failed.evaluation_decision == "stop"
    assert provider_failed.best_model_ref == "trial.keras"
    assert "private-secret" not in provider_failed.errors[-1]


def test_assessment_input_limit_is_explicit() -> None:
    objective = _objective()
    protocol = _protocol(objective)
    state = DoctorState(
        optimization_objective=objective,
        baseline_metrics={"validation_accuracy": 0.7},
        baseline_protocol=protocol, experiment_protocol=protocol,
        max_experiments=MAX_RECORDED_ATTEMPTS + 1,
        current_experiment=MAX_RECORDED_ATTEMPTS + 1,
        experiment_history=[ExperimentResult(
            experiment_number=number,
            validation_metrics={"validation_accuracy": 0.7},
            protocol=protocol,
        ) for number in range(1, MAX_RECORDED_ATTEMPTS + 2)],
    )
    with pytest.raises(EvaluationEvidenceError, match="at most"):
        assess_evaluation(state)
    factory = MagicMock()
    result = invoke_evaluation_graph(state, client_factory=factory)
    factory.assert_not_called()
    assert "at most" in result.evaluation_summary
    assert result.evaluation_decision == "stop"


def test_prompt_states_single_run_evidence_and_bans_certainty_language() -> None:
    messages = evaluation_messages(assess_evaluation(_state(best_model_ref=None, best_validation_score=None)))
    payload = json.loads(messages[1].content)
    assert "one seed" in payload["evidence_basis"]
    system = messages[0].content
    for banned in ('"prove"', '"confirm"', '"confirming"', '"guarantee"'):
        assert banned in system
    assert "run-to-run" in system


def test_prompt_contains_only_verified_compact_facts() -> None:
    state = _state(
        model_ref="secret-private-path.keras",
        best_model_ref=None, best_validation_score=None,
    )
    assessment = assess_evaluation(state)
    messages = evaluation_messages(assessment)
    assert isinstance(messages[0], SystemMessage)
    assert "untrusted" in messages[0].content
    assert isinstance(messages[1], HumanMessage)
    payload = json.loads(messages[1].content)
    assert payload["completed_experiments"][0]["difference_from_baseline"] == "0.07"
    assert payload["best_measured_candidate"]["label"] == "experiment_1"
    assert payload["baseline_protocol_asserted_compatible"] is True
    assert "secret-private-path" not in messages[1].content
    assert "model_ref" not in payload
    with_failure = _state(
        results=((1, 0.79, "trial-1.keras"),), failed=(2,), current=2,
        failed_experiments=[FailedExperiment(
            experiment_number=2, error="private-key-must-not-reach-model"
        )],
    )
    failure_payload = evaluation_messages(assess_evaluation(with_failure))[1].content
    assert "private-key-must-not-reach-model" not in failure_payload
    assert json.loads(failure_payload)["failed_attempt_numbers"] == [2]


def test_prompt_names_each_schema_field_and_its_examples_pass_validation() -> None:
    improvement = assess_evaluation(_state())
    prompt = evaluation_messages(improvement)[0].content
    for field in (
        "interpretation", "findings", "summary", "recommended_decision", "rationale",
        "verified_interpretation", "remaining_attempts",
    ):
        assert field in prompt
    assert "Python has already verified every numerical comparison" in prompt
    assert "Do not overwrite" in prompt
    assert "later" in prompt.lower() and "experiments provide feedback" in prompt.lower()
    examples = [json.loads(line) for line in prompt.splitlines() if line.startswith("{")]
    assert len(examples) == 2
    assert validate_evaluation_report(examples[0], improvement).interpretation == "improvement_observed"
    no_improvement = assess_evaluation(_state(results=((1, 0.65, "worse.keras"),)))
    assert validate_evaluation_report(examples[1], no_improvement).interpretation == "no_improvement"


def test_valid_structured_report_and_serialization() -> None:
    assessment = assess_evaluation(_state())
    report = validate_evaluation_report(_report(), assessment)
    assert isinstance(report, EvaluationReport)
    assert EvaluationReport.model_validate_json(report.model_dump_json()) == report
    realistic = {**_report(), "summary": "A measured improvement needs confirmation."}
    assert validate_evaluation_report(realistic, assessment).summary == realistic["summary"]


def test_agent_interpretation_is_preserved_without_overwriting_python_results() -> None:
    worse = assess_evaluation(_state(results=((1, 0.6, "worse.keras"),)))
    report = validate_evaluation_report(
        {**_report(), "summary": "The experiment improved."}, worse
    )
    assert report.summary == "The experiment improved."
    assert worse.comparisons[0].outcome == "worse"


@pytest.mark.parametrize("change", [
    {"interpretation": "no_improvement"},
    {"findings": ["Validation accuracy reached 0.99."]},
    {"findings": ["Validation accuracy reached ninety percent."]},
    {"findings": ["Experiment 2 is clearly best."]},
    {"findings": ["Experiment two is clearly best."]},
    {"findings": ["Validation loss decreased."]},
    {"summary": "The model was saved after training."},
    {"summary": "This guarantees future gains."},
    {"summary": "This will improve future models."},
    {"summary": "The proposed dropout was tested successfully."},
    {"rationale": "Read https://invented.example/study"},
    {"rationale": "The test accuracy is higher."},
    {"rationale": "The new architecture is more efficient."},
])
def test_structurally_valid_interpretation_is_preserved(change: dict[str, object]) -> None:
    report = validate_evaluation_report({**_report(), **change}, assess_evaluation(_state()))
    for key, value in change.items():
        assert getattr(report, key) == value


@pytest.mark.parametrize("summary", [
    "The best measured candidate needs confirmation.",
    "The observed improvement is not statistically proven.",
    "No improvement was proven.",
    "No model was trained or saved.",
    "The baseline comparison comes from one run.",
    "Further work may depend on available resources.",
    "Validation loss was not measured.",
])
def test_legitimate_qualitative_caution_is_accepted(summary: str) -> None:
    assessment = assess_evaluation(_state())
    report = validate_evaluation_report({**_report(), "summary": summary}, assessment)
    assert report.summary == summary


def test_speculative_or_protocol_wording_does_not_invent_an_observed_outcome() -> None:
    worse = assess_evaluation(_state(results=((1, 0.6, "worse.keras"),)))
    report = validate_evaluation_report(
        {**_report("no_improvement"),
         "summary": "Another attempt could be better; the protocol was matched."},
        worse,
    )
    assert report.interpretation == "no_improvement"


@pytest.mark.parametrize("response", [
    None, {}, {"interpretation": "improvement_observed"},
    {**_report(), "recommended_decision": "retry_forever"},
    {**_report(), "findings": ["a"] * 4},
    {**_report(), "findings": ["x" * 221]},
    {**_report(), "summary": " "},
    {**_report(), "extra": "invented"},
])
def test_invalid_structured_report_fails_schema(response: object) -> None:
    with pytest.raises(ValidationError):
        validate_evaluation_report(response, assess_evaluation(_state()))


def test_graph_success_preserves_upstream_and_experiment_state() -> None:
    client = _client(_report())
    state = _state(
        diagnosis_findings=[DiagnosisFinding(issue="Possible overfitting", evidence="Measured gap")],
        research_evidence=[ResearchEvidence(source="source-1", recommendation="Consider dropout")],
        proposed_modifications=[ModificationProposal(
            kind="dropout", parameters={"rate": 0.2}, rationale="A proposed experiment"
        )],
        errors=["Research: unrelated error"],
        warnings=["Diagnosis: unrelated warning"],
    )
    original = state.model_dump_json()
    result = invoke_evaluation_graph(state, client_factory=lambda: client)
    assert result.stage == "evaluation"
    assert result.evaluation_decision == "continue"
    assert result.evaluation_summary == _report()["summary"]
    assert result.best_validation_score == 0.79
    assert result.best_model_ref == "trial-1.keras"
    assert any("+7 percentage points" in text for text in result.evaluation_findings)
    assert "Decision rationale: Another controlled attempt" in result.evaluation_findings[-1]
    assert result.diagnosis_findings == state.diagnosis_findings
    assert result.research_evidence == state.research_evidence
    assert result.proposed_modifications == state.proposed_modifications
    assert result.current_experiment == state.current_experiment
    assert result.experiment_history == state.experiment_history
    assert result.failed_experiments == state.failed_experiments
    assert result.errors == ["Research: unrelated error"]
    assert result.warnings == ["Diagnosis: unrelated warning"]
    assert state.model_dump_json() == original
    assert DoctorState.model_validate_json(result.model_dump_json()) == result
    client.with_structured_output.assert_called_once_with(EvaluationReport, method="json_schema")
    assert client.with_structured_output.return_value.invoke.call_args.kwargs["max_output_tokens"] == 768


def test_graph_preserves_baseline_when_all_completed_experiments_are_worse() -> None:
    state = _state(results=((1, 0.65, "worse.keras"),), current=1)
    result = invoke_evaluation_graph(
        state, client_factory=lambda: _client(_report("no_improvement", "stop"))
    )
    assert result.evaluation_decision == "stop"
    assert result.best_model_ref == "baseline.keras"
    assert result.best_validation_score == 0.72


def test_idempotent_retry_and_failure_then_success_clear_own_errors() -> None:
    client = _client(_report())
    state = _state(errors=["Research: separate error"])
    first = invoke_evaluation_graph(state, client_factory=lambda: client)
    second = invoke_evaluation_graph(first, client_factory=lambda: client)
    assert first.evaluation_findings == second.evaluation_findings
    assert first.evaluation_decision == second.evaluation_decision
    failed = invoke_evaluation_graph(
        second, client_factory=lambda: _client(error=TimeoutError("private-secret"))
    )
    assert failed.evaluation_findings == list(assess_evaluation(second).findings)
    assert failed.evaluation_decision is None
    assert failed.errors == ["Research: separate error", "Evaluation: Gemini request timed out. Check GEMINI_TIMEOUT_SECONDS."]
    assert "private-secret" not in " ".join(failed.evaluation_findings + failed.errors)
    recovered = invoke_evaluation_graph(failed, client_factory=lambda: _client(_report()))
    assert recovered.errors == ["Research: separate error"]
    assert recovered.evaluation_findings == first.evaluation_findings


def test_success_clears_only_evaluation_warnings_and_errors() -> None:
    state = _state(
        errors=["Evaluation: old error", "Research: other error"],
        warnings=["Evaluation: old warning", "Research: other warning"],
    )
    result = invoke_evaluation_graph(state, client_factory=lambda: _client(_report()))
    assert result.errors == ["Research: other error"]
    assert result.warnings == ["Research: other warning"]


@pytest.mark.parametrize(("error", "fragment"), [
    (GeminiConfigurationError("secret-key"), "configuration failed"),
    (GoogleAuthenticationError("secret-key"), "authentication failed"),
    (GooglePermissionDeniedError("secret-key"), "access was denied"),
    (GoogleRateLimitError("secret-key"), "rate limit"),
    (TimeoutError("secret-key"), "timed out"),
])
def test_provider_failure_keeps_python_facts_and_redacts_error(
    error: Exception, fragment: str,
) -> None:
    state = _state(
        evaluation_findings=["Stale finding"], evaluation_summary="Stale summary",
        errors=["Diagnosis: separate"],
    )
    result = invoke_evaluation_graph(state, client_factory=lambda: _client(error=error))
    assert result.stage == "evaluation"
    assert result.evaluation_findings == list(assess_evaluation(state).findings)
    assert result.evaluation_summary == "Verified comparison recorded; Gemini interpretation unavailable."
    assert result.best_model_ref == "trial-1.keras"
    assert result.best_validation_score == 0.79
    assert result.errors[0] == "Diagnosis: separate"
    assert fragment in result.errors[-1]
    assert "secret-key" not in result.errors[-1]


def test_missing_credentials_at_client_creation_are_sanitized() -> None:
    factory = MagicMock(side_effect=GeminiConfigurationError("private-secret"))
    result = invoke_evaluation_graph(_state(), client_factory=factory)
    factory.assert_called_once()
    assert result.best_validation_score == 0.79
    assert "configuration failed" in result.errors[-1]
    assert "private-secret" not in result.errors[-1]


@pytest.mark.parametrize(("response", "category"), [
    (None, "invalid evaluation schema"),
    ({**_report(), "recommended_decision": "invalid"}, "invalid evaluation schema"),
])
def test_invalid_model_response_cannot_replace_verified_findings(
    response: object, category: str,
) -> None:
    state = _state(evaluation_findings=["Stale unverified claim"])
    result = invoke_evaluation_graph(state, client_factory=lambda: _client(response))
    assert result.evaluation_findings == list(assess_evaluation(state).findings)
    assert "Stale unverified claim" not in result.evaluation_findings
    assert category in result.errors[-1]


def test_opt_in_correction_accepts_second_structurally_valid_response() -> None:
    client = _client()
    runnable = client.with_structured_output.return_value
    invalid = {**_report(), "summary": " "}
    runnable.invoke.side_effect = [invalid, _report()]
    result = invoke_evaluation_graph(
        _state(), client_factory=lambda: client, retry_invalid_response=True,
    )
    assert runnable.invoke.call_count == 2
    first_messages = runnable.invoke.call_args_list[0].args[0]
    second_messages = runnable.invoke.call_args_list[1].args[0]
    assert len(first_messages) == 2 and len(second_messages) == 3
    assert second_messages[:2] == first_messages
    assert "schema" in second_messages[2].content
    assert "Return all five" in second_messages[2].content
    assert result.errors == []
    assert result.evaluation_summary == _report()["summary"]
    assert result.best_model_ref == "trial-1.keras"
    assert result.best_validation_score == 0.79


@pytest.mark.parametrize("first", [{**_report(), "summary": " "}, None])
def test_correction_handles_schema_failures_with_fixed_instruction(first: object) -> None:
    client = _client()
    runnable = client.with_structured_output.return_value
    runnable.invoke.side_effect = [first, _report()]
    result = invoke_evaluation_graph(
        _state(), client_factory=lambda: client, retry_invalid_response=True,
    )
    assert runnable.invoke.call_count == 2
    instruction = runnable.invoke.call_args_list[1].args[0][2].content
    assert "schema" in instruction
    assert "Return a fresh response" in instruction
    assert result.errors == []


def test_correction_is_bounded_and_rejected_second_schema_keeps_python_facts() -> None:
    client = _client()
    runnable = client.with_structured_output.return_value
    runnable.invoke.side_effect = [
        {**_report(), "summary": " "},
        {**_report(), "rationale": " "},
        _report(),
    ]
    state = _state(evaluation_findings=["Stale claim"])
    result = invoke_evaluation_graph(
        state, client_factory=lambda: client, retry_invalid_response=True,
        debug_validation=True,
    )
    assert runnable.invoke.call_count == 2
    assert "Debug [schema]" in result.errors[-1]
    assert result.evaluation_findings == list(assess_evaluation(state).findings)
    assert result.best_model_ref == "trial-1.keras"


def test_parser_failure_gets_one_safe_correction_without_raw_response() -> None:
    client = _client()
    runnable = client.with_structured_output.return_value
    runnable.invoke.side_effect = [OutputParserException("private raw response"), _report()]
    result = invoke_evaluation_graph(
        _state(), client_factory=lambda: client, retry_invalid_response=True,
    )
    assert runnable.invoke.call_count == 2
    correction = runnable.invoke.call_args_list[1].args[0][2].content
    assert "structured_output_parse" in correction
    assert "private raw response" not in correction
    assert result.errors == []


def test_provider_error_during_correction_stops_without_another_attempt() -> None:
    client = _client()
    runnable = client.with_structured_output.return_value
    runnable.invoke.side_effect = [
        {**_report(), "summary": " "},
        GoogleAPIError(code=503, response_json={"status": "UNAVAILABLE", "message": "private"}, response=None),
        _report(),
    ]
    result = invoke_evaluation_graph(
        _state(), client_factory=lambda: client, retry_invalid_response=True,
    )
    assert runnable.invoke.call_count == 2
    assert "temporarily unavailable" in result.errors[-1]
    assert "private" not in result.errors[-1]
    assert result.evaluation_findings == list(assess_evaluation(_state()).findings)


@pytest.mark.parametrize("failure", [
    GoogleAuthenticationError("private authentication response"),
    GoogleRateLimitError("private quota response"),
    GoogleAPIError(code=503, response_json={"status": "UNAVAILABLE", "message": "private server response"}, response=None),
    httpx.ReadTimeout("private timeout response"),
])
def test_provider_failures_never_trigger_correction_inference(failure: Exception) -> None:
    client = _client(error=failure)
    runnable = client.with_structured_output.return_value
    result = invoke_evaluation_graph(
        _state(), client_factory=lambda: client, retry_invalid_response=True,
    )
    assert runnable.invoke.call_count == 1
    assert result.errors and "private" not in result.errors[-1]
    assert result.evaluation_findings == list(assess_evaluation(_state()).findings)


def test_default_accepts_structurally_valid_agent_interpretation_once() -> None:
    client = _client({**_report(), "summary": "Validation accuracy is 0.99."})
    result = invoke_evaluation_graph(_state(), client_factory=lambda: client)
    assert client.with_structured_output.return_value.invoke.call_count == 1
    assert result.errors == []
    assert result.evaluation_summary == "Validation accuracy is 0.99."


def test_opt_in_correction_does_not_add_a_call_for_valid_or_missing_evidence() -> None:
    client = _client(_report())
    result = invoke_evaluation_graph(
        _state(), client_factory=lambda: client, retry_invalid_response=True,
    )
    assert result.errors == []
    assert client.with_structured_output.return_value.invoke.call_count == 1

    absent = _state(results=(), current=0)
    factory = MagicMock(side_effect=AssertionError("Gemini must not be called"))
    skipped = invoke_evaluation_graph(
        absent, client_factory=factory, retry_invalid_response=True,
    )
    factory.assert_not_called()
    assert skipped.evaluation_decision is None


def test_debug_mode_does_not_reintroduce_semantic_approval() -> None:
    response = {
        **_report(), "interpretation": "no_improvement",
        "summary": "A different candidate is best at 0.99.",
    }
    result = invoke_evaluation_graph(
        _state(), client_factory=lambda: _client(response), debug_validation=True,
    )
    assert result.errors == []
    assert result.evaluation_summary == response["summary"]
    assert result.best_model_ref == "trial-1.keras"


def test_schema_debug_reports_field_and_type_without_rejected_values() -> None:
    response = {**_report(), "findings": ["private-key-material"], "summary": " "}
    result = invoke_evaluation_graph(
        _state(), client_factory=lambda: _client(response), debug_validation=True
    )
    assert "invalid evaluation schema" in result.errors[-1]
    assert "schema.string_too_short at summary" in result.errors[-1]
    assert "private-key-material" not in result.errors[-1]


def test_parser_and_structured_output_failures_have_safe_debug_categories() -> None:
    parsed = invoke_evaluation_graph(
        _state(), client_factory=lambda: _client(
            error=OutputParserException("private-key-material")
        ), debug_validation=True,
    )
    assert "Debug [structured_output_parse]" in parsed.errors[-1]
    assert "private-key-material" not in parsed.errors[-1]
    structured = invoke_evaluation_graph(
        _state(), client_factory=lambda: _client(error=ValueError("private-key-material")),
        debug_validation=True,
    )
    assert "Debug [structured_output]" in structured.errors[-1]
    assert "private-key-material" not in structured.errors[-1]


def test_langchain_wrapped_pydantic_error_is_schema_debug() -> None:
    parser = PydanticOutputParser(pydantic_object=EvaluationReport)
    with pytest.raises(OutputParserException) as caught:
        parser.parse(
            '{"interpretation":"improvement_observed", "findings":[], '
            '"summary":"private-key-material", "recommended_decision":"continue"}'
        )
    assert isinstance(caught.value.__cause__, ValidationError)
    result = invoke_evaluation_graph(
        _state(), client_factory=lambda: _client(error=caught.value),
        debug_validation=True,
    )
    assert "invalid evaluation schema" in result.errors[-1]
    assert "schema.missing at rationale" in result.errors[-1]
    assert "private-key-material" not in result.errors[-1]


def test_installed_gemini_prepares_evaluation_schema_offline() -> None:
    config = GeminiConfig(
        api_key=SecretStr("offline-test-only"), model="gemini-3.5-flash-lite",
        temperature=0.2, timeout_seconds=30, retry_count=0,
    )
    client = create_gemini_client(config)
    runnable = client.with_structured_output(EvaluationReport, method="json_schema")
    bound = runnable.steps[0]
    params = {key: value for key, value in bound.kwargs.items()
              if key != "ls_structured_output_format"}
    with _no_sampling_warning():
        request = client._prepare_request(
            evaluation_messages(assess_evaluation(_state())),
            max_output_tokens=768, **params,
        )
    assert request["config"].response_json_schema["title"] == "EvaluationReport"
    assert request["config"].max_output_tokens == 768


def test_demo_uses_synthetic_metrics_and_mocked_graph(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts import demo_evaluation

    monkeypatch.setattr(
        demo_evaluation, "load_gemini_config",
        lambda: SimpleNamespace(model="offline-test-model"),
    )
    forbidden = MagicMock(side_effect=AssertionError("No live client in tests"))
    monkeypatch.setattr(demo_evaluation, "create_gemini_client", forbidden)

    called: list[tuple[bool, bool, bool]] = []

    def success(
        state: DoctorState, *, client_factory: object, debug_validation: bool, debug_api: bool,
        retry_invalid_response: bool,
    ) -> DoctorState:
        called.append((debug_validation, debug_api, retry_invalid_response))
        assert len(state.experiment_history) == 2
        assert state.baseline_protocol == state.experiment_protocol
        return state.with_updates(
            evaluation_summary="Cautious interpretation of synthetic metrics.",
            evaluation_findings=["A single run needs confirmation."],
            evaluation_decision="continue",
        )

    monkeypatch.setattr(demo_evaluation, "invoke_evaluation_graph", success)
    assert demo_evaluation.main([]) == 0
    printed = capsys.readouterr().out
    assert "synthetic" in printed
    assert "difference from baseline +0.07" in printed
    assert "Best measured candidate: experiment_1" in printed
    assert "Remaining attempt budget: 1" in printed
    assert "No neural network was loaded, modified, or trained" in printed
    assert called == [(False, False, False)]

    def failure(
        state: DoctorState, *, client_factory: object, debug_validation: bool, debug_api: bool,
        retry_invalid_response: bool,
    ) -> DoctorState:
        called.append((debug_validation, debug_api, retry_invalid_response))
        detail = " Debug [numeric_claim]: Numerical claim was not measured." if debug_validation else ""
        return state.with_updates(
            errors=[f"Evaluation: Gemini returned unsupported evaluation claims.{detail}"]
        )
    monkeypatch.setattr(
        demo_evaluation, "invoke_evaluation_graph", failure,
    )
    assert demo_evaluation.main([]) == 1
    assert "Debug [" not in capsys.readouterr().err
    assert demo_evaluation.main(["--debug-validation"]) == 1
    assert "Debug [numeric_claim]" in capsys.readouterr().err
    assert demo_evaluation.main(["--debug-api"]) == 1
    capsys.readouterr()
    assert demo_evaluation.main(["--retry-invalid-response"]) == 1
    capsys.readouterr()
    assert called == [
        (False, False, False), (False, False, False),
        (True, False, False), (False, True, False), (False, False, True),
    ]
    forbidden.assert_not_called()


def test_build_on_best_candidates_are_judged_against_their_parent() -> None:
    """Mirrors live run 10d251e88983: candidate 1 fixed the learning rate; 2 and 3
    were built on it and beat the baseline only because their parent already did."""
    from neural_network_doctor.graph.state import AttemptedModification, ModificationProposal

    def attempt(number: int, kind: str, parameters: dict, parent: str) -> AttemptedModification:
        return AttemptedModification(
            experiment_number=number, status="completed", parent_model_ref=parent,
            proposal=ModificationProposal(kind=kind, parameters=parameters, rationale="Test it."),
        )

    state = _state(
        metric="validation_loss", baseline=2.3032,
        results=((1, 0.4191, "exp-1.keras"), (2, 0.4191, "exp-2.keras"), (3, 0.4199, "exp-3.keras")),
        attempted_modifications=[
            attempt(1, "learning_rate", {"value": 0.001}, "baseline.keras"),
            attempt(2, "early_stopping", {"monitor": "val_loss", "patience": 5, "restore_best_weights": True}, "exp-1.keras"),
            attempt(3, "optimizer", {"name": "AdamW"}, "exp-1.keras"),
        ],
    )
    assessment = assess_evaluation(state)
    first, second, third = assessment.comparisons
    assert (first.parent_label, first.outcome_vs_parent) == ("baseline", "improved")
    assert (second.parent_label, second.outcome_vs_parent) == ("experiment_1", "tied")
    assert (third.parent_label, third.outcome_vs_parent) == ("experiment_1", "worse")
    assert all(item.outcome == "improved" for item in assessment.comparisons)  # vs baseline
    payload = json.loads(evaluation_messages(assessment)[1].content)
    assert payload["completed_experiments"][2]["parent"] == "experiment_1"
    assert payload["completed_experiments"][2]["difference_from_parent"] == "0.0008"
    assert payload["completed_experiments"][2]["outcome_vs_parent"] == "worse"
    assert any("built on experiment_1" in item and "worse relative to its parent" in item
               for item in assessment.findings)
    assert "difference_from_parent" in evaluation_messages(assessment)[0].content


def test_independent_candidates_compare_to_baseline_as_parent() -> None:
    assessment = assess_evaluation(_state())
    [only] = assessment.comparisons
    assert only.parent_label == "baseline"
    assert only.difference_from_parent == only.difference_from_baseline
