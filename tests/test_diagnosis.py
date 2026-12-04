"""Offline tests for deterministic diagnosis evidence and the isolated graph."""

from __future__ import annotations

import json
import warnings
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_google_genai.chat_models import GoogleAuthenticationError, GoogleRateLimitError
from pydantic import SecretStr, ValidationError
import pytest

from neural_network_doctor.agents.diagnosis import (
    DIAGNOSIS_SYSTEM_PROMPT, MAX_HISTORY_VALUES, DiagnosisReport, build_diagnosis_evidence,
    convergence_assessment, has_diagnostic_measurements, validate_diagnosis_report,
)
from neural_network_doctor.graph.diagnosis_workflow import (
    DIAGNOSIS_ERROR_PREFIX, INSUFFICIENT_EVIDENCE,
    build_diagnosis_graph, invoke_diagnosis_graph,
)
from neural_network_doctor.graph.state import DiagnosisFinding, DoctorState, OptimizationObjective
from neural_network_doctor.utils.gemini import GeminiConfig, GeminiConfigurationError, create_gemini_client
from neural_network_doctor.utils.metrics import MetricHistory, StandardMetrics


@contextmanager
def _no_sampling_warning():
    """Fail if the request builder warns (e.g. about ignored temperature)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        yield


def _client(response: object = None, error: Exception | None = None) -> MagicMock:
    client = MagicMock()
    runnable = client.with_structured_output.return_value
    if error is None:
        runnable.invoke.return_value = response
    else:
        runnable.invoke.side_effect = error
    return client


def _paired_state() -> DoctorState:
    return DoctorState(
        model_ref="fictional.keras",
        architecture_summary="Two dense hidden layers.",
        evaluation_metrics=StandardMetrics(
            training_accuracy=0.97, validation_accuracy=0.71,
            training_loss=0.10, validation_loss=0.88,
        ),
    )


def test_paired_evaluation_gaps_and_missing_fields() -> None:
    evidence = build_diagnosis_evidence(_paired_state())
    observations = evidence["latest_evaluation"]["observations"]
    assert observations["training_minus_validation_accuracy"] == pytest.approx(0.26)
    assert observations["validation_minus_training_loss"] == pytest.approx(0.78)
    only_validation = DoctorState(evaluation_metrics=StandardMetrics(validation_accuracy=0.68))
    record = build_diagnosis_evidence(only_validation)["latest_evaluation"]
    assert record["observations"] == {}
    assert "training_accuracy" not in record["metrics"]
    assert has_diagnostic_measurements(build_diagnosis_evidence(only_validation))


def test_history_observations_use_one_based_epochs_and_same_epoch_gaps() -> None:
    state = DoctorState(training_history=MetricHistory(
        training_accuracy=[0.60, 0.80, 0.90, 0.91],
        validation_accuracy=[0.55, 0.79, 0.75, 0.72],
        training_loss=[0.8, 0.5, 0.3, 0.2],
        validation_loss=[0.9, 0.4, 0.5, 0.7],
    ))
    observation = build_diagnosis_evidence(state)["training_history"]["observations"]
    assert observation["training_loss_initial"] == 0.8
    assert observation["training_loss_final"] == 0.2
    assert observation["validation_loss_change_first_to_last"] == pytest.approx(-0.2)
    assert observation["final_training_minus_validation_accuracy"] == pytest.approx(0.19)
    assert observation["final_validation_minus_training_loss"] == pytest.approx(0.5)
    assert observation["best_validation_loss"] == {"value": 0.4, "epoch": 2}
    assert observation["best_validation_accuracy"] == {"value": 0.79, "epoch": 2}
    assert observation["validation_loss_rose_last_three_epochs"] is True


def test_separate_history_baseline_and_latest_evaluation_are_not_blended() -> None:
    state = DoctorState(
        training_history=MetricHistory(training_accuracy=[0.9]),
        baseline_metrics=StandardMetrics(validation_accuracy=0.6),
        evaluation_metrics=StandardMetrics(validation_accuracy=0.7),
    )
    evidence = build_diagnosis_evidence(state)
    assert evidence["training_history"]["observations"] == {"training_accuracy_initial": 0.9, "training_accuracy_final": 0.9}
    assert evidence["baseline_evaluation"]["observations"] == {}
    assert evidence["latest_evaluation"]["observations"] == {}


def test_unconfigured_custom_metrics_are_not_treated_as_diagnostic_evidence() -> None:
    state = DoctorState(
        evaluation_metrics=StandardMetrics(additional_metrics={"custom_score": 0.9}),
        training_history=MetricHistory(additional_metrics={"custom_score": [0.8, 0.9]}),
    )
    evidence = build_diagnosis_evidence(state)
    assert not has_diagnostic_measurements(evidence)
    factory = MagicMock()
    result = invoke_diagnosis_graph(state, client_factory=factory)
    factory.assert_not_called()
    assert result.diagnosis_summary == INSUFFICIENT_EVIDENCE


def test_extreme_finite_losses_do_not_create_infinite_derived_observations() -> None:
    state = DoctorState(
        evaluation_metrics=StandardMetrics(training_loss=-1e308, validation_loss=1e308),
        training_history=MetricHistory(validation_loss=[-1e308, 1e308]),
    )
    evidence = build_diagnosis_evidence(state)
    assert "validation_minus_training_loss" not in evidence["latest_evaluation"]["observations"]
    assert "validation_loss_change_first_to_last" not in evidence["training_history"]["observations"]
    json.dumps(evidence, allow_nan=False)


def test_long_history_and_user_summaries_have_bounded_prompt_evidence() -> None:
    count = 10000
    state = DoctorState(
        architecture_summary="Dense layers. " * 2000,
        dataset_summary="Balanced synthetic classes. " * 2000,
        optimization_objective=OptimizationObjective(
            metric_name="validation_accuracy", direction="maximize",
            description="Improve validation accuracy. " * 200,
        ),
        training_history=MetricHistory(validation_accuracy=[0.7] * count),
    )
    evidence = build_diagnosis_evidence(state)
    history = evidence["training_history"]
    assert history["epoch_count"] == count
    assert history["series_excerpt_only"] is True
    assert len(history["series"]["validation_accuracy"]) == MAX_HISTORY_VALUES
    assert history["series_epoch_numbers"][:4] == [1, 2, 3, 4]
    assert history["series_epoch_numbers"][-1] == count
    assert history["observations"]["best_validation_accuracy"] == {"value": 0.7, "epoch": 1}
    assert evidence["architecture_summary_truncated"] is True
    assert evidence["dataset_summary_truncated"] is True
    assert evidence["optimization_objective"]["description_truncated"] is True
    assert len(json.dumps(evidence, allow_nan=False)) < 6000


def test_best_history_metric_in_omitted_middle_remains_attributed() -> None:
    accuracy = [0.5] * 100
    accuracy[49] = 0.9
    evidence = build_diagnosis_evidence(
        DoctorState(training_history=MetricHistory(validation_accuracy=accuracy))
    )
    history = evidence["training_history"]
    assert 50 not in history["series_epoch_numbers"]
    assert history["observations"]["best_validation_accuracy"] == {
        "value": 0.9, "epoch": 50,
    }
    report = validate_diagnosis_report({
        "findings": [{
            "issue": "Observed best validation accuracy",
            "evidence": "History validation accuracy reached 0.9 at epoch 50.",
            "certainty": "confirmed",
        }],
        "summary": "The best value occurred in the omitted middle epochs.",
    }, evidence)
    assert report.findings[0].certainty == "confirmed"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_input_is_rejected_by_existing_state_schema(value: float) -> None:
    with pytest.raises(ValidationError):
        DoctorState(evaluation_metrics={"validation_loss": value})


def test_valid_structured_report_multiple_findings_and_serialization() -> None:
    evidence = build_diagnosis_evidence(_paired_state())
    report = validate_diagnosis_report({
        "findings": [
            {"issue": "Possible overfitting", "evidence": "Training accuracy is 0.97 and validation accuracy is 0.71.", "certainty": "suspected"},
            {"issue": "Validation loss exceeds training loss", "evidence": "Validation loss is 0.88; training loss is 0.10.", "certainty": "confirmed"},
        ],
        "summary": "The paired accuracy and loss values show a gap.",
    }, evidence)
    assert isinstance(report, DiagnosisReport)
    assert all(isinstance(item, DiagnosisFinding) for item in report.findings)
    assert DiagnosisReport.model_validate_json(report.model_dump_json()) == report


@pytest.mark.parametrize("finding", [
    {"issue": "Problem", "evidence": "Observed 0.71", "certainty": "certain"},
    {"issue": "Problem", "certainty": "suspected"},
    {"issue": "Problem", "evidence": "  ", "certainty": "suspected"},
])
def test_invalid_finding_structure_is_rejected(finding: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        validate_diagnosis_report({"findings": [finding], "summary": "Some concern"}, build_diagnosis_evidence(_paired_state()))


@pytest.mark.parametrize("claim", [
    "Validation accuracy is 0.98.",
    "The model definitely has convolutional layers.",
    "Class imbalance caused the gap.",
    "The score is NaN.",
])
def test_semantic_diagnosis_claims_are_preserved_as_agent_output(claim: str) -> None:
    report = validate_diagnosis_report({
        "findings": [{"issue": "Agent hypothesis", "evidence": claim, "certainty": "confirmed"}],
        "summary": "Preserve this interpretation for downstream experimentation.",
    }, build_diagnosis_evidence(_paired_state()))
    assert report.findings[0].evidence == claim


def test_diagnosis_evidence_stays_source_labelled_even_though_prose_is_not_judged() -> None:
    evidence = build_diagnosis_evidence(DoctorState(
        baseline_metrics=StandardMetrics(validation_accuracy=0.6),
        evaluation_metrics=StandardMetrics(validation_accuracy=0.7),
    ))
    assert evidence["baseline_evaluation"]["metrics"]["validation_accuracy"] == 0.6
    assert evidence["latest_evaluation"]["metrics"]["validation_accuracy"] == 0.7
    report = validate_diagnosis_report({
        "findings": [{"issue": "Agent interpretation", "evidence": "The latest value may be 0.6."}],
        "summary": "The agent may be wrong; experiments and recorded facts remain authoritative.",
    }, evidence)
    assert report.findings


def test_graph_invokes_native_structured_model_and_replaces_duplicate_findings() -> None:
    finding = {"issue": "Possible overfitting", "evidence": "Training accuracy is 0.97 and validation accuracy is 0.71.", "certainty": "suspected"}
    client = _client({"findings": [finding, finding], "summary": "The paired results suggest a generalization gap."})
    state = _paired_state().with_updates(warnings=["Existing warning"])
    first = invoke_diagnosis_graph(state, client_factory=lambda: client)
    second = invoke_diagnosis_graph(first, client_factory=lambda: client)
    assert first.stage == second.stage == "diagnosis"
    assert len(first.diagnosis_findings) == len(second.diagnosis_findings) == 1
    assert second.diagnosis_summary == "The paired results suggest a generalization gap."
    assert second.model_ref == state.model_ref
    assert second.evaluation_metrics == state.evaluation_metrics
    assert second.warnings == ["Existing warning"]
    client.with_structured_output.assert_called_with(DiagnosisReport, method="json_schema")
    args, kwargs = client.with_structured_output.return_value.invoke.call_args
    assert isinstance(args[0][0], SystemMessage)
    assert isinstance(args[0][1], HumanMessage)
    assert kwargs["max_output_tokens"] == 512
    payload = json.loads(args[0][1].content)
    assert payload["latest_evaluation"]["metrics"]["validation_accuracy"] == 0.71
    assert "GOOGLE_API_KEY" not in args[0][1].content
    assert DoctorState.model_validate_json(second.model_dump_json()) == second


def test_installed_gemini_client_prepares_schema_and_token_limit_offline() -> None:
    config = GeminiConfig(
        api_key=SecretStr("offline-test-only"), model="gemini-3.5-flash-lite",
        temperature=0.2, timeout_seconds=30, retry_count=0,
    )
    client = create_gemini_client(config)
    runnable = client.with_structured_output(DiagnosisReport, method="json_schema")
    bound = runnable.steps[0]
    # BaseChatModel consumes this LangSmith metadata before request preparation.
    request_params = {key: value for key, value in bound.kwargs.items() if key != "ls_structured_output_format"}
    with _no_sampling_warning():
        request = client._prepare_request(
            [HumanMessage(content="Offline schema check")],
            max_output_tokens=512, **request_params,
        )
    generation = request["config"]
    assert generation.response_mime_type == "application/json"
    assert generation.max_output_tokens == 512
    assert generation.response_json_schema["title"] == "DiagnosisReport"


def test_underfitting_interpretation_is_suspected_and_missing_context_preserved() -> None:
    state = DoctorState(evaluation_metrics=StandardMetrics(training_accuracy=0.52, validation_accuracy=0.50))
    client = _client({
        "findings": [{"issue": "Possible difficulty fitting the task", "evidence": "Training accuracy is 0.52 and validation accuracy is 0.50; class balance is unknown.", "certainty": "suspected"}],
        "summary": "More task context is needed.",
    })
    result = invoke_diagnosis_graph(state, client_factory=lambda: client)
    assert not result.errors
    assert result.diagnosis_findings[0].certainty == "suspected"
    assert "architecture_summary" not in build_diagnosis_evidence(state)
    assert "training_history" not in build_diagnosis_evidence(state)


def test_only_validation_accuracy_does_not_force_a_diagnosis() -> None:
    state = DoctorState(evaluation_metrics=StandardMetrics(validation_accuracy=0.68))
    client = _client({"findings": [], "summary": "Only validation accuracy is available; training behavior is unknown."})
    result = invoke_diagnosis_graph(state, client_factory=lambda: client)
    assert result.diagnosis_findings == []
    assert result.diagnosis_summary.startswith("Only validation accuracy")
    assert not result.errors


def test_no_measurements_returns_explicit_insufficient_outcome_without_client() -> None:
    factory = MagicMock()
    state = DoctorState(architecture_summary="Two dense layers.")
    first = invoke_diagnosis_graph(state, client_factory=factory)
    second = invoke_diagnosis_graph(first, client_factory=factory)
    factory.assert_not_called()
    assert first.stage == "diagnosis"
    assert first.diagnosis_findings == []
    assert first.diagnosis_summary == INSUFFICIENT_EVIDENCE
    assert second.warnings == [INSUFFICIENT_EVIDENCE]
    assert not second.errors


def test_retry_clears_its_error_and_preserves_unrelated_errors() -> None:
    state = _paired_state().with_updates(errors=["Unrelated inspection error"])
    failure = invoke_diagnosis_graph(
        state, client_factory=lambda: _client(error=TimeoutError("private details"))
    )
    assert failure.errors[0] == "Unrelated inspection error"
    assert failure.errors[-1].startswith(DIAGNOSIS_ERROR_PREFIX)
    assert "private details" not in failure.errors[-1]
    repeated_failure = invoke_diagnosis_graph(
        failure, client_factory=lambda: _client(error=TimeoutError("private details"))
    )
    assert repeated_failure.errors == failure.errors
    response = {"findings": [], "summary": "No supported issue can be concluded."}
    success = invoke_diagnosis_graph(repeated_failure, client_factory=lambda: _client(response))
    again = invoke_diagnosis_graph(success, client_factory=lambda: _client(response))
    assert success.errors == again.errors == ["Unrelated inspection error"]
    assert success.diagnosis_summary == again.diagnosis_summary
    assert success.diagnosis_findings == again.diagnosis_findings == []


def test_failure_after_insufficient_evidence_removes_stale_warning() -> None:
    insufficient = invoke_diagnosis_graph(DoctorState(), client_factory=MagicMock())
    with_data = insufficient.with_updates(
        evaluation_metrics=StandardMetrics(validation_accuracy=0.7)
    )
    failure = invoke_diagnosis_graph(
        with_data, client_factory=lambda: _client(error=TimeoutError())
    )
    assert failure.warnings == []
    assert failure.diagnosis_summary is None


def test_missing_credentials_from_client_factory_are_reported_safely() -> None:
    def missing_key() -> object:
        raise GeminiConfigurationError("secret key is missing")

    result = invoke_diagnosis_graph(_paired_state(), client_factory=missing_key)
    assert result.diagnosis_findings == []
    assert "configuration failed" in result.errors[-1]
    assert "secret" not in result.errors[-1]


@pytest.mark.parametrize(("error", "message"), [
    (GeminiConfigurationError("secret"), "configuration failed"),
    (GoogleAuthenticationError("secret"), "authentication failed"),
    (GoogleRateLimitError("secret"), "rate limit"),
    (TimeoutError("secret"), "timed out"),
    (httpx.TimeoutException("secret"), "timed out"),
    (NotImplementedError("secret"), "does not support structured"),
])
def test_provider_failures_are_safe_and_do_not_keep_stale_findings(error: Exception, message: str) -> None:
    client = _client(error=error)
    state = _paired_state().with_updates(
        diagnosis_findings=[DiagnosisFinding(issue="Old result", evidence="Old evidence")],
        diagnosis_summary="Old summary",
    )
    result = invoke_diagnosis_graph(state, client_factory=lambda: client)
    assert result.stage == "input"
    assert result.diagnosis_findings == []
    assert result.diagnosis_summary is None
    assert message in result.errors[-1]
    assert "secret" not in result.errors[-1]


@pytest.mark.parametrize("response", [None, {}, {"findings": [], "summary": " "}, {"findings": [{"issue": "Oops"}], "summary": "Oops"}])
def test_malformed_structured_response_is_failure(response: object) -> None:
    result = invoke_diagnosis_graph(_paired_state(), client_factory=lambda: _client(response))
    assert result.diagnosis_findings == []
    assert result.diagnosis_summary is None
    assert "invalid diagnosis schema" in result.errors[-1]
    assert "Debug [" not in result.errors[-1]


def test_debug_mode_does_not_reintroduce_semantic_rejection() -> None:
    response = {
        "findings": [{"issue": "Unconventional claim", "evidence": "The model certainly needs a CNN."}],
        "summary": "An agent hypothesis, not a verified measurement.",
    }
    result = invoke_diagnosis_graph(
        _paired_state(), client_factory=lambda: _client(response), debug_validation=True,
    )
    assert result.errors == []
    assert result.diagnosis_findings[0].issue == "Unconventional claim"


def test_schema_debug_reports_field_and_type_without_input_value() -> None:
    response = {
        "findings": [{"issue": "private-key-material", "evidence": ""}],
        "summary": "Some conclusion.",
    }
    result = invoke_diagnosis_graph(
        _paired_state(), client_factory=lambda: _client(response),
        debug_validation=True,
    )
    assert "invalid diagnosis schema" in result.errors[-1]
    assert "schema.string_too_short at findings.0.evidence" in result.errors[-1]
    assert "private-key-material" not in result.errors[-1]


def test_parser_failure_has_separate_safe_debug_category() -> None:
    result = invoke_diagnosis_graph(
        _paired_state(),
        client_factory=lambda: _client(error=OutputParserException("private-key-material")),
        debug_validation=True,
    )
    assert "Debug [structured_output_parse]" in result.errors[-1]
    assert "private-key-material" not in result.errors[-1]


def test_langchain_wrapped_pydantic_error_is_reported_as_schema_failure() -> None:
    parser = PydanticOutputParser(pydantic_object=DiagnosisReport)
    with pytest.raises(OutputParserException) as caught:
        parser.parse(
            '{"findings": [{"issue": "private-key-material"}], "summary": "Conclusion"}'
        )
    assert isinstance(caught.value.__cause__, ValidationError)
    result = invoke_diagnosis_graph(
        _paired_state(), client_factory=lambda: _client(error=caught.value),
        debug_validation=True,
    )
    assert "invalid diagnosis schema" in result.errors[-1]
    assert "schema.missing at findings.0.evidence" in result.errors[-1]
    assert "private-key-material" not in result.errors[-1]


def test_demo_debug_flag_is_opt_in_without_invoking_client(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from scripts import demo_diagnosis

    called: list[tuple[bool, bool]] = []
    monkeypatch.setattr(
        demo_diagnosis, "load_gemini_config",
        lambda: SimpleNamespace(model="offline-test-model"),
    )
    forbidden_client = MagicMock(side_effect=AssertionError("client must not be called"))
    monkeypatch.setattr(demo_diagnosis, "create_gemini_client", forbidden_client)

    def fake_invoke(state: DoctorState, *, client_factory: object, debug_validation: bool, debug_api: bool) -> DoctorState:
        called.append((debug_validation, debug_api))
        detail = " Debug [metric_value]: Claimed metric value was not measured." if debug_validation else ""
        return state.with_updates(errors=[f"Diagnosis: Gemini returned an unsupported diagnosis claim.{detail}"])

    monkeypatch.setattr(demo_diagnosis, "invoke_diagnosis_graph", fake_invoke)
    assert demo_diagnosis.main([]) == 1
    assert "Debug [" not in capsys.readouterr().err
    assert demo_diagnosis.main(["--debug-validation"]) == 1
    assert "Debug [metric_value]" in capsys.readouterr().err
    assert demo_diagnosis.main(["--debug-api"]) == 1
    capsys.readouterr()
    assert called == [(False, False), (True, False), (False, True)]
    forbidden_client.assert_not_called()


def test_isolated_graph_keeps_placeholder_graph_separate() -> None:
    graph = build_diagnosis_graph(lambda: _client({"findings": [], "summary": "No claim."}))
    assert "diagnosis_agent" in graph.get_graph().nodes
    assert "research" not in graph.get_graph().nodes


# Training-loss series below are from real user-upload runs on 2026-12-04.
def test_convergence_flags_run_still_learning_when_budget_ended() -> None:
    history = MetricHistory(
        training_accuracy=[0.30, 0.45, 0.60, 0.70, 0.79],
        validation_accuracy=[0.375, 0.525, 0.65, 0.65, 0.675],
        training_loss=[2.272, 2.023, 1.816, 1.593, 1.347],
        validation_loss=[2.2, 2.0, 1.8, 1.65, 1.55],
    )
    result = convergence_assessment(history)
    assert result["status"] == "not_converged"
    assert result["training_loss_still_falling"] is True
    assert result["training_loss_relative_drop_last_epoch"] == pytest.approx((1.593 - 1.347) / 1.593)
    evidence = build_diagnosis_evidence(DoctorState(training_history=history))
    assert evidence["training_history"]["observations"]["convergence"] == result


def test_convergence_reports_overfitting_signal_when_validation_loss_rises() -> None:
    history = MetricHistory(
        training_loss=[2.25, 1.81, 1.54, 1.24, 0.91],
        validation_loss=[0.689, 0.663, 0.652, 0.656, 0.669],
    )
    assert convergence_assessment(history)["status"] == "overfitting_signal"


def test_convergence_no_clear_signal_when_training_levelled_off() -> None:
    history = MetricHistory(
        training_loss=[0.330, 0.238, 0.155, 0.126, 0.1226],
        validation_loss=[0.309, 0.115, 0.090, 0.078, 0.0695],
    )
    result = convergence_assessment(history)
    assert result["status"] == "no_clear_signal"
    assert result["training_loss_still_falling"] is False


@pytest.mark.parametrize("history", [
    None,
    MetricHistory(training_accuracy=[0.5, 0.6]),
    MetricHistory(training_loss=[0.5]),
    MetricHistory(training_loss=[0.0, 0.0]),
])
def test_convergence_is_absent_without_a_usable_training_loss_series(history) -> None:
    assert convergence_assessment(history) is None


def test_diagnosis_prompt_forbids_calling_an_unconverged_gap_overfitting() -> None:
    assert "not_converged" in DIAGNOSIS_SYSTEM_PROMPT
    assert "do NOT call a" in DIAGNOSIS_SYSTEM_PROMPT


def test_convergence_reports_stalled_when_loss_barely_moves() -> None:
    # Real 2026-12-04 run of the "slow" digits preset (learning rate 1e-5).
    history = MetricHistory(
        training_loss=[2.307, 2.305, 2.302, 2.300, 2.298],
        validation_loss=[2.319, 2.317, 2.315, 2.312, 2.310],
    )
    result = convergence_assessment(history)
    assert result["status"] == "stalled"
    assert result["training_loss_relative_drop_whole_run"] == pytest.approx((2.307 - 2.298) / 2.307)
    assert "'stalled'" in DIAGNOSIS_SYSTEM_PROMPT


def test_convergence_still_learning_at_about_five_percent_per_epoch() -> None:
    # "regularized" digits preset, 5 epochs: steady ~5% drops are still learning.
    history = MetricHistory(training_loss=[2.347, 2.242, 2.176, 2.074, 1.973],
                            validation_loss=[2.30, 2.21, 2.13, 2.05, 1.96])
    assert convergence_assessment(history)["status"] == "not_converged"
