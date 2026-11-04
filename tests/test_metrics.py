"""Validation and Keras dictionary normalization for the supported metrics."""

import math

from pydantic import ValidationError
import pytest

from neural_network_doctor.graph.state import DoctorState, ExperimentResult, OptimizationObjective
from neural_network_doctor.utils.metrics import (
    MetricHistory,
    StandardMetrics,
    normalize_keras_evaluation,
)


def test_standard_metrics_accept_measured_accuracy_and_unbounded_loss() -> None:
    metrics = StandardMetrics(
        validation_accuracy=0.83,
        validation_loss=1.7,
        training_accuracy=0.91,
        training_loss=-0.2,
    )

    assert metrics.validation_accuracy == 0.83
    assert metrics.validation_loss == 1.7
    assert metrics.training_loss == -0.2


def test_missing_individual_validation_metrics_remain_none() -> None:
    accuracy_only = StandardMetrics(validation_accuracy=0.7)
    loss_only = StandardMetrics(validation_loss=2.4)

    assert accuracy_only.validation_loss is None
    assert accuracy_only.training_accuracy is None
    assert accuracy_only.training_loss is None
    assert loss_only.validation_accuracy is None
    assert loss_only.training_accuracy is None
    with pytest.raises(ValidationError, match="at least one validation metric"):
        StandardMetrics()


@pytest.mark.parametrize("accuracy", [-0.01, 1.01, math.nan, math.inf, -math.inf])
def test_accuracy_range_and_finiteness(accuracy: float) -> None:
    with pytest.raises(ValidationError, match="validation_accuracy"):
        StandardMetrics(validation_accuracy=accuracy)
    with pytest.raises(ValidationError, match="training_accuracy"):
        StandardMetrics(validation_loss=0.4, training_accuracy=accuracy)


@pytest.mark.parametrize("loss", [math.nan, math.inf, -math.inf])
def test_loss_must_be_finite(loss: float) -> None:
    with pytest.raises(ValidationError, match="validation_loss"):
        StandardMetrics(validation_loss=loss)
    with pytest.raises(ValidationError, match="training_loss"):
        StandardMetrics(validation_accuracy=0.5, training_loss=loss)


def test_metric_history_uses_explicit_names_and_optional_series() -> None:
    history = MetricHistory(training_loss=[1.5, -0.2], validation_accuracy=[0.3, 0.6])

    assert history.training_accuracy is None
    assert history.validation_loss is None
    assert history.training_loss == [1.5, -0.2]
    with pytest.raises(ValidationError, match="validation_accuracy"):
        MetricHistory(validation_accuracy=[0.7, 1.2])
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        MetricHistory(val_accuracy=[0.7])


@pytest.mark.parametrize(
    "alias",
    ["accuracy", "binary_accuracy", "categorical_accuracy", "sparse_categorical_accuracy"],
)
def test_supported_keras_accuracy_aliases_normalize(alias: str) -> None:
    metrics = normalize_keras_evaluation({"loss": 1.8, alias: 0.76})

    assert metrics == StandardMetrics(validation_accuracy=0.76, validation_loss=1.8)
    assert metrics.training_accuracy is None
    assert metrics.training_loss is None


def test_keras_loss_only_and_accuracy_only_do_not_fabricate_missing_values() -> None:
    loss_only = normalize_keras_evaluation({"loss": -0.4})
    accuracy_only = normalize_keras_evaluation({"binary_accuracy": 0.88})

    assert loss_only.validation_loss == -0.4
    assert loss_only.validation_accuracy is None
    assert accuracy_only.validation_accuracy == 0.88
    assert accuracy_only.validation_loss is None


def test_empty_keras_results_are_rejected_clearly() -> None:
    with pytest.raises(ValueError, match="No supported validation metrics"):
        normalize_keras_evaluation({})


@pytest.mark.parametrize(
    "raw",
    [
        {"f1": 0.8},
        {"loss": 0.3, "custom_accuracy": 0.9},
        {"validation_accuracy": 0.8},
        {"Accuracy": 0.8},
    ],
)
def test_unknown_custom_or_non_keras_names_are_rejected(raw: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="Unsupported Keras metric"):
        normalize_keras_evaluation(raw)


@pytest.mark.parametrize("other_accuracy", [0.8, 0.7])
def test_multiple_accuracy_aliases_are_ambiguous_even_if_equal(other_accuracy: float) -> None:
    with pytest.raises(ValueError, match="Ambiguous accuracy metrics"):
        normalize_keras_evaluation(
            {"accuracy": 0.8, "binary_accuracy": other_accuracy, "loss": 0.4}
        )


@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf])
def test_nonfinite_keras_values_are_rejected(invalid: float) -> None:
    with pytest.raises(ValidationError, match="validation_accuracy"):
        normalize_keras_evaluation({"accuracy": invalid})
    with pytest.raises(ValidationError, match="validation_loss"):
        normalize_keras_evaluation({"loss": invalid})


@pytest.mark.parametrize("raw", [{"loss": None}, {"accuracy": None}])
def test_reported_missing_numeric_values_are_rejected(raw: dict[str, None]) -> None:
    with pytest.raises(ValueError, match="has no numeric value"):
        normalize_keras_evaluation(raw)


@pytest.mark.parametrize("raw", [{"accuracy": True}, {"loss": "0.4"}])
def test_non_numeric_keras_values_are_rejected(raw: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        normalize_keras_evaluation(raw)


def test_normalized_metrics_survive_state_json_round_trip() -> None:
    baseline = normalize_keras_evaluation({"loss": 1.4, "categorical_accuracy": 0.64})
    experiment = normalize_keras_evaluation({"loss": 1.1, "categorical_accuracy": 0.7})
    state = DoctorState(
        optimization_objective=OptimizationObjective(
            metric_name="validation_accuracy", direction="maximize"
        ),
        baseline_metrics=baseline,
        evaluation_metrics=experiment,
        training_history=MetricHistory(training_accuracy=[0.5, 0.7]),
        current_experiment=1,
        experiment_history=[
            ExperimentResult(experiment_number=1, validation_metrics=experiment)
        ],
        best_validation_score=0.7,
    )

    restored = DoctorState.model_validate_json(state.model_dump_json())

    assert restored == state
    assert restored.experiment_history[0].validation_metrics.validation_loss == 1.1


def test_partial_baseline_and_latest_evaluation_can_omit_selected_metric() -> None:
    accuracy_goal = OptimizationObjective(
        metric_name="validation_accuracy", direction="maximize"
    )
    state = DoctorState(
        optimization_objective=accuracy_goal,
        baseline_metrics=StandardMetrics(validation_loss=0.4),
        evaluation_metrics=StandardMetrics(validation_loss=0.3),
    )

    assert state.baseline_metrics.validation_accuracy is None
    assert state.evaluation_metrics.validation_accuracy is None


def test_completed_experiment_must_include_selected_metric() -> None:
    accuracy_goal = OptimizationObjective(
        metric_name="validation_accuracy", direction="maximize"
    )
    with pytest.raises(ValidationError, match="experiment 1 must include validation_accuracy"):
        DoctorState(
            optimization_objective=accuracy_goal,
            current_experiment=1,
            experiment_history=[
                ExperimentResult(
                    experiment_number=1,
                    validation_metrics=StandardMetrics(validation_loss=0.4),
                )
            ],
        )


def test_old_unstandardized_metric_keys_are_not_accepted_in_state() -> None:
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        DoctorState(baseline_metrics={"val_accuracy": 0.75})
