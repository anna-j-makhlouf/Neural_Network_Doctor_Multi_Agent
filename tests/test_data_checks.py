"""Python-measured data checks: single-class predictions and feature scale."""

from __future__ import annotations

import numpy as np
import pytest
import tensorflow as tf

from neural_network_doctor.agents.diagnosis import build_diagnosis_evidence, data_check_evidence
from neural_network_doctor.graph.improvement_loop import _final_report
from neural_network_doctor.graph.state import (
    DataChecks, DoctorState, ExperimentResult, OptimizationObjective,
)
from neural_network_doctor.tools.data_checks import measure_data_checks, predicted_classes
from neural_network_doctor.tools.training_data import prepare_training_data
from neural_network_doctor.utils.metrics import StandardMetrics


def _model(features: int, classes: int, *, constant_class: int | None = None) -> tf.keras.Sequential:
    model = tf.keras.Sequential([tf.keras.Input((features,)), tf.keras.layers.Dense(classes, activation="softmax")])
    if constant_class is not None:  # zero weights + one large bias: always the same class
        bias = np.zeros(classes, dtype="float32")
        bias[constant_class] = 10.0
        model.layers[0].set_weights([np.zeros((features, classes), dtype="float32"), bias])
    return model


def _data(scale: float):
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(3), 40)
    features = rng.normal(size=(120, 4)).astype("float32") * np.array([1, 1, 1, scale], dtype="float32")
    return prepare_training_data(features, labels, seed=1, dataset_ref="fixture")


def test_constant_model_on_unscaled_features_is_flagged() -> None:
    data = _data(scale=1000.0)
    checks = measure_data_checks(_model(4, 3, constant_class=2), data)
    assert checks.baseline_predicts_single_class is True
    assert checks.baseline_predicted_class_count == 1
    assert checks.features_look_unscaled is True
    assert checks.validation_size == data.y_val.size
    assert checks.validation_majority_class_share == pytest.approx(
        np.bincount(data.y_val).max() / data.y_val.size)


def test_spread_predictions_on_standardized_features_pass() -> None:
    data = _data(scale=1.0)
    model = _model(4, 3)
    model.layers[0].set_weights([np.eye(4, 3, dtype="float32") * 5, np.zeros(3, dtype="float32")])
    checks = measure_data_checks(model, data)
    assert checks.baseline_predicts_single_class is False
    assert checks.features_look_unscaled is False


def test_binary_sigmoid_outputs_are_thresholded() -> None:
    model = tf.keras.Sequential([tf.keras.Input((1,)), tf.keras.layers.Dense(1, activation="sigmoid")])
    model.layers[0].set_weights([np.array([[10.0]], dtype="float32"), np.zeros(1, dtype="float32")])
    assert predicted_classes(model, np.array([[-1.0], [1.0]], dtype="float32")).tolist() == [0, 1]


def _checks(**changes: object) -> DataChecks:
    values = dict(validation_size=29, class_count=4, validation_majority_class_share=11 / 29,
                  baseline_predicted_class_count=1, baseline_predicts_single_class=True,
                  feature_abs_max=4254.0, feature_std_ratio=900.0, features_look_unscaled=True)
    return DataChecks(**{**values, **changes})


def test_evidence_notes_reach_diagnosis() -> None:
    evidence = build_diagnosis_evidence(DoctorState(data_checks=_checks()))
    notes = " ".join(evidence["data_checks"]["notes"])
    assert "same class for every validation sample" in notes
    assert "look unscaled" in notes and "only 29 samples" in notes
    assert data_check_evidence(None) is None
    quiet = data_check_evidence(_checks(baseline_predicts_single_class=False, baseline_predicted_class_count=3,
                                        features_look_unscaled=False, validation_size=200))
    assert quiet["notes"] == []


def test_final_report_explains_single_class_and_scaling() -> None:
    share = 11 / 29
    state = DoctorState(
        optimization_objective=OptimizationObjective(metric_name="validation_accuracy", direction="maximize"),
        baseline_metrics=StandardMetrics(validation_accuracy=share), data_checks=_checks(),
        current_experiment=2,
        experiment_history=[
            ExperimentResult(experiment_number=1, validation_metrics=StandardMetrics(validation_accuracy=share)),
            ExperimentResult(experiment_number=2, validation_metrics=StandardMetrics(validation_accuracy=0.5)),
        ],
    )
    report = _final_report(state)
    assert "predicted the same class for every validation sample" in report
    assert "1 of 2 completed candidate(s) scored exactly that share" in report
    assert "StandardScaler" in report
    clean = state.with_updates(data_checks=_checks(baseline_predicts_single_class=False,
                                                   baseline_predicted_class_count=4,
                                                   features_look_unscaled=False))
    assert "Data check" not in _final_report(clean) and "StandardScaler" not in _final_report(clean)


def test_data_checks_survive_checkpoint_serialization() -> None:
    from neural_network_doctor.graph.memory import _state_model_types

    assert ("neural_network_doctor.graph.state", "DataChecks") in _state_model_types()
    state = DoctorState(data_checks=_checks())
    assert DoctorState.model_validate_json(state.model_dump_json()) == state


def test_zero_one_data_with_near_constant_columns_is_not_called_unscaled() -> None:
    # Like digits pixels / 16: values in [0, 1], some columns almost always 0
    # (spread ratio far above 50) -- regression for a false "unscaled" warning.
    rng = np.random.default_rng(0)
    features = rng.uniform(0, 1, size=(120, 4)).astype("float32")
    features[:, 3] = 0.0
    features[:3, 3] = 0.01
    labels = np.repeat(np.arange(3), 40)
    data = prepare_training_data(features, labels, seed=1, dataset_ref="fixture")
    checks = measure_data_checks(_model(4, 3), data)
    assert checks.feature_abs_max <= 1.0 and checks.feature_std_ratio > 50
    assert checks.features_look_unscaled is False
