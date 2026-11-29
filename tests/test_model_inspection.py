"""Real, tiny Keras models inspected without fitting or provider requests."""

from __future__ import annotations

import tensorflow as tf
import pytest

from neural_network_doctor.agents.diagnosis import build_diagnosis_evidence, has_diagnostic_measurements
from neural_network_doctor.agents.modification import (
    ModificationValidationError, validate_modification_report,
)
from neural_network_doctor.graph.state import (
    DiagnosisFinding, DoctorState, OptimizationObjective, ResearchEvidence,
)
from neural_network_doctor.tools.inspection import inspect_model_to_state
from neural_network_doctor.tools.model_inspection import (
    MAX_SUMMARY_CHARS, ModelInspectionError, inspect_model,
)


@pytest.fixture(scope="module")
def sequential() -> tf.keras.Sequential:
    return tf.keras.Sequential([
        tf.keras.Input(shape=(8,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ], name="inspection_fixture")


def test_sequential_exact_architecture_and_counts(sequential: tf.keras.Sequential) -> None:
    report = inspect_model(sequential)
    assert report.model_type == "Sequential"
    assert report.input_shape == (None, 8)
    assert report.output_shape == (None, 1)
    assert report.layer_count == 4
    assert [layer.parameters for layer in report.layers] == [288, 0, 528, 17]
    assert report.total_parameters == 833
    assert report.trainable_parameters == 833
    assert report.non_trainable_parameters == 0
    assert report.layers[0].units == 32 and report.layers[0].activation == "relu"
    assert report.layers[1].dropout_rate == 0.2
    assert report.layers[-1].activation == "sigmoid"
    assert report.compiled is False and report.optimizer_name is None
    assert "training accuracy" not in report.architecture_summary.lower()
    assert "validation accuracy" not in report.architecture_summary.lower()
    assert "Dense-only Sequential" not in report.architecture_summary
    assert "hidden Dense" not in report.architecture_summary


def test_dense_only_summary_uses_actual_layer_indices_for_width_proposals() -> None:
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(8,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    report = inspect_model(model)
    assert [type(layer).__name__ for layer in model.layers] == ["Dense", "Dense", "Dense"]
    assert "Dense-only Sequential" in report.architecture_summary
    assert "Layer index 0: hidden Dense" in report.architecture_summary
    assert "Layer index 1: hidden Dense" in report.architecture_summary
    assert "Layer index 2: hidden Dense" not in report.architecture_summary
    assert "Layer index 2: output Dense" in report.architecture_summary

    state = DoctorState(
        architecture_summary=report.architecture_summary,
        diagnosis_findings=[DiagnosisFinding(
            issue="Possible underfitting", evidence="Measured training accuracy remains low.",
            certainty="suspected",
        )],
        research_evidence=[ResearchEvidence(
            source="capacity_note",
            recommendation="For Possible underfitting: Consider testing layer width in a hidden Dense layer.",
        )],
    )
    for index in (0, 1):
        proposal = {
            "kind": "layer_width", "parameters": {"target_layer_index": index, "units": 64},
            "rationale": "Test a hidden layer width as a controlled experiment.",
            "research_evidence_index": 0,
        }
        result = {"proposals": [proposal], "summary": "A controlled width experiment is proposed."}
        assert validate_modification_report(result, state)[1][0].parameters["target_layer_index"] == index
    proposal["parameters"] = {"target_layer_index": 2, "units": 64}
    accepted = validate_modification_report(result, state)[1][0]
    assert accepted.parameters["target_layer_index"] == 2
    # Architecture compatibility is an execution boundary enforced by the
    # model-modification engine, not a semantic judgment about LLM prose.


def test_single_dense_sequential_has_no_hidden_width_target() -> None:
    model = tf.keras.Sequential([tf.keras.Input(shape=(4,)), tf.keras.layers.Dense(1)])
    summary = inspect_model(model).architecture_summary
    assert "Dense-only Sequential" in summary
    assert "hidden Dense" not in summary


def test_dense_only_summary_stays_within_limit_at_maximum_layer_count() -> None:
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(8,)),
        *[tf.keras.layers.Dense(8, activation="relu") for _ in range(23)],
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    report = inspect_model(model)
    assert report.layer_count == 24
    assert len(report.architecture_summary) <= MAX_SUMMARY_CHARS
    assert "Layer index 22: hidden Dense" in report.architecture_summary
    assert "Layer index 23: output Dense" in report.architecture_summary


def test_functional_and_batchnorm_counts() -> None:
    inputs = tf.keras.Input(shape=(4,))
    x = tf.keras.layers.Dense(3, activation="relu")(inputs)
    x = tf.keras.layers.BatchNormalization()(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs, outputs, name="simple_functional")
    report = inspect_model(model)
    assert report.model_type == "Functional"
    assert report.input_shape == (None, 4) and report.output_shape == (None, 1)
    assert report.total_parameters == model.count_params() == 31
    assert report.trainable_parameters == 25
    assert report.non_trainable_parameters == 6
    assert [item.layer_type for item in report.layers] == [
        "InputLayer", "Dense", "BatchNormalization", "Dense",
    ]


def test_conv_and_flatten_extract_supported_config() -> None:
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(6, 6, 1)),
        tf.keras.layers.Conv2D(2, (3, 3), activation="relu"),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(2, activation="softmax"),
    ])
    report = inspect_model(model)
    assert report.layers[0].filters == 2
    assert report.layers[0].kernel_size == (3, 3)
    assert report.layers[0].activation == "relu"
    assert report.total_parameters == 86  # Conv: 20; Dense: (32 + 1) * 2 = 66.


def test_unknown_dynamic_dimension_remains_unknown() -> None:
    inputs = tf.keras.Input(shape=(None, 4))
    model = tf.keras.Model(inputs, tf.keras.layers.Dense(2)(inputs))
    report = inspect_model(model)
    assert report.input_shape == (None, None, 4)
    assert report.output_shape == (None, None, 2)


def test_compile_metadata_is_reported_only_when_available(sequential: tf.keras.Sequential) -> None:
    sequential.compile(optimizer="adam", loss="binary_crossentropy")
    report = inspect_model(sequential)
    assert report.compiled is True
    assert report.optimizer_name == "Adam"
    assert report.loss_name == "binary_crossentropy"


def test_unbuilt_custom_and_multi_input_models_fail_clearly() -> None:
    with pytest.raises(ModelInspectionError, match="unbuilt"):
        inspect_model(tf.keras.Sequential([tf.keras.layers.Dense(2)]))

    class CustomDense(tf.keras.layers.Dense):
        pass

    custom = tf.keras.Sequential([tf.keras.Input(shape=(4,)), CustomDense(2)])
    with pytest.raises(ModelInspectionError, match="Unsupported layer"):
        inspect_model(custom)

    left, right = tf.keras.Input(shape=(2,)), tf.keras.Input(shape=(2,))
    merged = tf.keras.layers.Concatenate()([left, right])
    multi = tf.keras.Model([left, right], tf.keras.layers.Dense(1)(merged))
    with pytest.raises(ModelInspectionError, match="one input"):
        inspect_model(multi)

    class Subclassed(tf.keras.Model):
        pass

    with pytest.raises(ModelInspectionError, match="Sequential or simple Functional"):
        inspect_model(Subclassed())


def test_adapter_keeps_unmeasured_metrics_unavailable_and_state_serializable(
    sequential: tf.keras.Sequential,
) -> None:
    initial = DoctorState(errors=["unrelated"], current_experiment=0)
    original = initial.model_dump_json()
    state = inspect_model_to_state(sequential, state=initial, model_ref="supplied.keras")
    assert state.model_ref == "supplied.keras"
    assert state.architecture_summary and "833" in state.architecture_summary
    assert state.errors == ["unrelated"]
    assert state.training_history is None and state.evaluation_metrics is None
    assert not has_diagnostic_measurements(build_diagnosis_evidence(state))
    assert DoctorState.model_validate_json(state.model_dump_json()) == state
    assert initial.model_dump_json() == original
    with pytest.raises(ValueError, match="Cannot replace"):
        inspect_model_to_state(sequential, state=state, model_ref="different.keras")


def test_adapter_normalizes_only_explicit_measurements(sequential: tf.keras.Sequential) -> None:
    objective = OptimizationObjective(metric_name="validation_accuracy", direction="maximize")
    state = inspect_model_to_state(
        sequential, history={"loss": [0.8, 0.6], "val_loss": [0.9, 0.7]},
        evaluation={"loss": 0.7, "binary_accuracy": 0.8},
        optimization_objective=objective,
    )
    assert state.training_history.training_loss == [0.8, 0.6]
    assert state.training_history.validation_accuracy is None
    assert state.evaluation_metrics.validation_accuracy == 0.8
    assert state.optimization_objective == objective
    evidence = build_diagnosis_evidence(state)
    assert evidence["latest_evaluation"]["metrics"]["validation_accuracy"] == 0.8
    assert evidence["training_history"]["series"]["validation_loss"] == [0.9, 0.7]
    assert state.experiment_history == [] and state.current_experiment == 0


def test_inspection_never_invokes_model_execution(sequential: tf.keras.Sequential, monkeypatch: pytest.MonkeyPatch) -> None:
    before = [weight.numpy().copy() for weight in sequential.weights]
    for method in ("fit", "evaluate", "predict", "save"):
        monkeypatch.setattr(sequential, method, lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("execution forbidden")))
    assert inspect_model(sequential).total_parameters == 833
    for original, weight in zip(before, sequential.weights):
        assert (original == weight.numpy()).all()
