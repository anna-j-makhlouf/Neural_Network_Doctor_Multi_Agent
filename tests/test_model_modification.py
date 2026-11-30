"""Offline tests for applying grounded changes to tiny, built Keras models."""

from __future__ import annotations

import numpy as np
import pytest
import tensorflow as tf

import neural_network_doctor.tools.model_modification as modification_engine
from neural_network_doctor.graph.state import (
    DiagnosisFinding, DoctorState, ModificationProposal, OptimizationObjective,
    ResearchEvidence,
)
from neural_network_doctor.tools.model_inspection import inspect_model
from neural_network_doctor.tools.model_modification import (
    CompilationSpec, ModelModificationError, apply_model_modification,
)


def _compiled_model(*, include_dropout: bool) -> tf.keras.Sequential:
    layers = [
        tf.keras.Input(shape=(4,)),
        tf.keras.layers.Dense(6, activation="relu", name="hidden"),
    ]
    if include_dropout:
        layers.append(tf.keras.layers.Dropout(0.2, name="dropout"))
    layers.append(tf.keras.layers.Dense(1, activation="sigmoid", name="output"))
    candidate = tf.keras.Sequential(layers, name="tiny_binary_classifier")
    candidate.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
        loss="binary_crossentropy", metrics=["accuracy"],
    )
    # Give copied weights recognizable values without fitting the model.
    for index, weight in enumerate(candidate.weights):
        weight.assign(tf.ones_like(weight) * (index + 1) / 10)
    return candidate


@pytest.fixture
def model() -> tf.keras.Sequential:
    return _compiled_model(include_dropout=True)


@pytest.fixture
def dense_only_model() -> tf.keras.Sequential:
    return _compiled_model(include_dropout=False)


_PARAMETERS: dict[str, dict[str, object]] = {
    "learning_rate": {"value": 0.002},
    "dropout": {"rate": 0.3},
    "l2": {"factor": 0.004},
    "l1": {"target_layer_index": 0, "factor": 0.003},
    "layer_width": {"target_layer_index": 0, "units": 8},
    "activation": {"target_layer_index": 0, "activation": "tanh"},
    "initializer": {"target_layer_index": 0, "initializer": "he_normal"},
    "optimizer": {"name": "SGD"},
    "gradient_clipping": {"clipnorm": 1.0},
    "early_stopping": {
        "monitor": "val_loss", "patience": 3, "restore_best_weights": True,
    },
}
_RECOMMENDATIONS = {
    "learning_rate": "Consider testing a different learning rate.",
    "dropout": "Consider testing dropout for regularization.",
    "l2": "Consider testing L2 regularization.",
    "l1": "Consider testing L1 regularization.",
    "layer_width": "Consider testing layer width in a hidden Dense layer.",
    "activation": "Consider testing an alternative hidden-layer activation.",
    "initializer": "Consider testing an alternative kernel initializer.",
    "optimizer": "Consider testing another optimizer.",
    "gradient_clipping": "Consider testing norm clipping.",
    "momentum": "Consider testing SGD momentum.",
    "adam_beta": "Consider testing Adam beta settings.",
    "early_stopping": "Consider testing early stopping on validation loss.",
}


def _proposal(kind: str, parameters: dict[str, object] | None = None,
              *, research_evidence_index: int | None = 0) -> ModificationProposal:
    return ModificationProposal(
        kind=kind, parameters=_PARAMETERS[kind] if parameters is None else parameters,
        rationale="Test this supported change for a suspected issue.",
        research_evidence_index=research_evidence_index,
    )


def _state(model: tf.keras.Model, proposal: ModificationProposal) -> DoctorState:
    issue = "Possible model issue"
    return DoctorState(
        model_ref="tiny_binary_classifier.keras",
        architecture_summary=inspect_model(model).architecture_summary,
        diagnosis_findings=[DiagnosisFinding(
            issue=issue, evidence="Synthetic fixture observation.", certainty="suspected",
        )],
        research_evidence=[ResearchEvidence(
            source="course_note | Synthetic test source",
            recommendation=f"For {issue}: {_RECOMMENDATIONS[proposal.kind]}",
        )],
        proposed_modifications=[proposal],
        stage="modification",
    )


def _weight_snapshot(model: tf.keras.Model) -> list[np.ndarray]:
    return [weight.numpy().copy() for weight in model.weights]


def _model_for_kind(
    model: tf.keras.Sequential, dense_only_model: tf.keras.Sequential, kind: str,
) -> tf.keras.Sequential:
    return dense_only_model if kind == "layer_width" else model


def _assert_weights_equal(actual: tf.keras.Model, expected: list[np.ndarray]) -> None:
    assert len(actual.weights) == len(expected)
    for weight, previous in zip(actual.weights, expected, strict=True):
        np.testing.assert_array_equal(weight.numpy(), previous)


@pytest.mark.parametrize("kind", list(_PARAMETERS))
def test_supported_changes_return_valid_independent_models(
    model: tf.keras.Sequential, dense_only_model: tf.keras.Sequential, kind: str,
) -> None:
    model = _model_for_kind(model, dense_only_model, kind)
    proposal = _proposal(kind)
    state = _state(model, proposal)
    previous_weights = _weight_snapshot(model)
    previous_state = state.model_dump_json()
    previous_summary = inspect_model(model).architecture_summary

    result = apply_model_modification(model, proposal, state=state)

    assert result.model is not model
    assert isinstance(result.model, tf.keras.Model)
    assert result.model.built and result.model.compiled
    assert result.kind == kind
    assert result.parameters == proposal.parameters
    assert result.original_architecture_summary == previous_summary
    assert result.candidate_architecture_summary == inspect_model(result.model).architecture_summary
    assert result.original_parameter_count == model.count_params()
    assert result.candidate_parameter_count == result.model.count_params()
    assert result.change_description and result.change_category
    assert result.weight_policy and result.compilation_policy
    assert all(new is not old for new in result.model.weights for old in model.weights)
    _assert_weights_equal(model, previous_weights)
    assert inspect_model(model).architecture_summary == previous_summary
    assert state.model_dump_json() == previous_state
    assert state.current_experiment == 0
    assert state.experiment_history == [] and state.failed_experiments == []


@pytest.mark.parametrize("kind", ["learning_rate", "dropout", "l2", "early_stopping"])
def test_nonstructural_changes_copy_weights(model: tf.keras.Sequential, kind: str) -> None:
    proposal = _proposal(kind)
    result = apply_model_modification(model, proposal, state=_state(model, proposal))
    _assert_weights_equal(result.model, _weight_snapshot(model))


def test_learning_rate_changes_only_candidate_optimizer(model: tf.keras.Sequential) -> None:
    proposal = _proposal("learning_rate")
    result = apply_model_modification(model, proposal, state=_state(model, proposal))
    assert float(result.model.optimizer.learning_rate.numpy()) == pytest.approx(0.002)
    assert float(model.optimizer.learning_rate.numpy()) == pytest.approx(0.01)
    assert type(result.model.optimizer) is type(model.optimizer)
    assert result.callbacks == () or result.callbacks == []


def test_candidate_optimizer_starts_without_original_training_state(
    model: tf.keras.Sequential,
) -> None:
    # Simulate preexisting optimizer state without calling fit or train_on_batch.
    model.optimizer.iterations.assign(5)
    proposal = _proposal("learning_rate")
    result = apply_model_modification(model, proposal, state=_state(model, proposal))
    assert int(model.optimizer.iterations.numpy()) == 5
    assert int(result.model.optimizer.iterations.numpy()) == 0
    assert result.model.optimizer is not model.optimizer


@pytest.mark.parametrize("name", ["SGD", "RMSprop", "AdamW", "Adam"])
def test_optimizer_switch_preserves_learning_rate_and_save_load(model: tf.keras.Sequential, tmp_path, name: str) -> None:
    if name == "Adam":
        model.compile(optimizer=tf.keras.optimizers.SGD(0.01), loss="binary_crossentropy", metrics=["accuracy"])
    proposal = _proposal("optimizer", {"name": name})
    result = apply_model_modification(model, proposal, state=_state(model, proposal))
    assert type(result.model.optimizer).__name__ == name
    assert float(result.model.optimizer.learning_rate.numpy()) == pytest.approx(0.01)
    assert type(model.optimizer).__name__ == ("SGD" if name == "Adam" else "Adam")
    result.model.fit(np.zeros((8, 4), dtype="float32"), np.zeros((8, 1), dtype="float32"), epochs=1, verbose=0)
    path = tmp_path / f"{name}.keras"
    result.model.save(path)
    loaded = tf.keras.models.load_model(path, safe_mode=True)
    assert type(loaded.optimizer).__name__ == name


def test_gradient_clipping_trains_and_survives_another_candidate(model: tf.keras.Sequential, tmp_path) -> None:
    proposal = _proposal("gradient_clipping")
    result = apply_model_modification(model, proposal, state=_state(model, proposal))
    assert result.model.optimizer.clipnorm == pytest.approx(1.0)
    assert type(result.model.optimizer) is type(model.optimizer)
    result.model.fit(np.zeros((8, 4), dtype="float32"), np.zeros((8, 1), dtype="float32"), epochs=1, verbose=0)
    path = tmp_path / "clipped.keras"
    result.model.save(path)
    loaded = tf.keras.models.load_model(path, safe_mode=True)
    next_proposal = _proposal("learning_rate")
    next_model = apply_model_modification(loaded, next_proposal, state=_state(loaded, next_proposal)).model
    assert next_model.optimizer.clipnorm == pytest.approx(1.0)


def test_sgd_momentum_trains_and_survives_another_candidate(model: tf.keras.Sequential, tmp_path) -> None:
    model.compile(optimizer=tf.keras.optimizers.SGD(0.01), loss="binary_crossentropy", metrics=["accuracy"])
    proposal = _proposal("momentum", {"momentum": 0.8})
    result = apply_model_modification(model, proposal, state=_state(model, proposal))
    assert result.model.optimizer.momentum == pytest.approx(0.8)
    result.model.fit(np.zeros((8, 4), dtype="float32"), np.zeros((8, 1), dtype="float32"), epochs=1, verbose=0)
    path = tmp_path / "momentum.keras"
    result.model.save(path)
    loaded = tf.keras.models.load_model(path, safe_mode=True)
    next_proposal = _proposal("learning_rate")
    next_model = apply_model_modification(loaded, next_proposal, state=_state(loaded, next_proposal)).model
    assert next_model.optimizer.momentum == pytest.approx(0.8)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss="binary_crossentropy", metrics=["accuracy"])
    with pytest.raises(ModelModificationError, match="require SGD"):
        apply_model_modification(model, proposal, state=_state(model, proposal))


@pytest.mark.parametrize("optimizer_class", [tf.keras.optimizers.Adam, tf.keras.optimizers.AdamW])
def test_adam_beta_trains_and_survives_another_candidate(model: tf.keras.Sequential, tmp_path, optimizer_class) -> None:
    model.compile(optimizer=optimizer_class(0.01), loss="binary_crossentropy", metrics=["accuracy"])
    proposal = _proposal("adam_beta", {"beta_1": 0.8})
    result = apply_model_modification(model, proposal, state=_state(model, proposal))
    assert result.model.optimizer.beta_1 == pytest.approx(0.8)
    assert result.model.optimizer.beta_2 == pytest.approx(model.optimizer.beta_2)
    result.model.fit(np.zeros((8, 4), dtype="float32"), np.zeros((8, 1), dtype="float32"), epochs=1, verbose=0)
    path = tmp_path / "beta.keras"
    result.model.save(path)
    loaded = tf.keras.models.load_model(path, safe_mode=True)
    next_proposal = _proposal("learning_rate")
    next_model = apply_model_modification(loaded, next_proposal, state=_state(loaded, next_proposal)).model
    assert next_model.optimizer.beta_1 == pytest.approx(0.8)
    model.compile(optimizer=tf.keras.optimizers.SGD(0.01), loss="binary_crossentropy", metrics=["accuracy"])
    with pytest.raises(ModelModificationError, match="require Adam"):
        apply_model_modification(model, proposal, state=_state(model, proposal))


def test_activation_trains_saves_loads_and_is_inherited(model: tf.keras.Sequential, tmp_path) -> None:
    proposal = _proposal("activation")
    result = apply_model_modification(model, proposal, state=_state(model, proposal))
    assert result.model.layers[0].activation.__name__ == "tanh"
    assert model.layers[0].activation.__name__ == "relu"
    assert result.model.layers[-1].activation.__name__ == "sigmoid"
    x = np.zeros((8, 4), dtype="float32")
    y = np.zeros((8, 1), dtype="float32")
    result.model.fit(x, y, epochs=1, batch_size=4, verbose=0)
    path = tmp_path / "candidate.keras"
    result.model.save(path)
    loaded = tf.keras.models.load_model(path, safe_mode=True)
    assert loaded.layers[0].activation.__name__ == "tanh"
    next_proposal = _proposal("learning_rate")
    next_model = apply_model_modification(loaded, next_proposal, state=_state(loaded, next_proposal)).model
    assert next_model.layers[0].activation.__name__ == "tanh"


def test_activation_cannot_change_output_layer(model: tf.keras.Sequential) -> None:
    proposal = _proposal("activation", {"target_layer_index": 2, "activation": "tanh"})
    with pytest.raises(ModelModificationError, match="hidden Dense"):
        apply_model_modification(model, proposal, state=_state(model, proposal))


def test_initializer_trains_saves_and_is_inherited(model: tf.keras.Sequential, tmp_path) -> None:
    proposal = _proposal("initializer")
    result = apply_model_modification(model, proposal, state=_state(model, proposal))
    assert isinstance(result.model.layers[0].kernel_initializer, tf.keras.initializers.HeNormal)
    assert isinstance(model.layers[0].kernel_initializer, tf.keras.initializers.GlorotUniform)
    assert result.weight_policy == "fresh_initialization"
    x = np.zeros((8, 4), dtype="float32")
    y = np.zeros((8, 1), dtype="float32")
    result.model.fit(x, y, epochs=1, batch_size=4, verbose=0)
    path = tmp_path / "initializer.keras"
    result.model.save(path)
    loaded = tf.keras.models.load_model(path, safe_mode=True)
    assert isinstance(loaded.layers[0].kernel_initializer, tf.keras.initializers.HeNormal)
    next_proposal = _proposal("learning_rate")
    next_model = apply_model_modification(loaded, next_proposal, state=_state(loaded, next_proposal)).model
    assert isinstance(next_model.layers[0].kernel_initializer, tf.keras.initializers.HeNormal)


def test_l1_preserves_existing_l2_and_survives_save_load(model: tf.keras.Sequential, tmp_path) -> None:
    l2_proposal = _proposal("l2")
    parent = apply_model_modification(model, l2_proposal, state=_state(model, l2_proposal)).model
    l1_proposal = _proposal("l1")
    candidate = apply_model_modification(parent, l1_proposal, state=_state(parent, l1_proposal)).model
    regularizer = candidate.layers[0].kernel_regularizer
    assert regularizer.l1 == pytest.approx(0.003)
    assert regularizer.l2 == pytest.approx(0.004)
    candidate.fit(np.zeros((8, 4), dtype="float32"), np.zeros((8, 1), dtype="float32"), epochs=1, verbose=0)
    path = tmp_path / "regularized.keras"
    candidate.save(path)
    loaded = tf.keras.models.load_model(path, safe_mode=True)
    next_proposal = _proposal("learning_rate")
    inherited = apply_model_modification(loaded, next_proposal, state=_state(loaded, next_proposal)).model
    assert inherited.layers[0].kernel_regularizer.l1 == pytest.approx(0.003)
    assert inherited.layers[0].kernel_regularizer.l2 == pytest.approx(0.004)


def test_dropout_changes_candidate_rate_without_new_parameters(model: tf.keras.Sequential) -> None:
    proposal = _proposal("dropout")
    result = apply_model_modification(model, proposal, state=_state(model, proposal))
    assert result.model.layers[1].rate == pytest.approx(0.3)
    assert model.layers[1].rate == pytest.approx(0.2)
    assert result.candidate_parameter_count == result.original_parameter_count


def test_dropout_can_be_inserted_after_hidden_dense(dense_only_model: tf.keras.Sequential) -> None:
    model = dense_only_model
    proposal = _proposal("dropout")
    before = _weight_snapshot(model)
    result = apply_model_modification(model, proposal, state=_state(model, proposal))
    assert len(model.layers) == 2
    assert [type(layer) for layer in result.model.layers] == [
        tf.keras.layers.Dense, tf.keras.layers.Dropout, tf.keras.layers.Dense,
    ]
    assert result.model.layers[1].rate == pytest.approx(0.3)
    assert result.candidate_parameter_count == result.original_parameter_count
    _assert_weights_equal(result.model, before)


def test_l2_changes_candidate_hidden_dense_regularizer(model: tf.keras.Sequential) -> None:
    proposal = _proposal("l2")
    result = apply_model_modification(model, proposal, state=_state(model, proposal))
    regularizer = result.model.layers[0].kernel_regularizer
    assert isinstance(regularizer, tf.keras.regularizers.L2)
    assert regularizer.l2 == pytest.approx(0.004)
    assert model.layers[0].kernel_regularizer is None
    assert result.candidate_parameter_count == result.original_parameter_count


def test_existing_hidden_l2_is_not_overwritten() -> None:
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(4,)),
        tf.keras.layers.Dense(
            6, activation="relu", kernel_regularizer=tf.keras.regularizers.L2(0.001),
        ),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss="binary_crossentropy")
    proposal = _proposal("l2")
    with pytest.raises(ModelModificationError):
        apply_model_modification(model, proposal, state=_state(model, proposal))
    assert model.layers[0].kernel_regularizer.l2 == pytest.approx(0.001)


def test_layer_width_rebuilds_with_fresh_weights(dense_only_model: tf.keras.Sequential) -> None:
    model = dense_only_model
    proposal = _proposal("layer_width")
    result = apply_model_modification(model, proposal, state=_state(model, proposal))
    assert result.model.layers[0].units == 8
    assert model.layers[0].units == 6
    assert result.model.input_shape == model.input_shape
    assert result.model.output_shape == model.output_shape
    assert result.candidate_parameter_count == 49
    assert result.original_parameter_count == 37
    # Width changes invalidate connected weights; even compatible output biases
    # must start fresh rather than inheriting trained state from the original.
    assert not np.array_equal(
        result.model.layers[-1].bias.numpy(), model.layers[-1].bias.numpy()
    )


def test_output_layer_width_is_not_a_supported_target(dense_only_model: tf.keras.Sequential) -> None:
    proposal = _proposal("layer_width", {"target_layer_index": 1, "units": 8})
    with pytest.raises(ModelModificationError):
        apply_model_modification(
            dense_only_model, proposal, state=_state(dense_only_model, proposal)
        )


def test_candidate_parameter_cap_is_checked_before_rebuilding(
    dense_only_model: tf.keras.Sequential, monkeypatch: pytest.MonkeyPatch,
) -> None:
    proposal = _proposal("layer_width")
    state = _state(dense_only_model, proposal)
    original = _weight_snapshot(dense_only_model)
    monkeypatch.setattr(modification_engine, "MAX_MODEL_PARAMETERS", 40)
    with pytest.raises(ModelModificationError, match="parameter limit"):
        apply_model_modification(dense_only_model, proposal, state=state)
    _assert_weights_equal(dense_only_model, original)
    assert state.current_experiment == 0 and not state.experiment_history


def test_early_stopping_returns_callback_without_changing_layers(model: tf.keras.Sequential) -> None:
    proposal = _proposal("early_stopping")
    result = apply_model_modification(model, proposal, state=_state(model, proposal))
    assert len(result.callbacks) == 1
    callback = result.callbacks[0]
    assert isinstance(callback, tf.keras.callbacks.EarlyStopping)
    assert callback.monitor == "val_loss"
    assert callback.patience == 3
    assert callback.restore_best_weights is True
    assert result.candidate_parameter_count == result.original_parameter_count


def test_early_stopping_accuracy_monitor_requires_matching_metric(
    model: tf.keras.Sequential,
) -> None:
    model.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss="binary_crossentropy")
    proposal = _proposal("early_stopping", {
        "monitor": "val_accuracy", "patience": 3, "restore_best_weights": True,
    })
    with pytest.raises(ModelModificationError):
        apply_model_modification(model, proposal, state=_state(model, proposal))


def test_uncompiled_model_requires_explicit_compile_spec() -> None:
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(4,)),
        tf.keras.layers.Dense(6, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    proposal = _proposal("learning_rate")
    state = _state(model, proposal)
    with pytest.raises(ModelModificationError):
        apply_model_modification(model, proposal, state=state)

    spec = CompilationSpec(
        optimizer="Adam", loss="binary_crossentropy", metrics=("accuracy",),
        learning_rate=0.01,
    )
    before = _weight_snapshot(model)
    result = apply_model_modification(
        model, proposal, state=state, compilation_spec=spec,
    )
    assert result.model.compiled and not model.compiled
    assert result.compilation.source == "explicit_specification"
    assert float(result.model.optimizer.learning_rate.numpy()) == pytest.approx(0.002)
    _assert_weights_equal(result.model, before)
    assert state.current_experiment == 0 and not state.experiment_history


@pytest.mark.parametrize(("kind", "parameters"), [
    ("learning_rate", {"value": 0.0}),
    ("learning_rate", {"value": "0.002"}),
    ("dropout", {"rate": 0.7}),
    ("dropout", {"rate": 0.3, "unexpected": True}),
    ("l2", {"factor": -0.01}),
    ("layer_width", {"target_layer_index": 2, "units": 8}),
    ("layer_width", {"target_layer_index": 0, "units": 513}),
    ("early_stopping", {"monitor": "loss", "patience": 3,
                        "restore_best_weights": True}),
])
def test_invalid_or_inapplicable_parameters_are_rejected(
    model: tf.keras.Sequential, dense_only_model: tf.keras.Sequential,
    kind: str, parameters: dict[str, object],
) -> None:
    model = _model_for_kind(model, dense_only_model, kind)
    proposal = _proposal(kind, parameters)
    with pytest.raises(ModelModificationError):
        apply_model_modification(model, proposal, state=_state(model, proposal))


@pytest.mark.parametrize(("kind", "parameters"), [
    ("learning_rate", {"value": 0.01}),
    ("dropout", {"rate": 0.2}),
    ("layer_width", {"target_layer_index": 0, "units": 6}),
])
def test_no_op_changes_are_rejected(
    model: tf.keras.Sequential, dense_only_model: tf.keras.Sequential,
    kind: str, parameters: dict[str, object],
) -> None:
    model = _model_for_kind(model, dense_only_model, kind)
    proposal = _proposal(kind, parameters)
    with pytest.raises(ModelModificationError):
        apply_model_modification(model, proposal, state=_state(model, proposal))


def test_unsupported_functional_architecture_is_rejected() -> None:
    inputs = tf.keras.Input(shape=(4,))
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(inputs)
    model = tf.keras.Model(inputs, outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss="binary_crossentropy")
    proposal = _proposal("learning_rate")
    with pytest.raises(ModelModificationError):
        apply_model_modification(model, proposal, state=_state(model, proposal))


def test_unsupported_optimizer_is_rejected(model: tf.keras.Sequential) -> None:
    model.compile(optimizer=tf.keras.optimizers.Ftrl(0.01), loss="binary_crossentropy")
    proposal = _proposal("learning_rate")
    with pytest.raises(ModelModificationError):
        apply_model_modification(model, proposal, state=_state(model, proposal))


def test_unsupported_loss_is_rejected(model: tf.keras.Sequential) -> None:
    model.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss="mean_squared_error")
    proposal = _proposal("learning_rate")
    with pytest.raises(ModelModificationError):
        apply_model_modification(model, proposal, state=_state(model, proposal))


def test_custom_initializer_is_rejected() -> None:
    class CustomInitializer(tf.keras.initializers.GlorotUniform):
        pass

    model = tf.keras.Sequential([
        tf.keras.Input(shape=(4,)),
        tf.keras.layers.Dense(6, activation="relu", kernel_initializer=CustomInitializer()),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss="binary_crossentropy")
    proposal = _proposal("learning_rate")
    with pytest.raises(ModelModificationError):
        apply_model_modification(model, proposal, state=_state(model, proposal))


def test_proposal_must_be_in_current_state(model: tf.keras.Sequential) -> None:
    proposal = _proposal("dropout")
    state = _state(model, proposal).with_updates(proposed_modifications=[])
    with pytest.raises(ModelModificationError):
        apply_model_modification(model, proposal, state=state)


def test_proposal_can_execute_with_indexed_research_despite_different_wording(model: tf.keras.Sequential) -> None:
    proposal = _proposal("dropout")
    state = _state(model, proposal).with_updates(research_evidence=[ResearchEvidence(
        source="course_note", recommendation="For Possible model issue: Consider early stopping."
    )])
    result = apply_model_modification(model, proposal, state=state)
    assert result.model is not model


def test_proposal_requires_research_index(model: tf.keras.Sequential) -> None:
    proposal = _proposal("dropout", research_evidence_index=None)
    with pytest.raises(ModelModificationError):
        apply_model_modification(model, proposal, state=_state(model, proposal))


def test_state_must_identify_current_model_and_architecture(model: tf.keras.Sequential) -> None:
    proposal = _proposal("dropout")
    state = _state(model, proposal)
    for stale_state in (
        state.with_updates(model_ref=None),
        state.with_updates(architecture_summary="A different architecture was inspected."),
    ):
        with pytest.raises(ModelModificationError):
            apply_model_modification(model, proposal, state=stale_state)


def test_applying_change_never_runs_training_or_records_results(
    model: tf.keras.Sequential, monkeypatch: pytest.MonkeyPatch,
) -> None:
    proposal = _proposal("dropout")
    state = _state(model, proposal)
    before = state.model_dump_json()

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("The modification engine must not train or evaluate")

    for method in ("fit", "evaluate", "predict", "save"):
        monkeypatch.setattr(model, method, forbidden)
    result = apply_model_modification(model, proposal, state=state)
    assert result.model is not model
    assert state.model_dump_json() == before
    assert state.current_experiment == 0
    assert not state.experiment_history and not state.failed_experiments


def test_nonfinite_original_weights_are_rejected_without_mutation(
    model: tf.keras.Sequential,
) -> None:
    weights = model.get_weights()
    weights[0][0, 0] = float("nan")
    model.set_weights(weights)
    proposal = _proposal("dropout")
    with pytest.raises(ModelModificationError, match="nonfinite"):
        apply_model_modification(model, proposal, state=_state(model, proposal))
    assert np.isnan(model.get_weights()[0][0, 0])


def test_accuracy_objective_requires_compiled_accuracy_metric(
    model: tf.keras.Sequential,
) -> None:
    model.compile(optimizer=tf.keras.optimizers.Adam(0.01), loss="binary_crossentropy")
    proposal = _proposal("dropout")
    state = _state(model, proposal).with_updates(optimization_objective=OptimizationObjective(
        metric_name="validation_accuracy", direction="maximize",
    ))
    with pytest.raises(ModelModificationError, match="accuracy objective"):
        apply_model_modification(model, proposal, state=state)


def test_mutated_nested_state_is_revalidated_at_execution_boundary(
    model: tf.keras.Sequential,
) -> None:
    proposal = _proposal("dropout")
    state = _state(model, proposal)
    state.proposed_modifications.append("unvalidated")  # type: ignore[arg-type]
    with pytest.raises(ModelModificationError, match="State failed"):
        apply_model_modification(model, proposal, state=state)


def test_fully_frozen_model_is_rejected(model: tf.keras.Sequential) -> None:
    model.trainable = False
    proposal = _proposal("dropout")
    with pytest.raises(ModelModificationError, match="frozen"):
        apply_model_modification(model, proposal, state=_state(model, proposal))
