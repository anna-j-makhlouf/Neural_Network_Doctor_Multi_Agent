"""Measured, bounded Task 14 baseline and candidate training checks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from pydantic import ValidationError

import neural_network_doctor.tools.model_training as training_engine
from neural_network_doctor.agents.modification import validate_modification_report
from neural_network_doctor.graph.state import (
    DiagnosisFinding, DoctorState, FailedExperiment, OptimizationObjective,
    ResearchEvidence,
)
from neural_network_doctor.tools.model_inspection import inspect_model
from neural_network_doctor.tools.model_modification import build_fresh_supported_clone
from neural_network_doctor.tools.model_training import (
    ModelTrainingError, TrainingConfig, run_controlled_experiment,
)
from neural_network_doctor.tools.training_data import prepare_training_data
from neural_network_doctor.tools.training_persistence import TrainingPersistenceError


def _model(*, accuracy: bool = True) -> tf.keras.Sequential:
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(4,)),
        tf.keras.layers.Dense(6, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ], name="small_training_fixture")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
        loss="binary_crossentropy", metrics=["accuracy"] if accuracy else [],
    )
    return model


def _data():
    axis = np.linspace(-1, 1, 32, dtype=np.float32)
    features = np.column_stack((axis, axis * axis, np.sin(axis), np.cos(axis))).astype(np.float32)
    labels = (axis > 0).astype(np.int64)
    return prepare_training_data(features, labels, seed=11, dataset_ref="local-training-fixture")


_PARAMETERS = {
    "learning_rate": {"value": 0.003},
    "dropout": {"rate": 0.2},
    "l2": {"factor": 0.001},
    "l1": {"target_layer_index": 0, "factor": 0.001},
    "layer_width": {"target_layer_index": 0, "units": 8},
    "activation": {"target_layer_index": 0, "activation": "tanh"},
    "initializer": {"target_layer_index": 0, "initializer": "he_normal"},
    "optimizer": {"name": "SGD"},
    "gradient_clipping": {"clipnorm": 1.0},
    "adam_beta": {"beta_1": 0.8},
    "early_stopping": {"monitor": "val_loss", "patience": 1,
                       "restore_best_weights": True},
}


def _state(model, data, *, kind="learning_rate", objective=None):
    if objective is None:
        objective = OptimizationObjective(metric_name="validation_accuracy", direction="maximize")
    issue = "Possible optimization issue"
    action = kind.replace("_", " ")
    state = DoctorState(
        model_ref="in-memory-template",
        architecture_summary=inspect_model(model).architecture_summary,
        dataset_ref=data.dataset_ref,
        optimization_objective=objective,
        diagnosis_findings=[DiagnosisFinding(issue=issue, evidence="A local test hypothesis.")],
        research_evidence=[ResearchEvidence(
            source="local_fixture",
            recommendation=f"For {issue}: Consider testing {action} as an experiment.",
        )],
    )
    _, proposals = validate_modification_report({
        "proposals": [{
            "kind": kind, "parameters": _PARAMETERS[kind],
            "rationale": "Test one supported change under a fixed protocol.",
            "research_evidence_index": 0,
        }],
        "summary": "One controlled trial is proposed.",
    }, state)
    return state.with_updates(proposed_modifications=proposals), proposals[0]


def _config(data, *, objective=None, epochs=1):
    if objective is None:
        objective = OptimizationObjective(metric_name="validation_accuracy", direction="maximize")
    return TrainingConfig(
        epochs=epochs, batch_size=8, seed=11, dataset_ref=data.dataset_ref,
        validation_split_ref=data.validation_split_ref, objective=objective,
        initialization="from_scratch", shuffle=False, deterministic=False,
    )


@pytest.mark.parametrize("kind", list(_PARAMETERS))
def test_all_supported_proposals_produce_real_measured_artifacts(
    tmp_path: Path, kind: str,
) -> None:
    model, data = _model(), _data()
    state, proposal = _state(model, data, kind=kind)
    original_weights = [weight.copy() for weight in model.get_weights()]
    result = run_controlled_experiment(
        model, proposal, state=state, data=data, config=_config(data),
        output_dir=tmp_path / "artifacts",
    )
    assert result.error is None and result.candidate is not None
    assert result.assessment is not None and len(result.assessment.comparisons) == 1
    assert result.state.current_experiment == 1
    assert len(result.state.experiment_history) == 1
    assert result.state.failed_experiments == []
    assert result.state.best_model_ref is None and result.state.best_validation_score is None
    assert result.state.experiment_history[0].validation_metrics == result.candidate.metrics
    assert result.state.experiment_history[0].model_ref == result.candidate.model_ref
    assert result.state.baseline_protocol == result.state.experiment_protocol
    assert result.state.experiment_protocol.data_fingerprint == data.data_fingerprint
    assert result.state.experiment_protocol.batch_size == 8
    assert result.state.experiment_protocol.shuffle is False
    for run in (result.baseline, result.candidate):
        assert 1 <= run.epochs_completed <= run.max_epochs == 1
        assert run.history.training_loss is not None
        assert run.metrics.validation_loss is not None
        assert run.metrics.validation_accuracy is not None
        path = Path(run.model_ref)
        assert path.is_file() and path.stat().st_size > 0
        metadata = json.loads(path.with_name("metadata.json").read_text())
        assert metadata["model_ref"] == run.model_ref
        assert metadata["validation_metrics"]["validation_accuracy"] == run.metrics.validation_accuracy
        assert metadata["data_fingerprint"] == data.data_fingerprint
        loaded = tf.keras.models.load_model(path, compile=False, safe_mode=True)
        assert loaded.count_params() == run.parameter_count
    assert result.baseline.model is not result.candidate.model
    assert result.baseline.model is not model
    assert result.candidate.model is not model
    assert all(np.array_equal(before, after) for before, after in zip(original_weights, model.get_weights()))
    assert int(model.optimizer.iterations.numpy()) == 0
    assert DoctorState.model_validate_json(result.state.model_dump_json()) == result.state


def test_sgd_momentum_runs_through_training_engine(tmp_path: Path) -> None:
    model, data = _model(), _data()
    model.compile(optimizer=tf.keras.optimizers.SGD(0.01), loss="binary_crossentropy", metrics=["accuracy"])
    state, _ = _state(model, data)
    _, proposals = validate_modification_report({"proposals": [{"kind": "momentum", "parameters": {"momentum": 0.8},
        "rationale": "Test SGD momentum.", "research_evidence_index": 0}], "summary": "One trial."}, state)
    state = state.with_updates(proposed_modifications=proposals)
    outcome = run_controlled_experiment(model, proposals[0], state=state, data=data, config=_config(data), output_dir=tmp_path / "artifacts")
    assert outcome.error is None and outcome.candidate is not None
    assert outcome.candidate.model.optimizer.momentum == pytest.approx(0.8)


def test_real_fit_changes_weights_and_evaluate_matches_recorded_metric(tmp_path: Path) -> None:
    model, data = _model(), _data()
    state, proposal = _state(model, data)
    tf.keras.utils.set_random_seed(11)
    starting = build_fresh_supported_clone(model).get_weights()
    result = run_controlled_experiment(
        model, proposal, state=state, data=data, config=_config(data, epochs=2),
        output_dir=tmp_path / "artifacts",
    )
    assert result.candidate is not None
    assert any(not np.array_equal(before, after) for before, after in zip(
        starting, result.baseline.model.get_weights()
    ))
    assert int(result.baseline.model.optimizer.iterations.numpy()) > 0
    assert int(result.candidate.model.optimizer.iterations.numpy()) > 0
    independently_measured = result.candidate.model.evaluate(
        data.x_val, data.y_val.astype(np.float32), batch_size=8,
        return_dict=True, verbose=0,
    )
    assert result.candidate.metrics.validation_accuracy == pytest.approx(
        independently_measured["accuracy"], abs=1e-6
    )
    assert result.candidate.metrics.validation_loss == pytest.approx(
        independently_measured["loss"], abs=1e-6
    )


def test_loss_only_compilation_never_fabricates_accuracy(tmp_path: Path) -> None:
    model, data = _model(accuracy=False), _data()
    objective = OptimizationObjective(metric_name="validation_loss", direction="minimize")
    state, proposal = _state(model, data, kind="dropout", objective=objective)
    result = run_controlled_experiment(
        model, proposal, state=state, data=data,
        config=_config(data, objective=objective), output_dir=tmp_path / "artifacts",
    )
    assert result.candidate is not None
    assert result.baseline.metrics.validation_accuracy is None
    assert result.candidate.metrics.validation_accuracy is None
    assert result.baseline.history.training_accuracy is None
    assert result.assessment.objective.metric_name == "validation_loss"


def test_candidate_save_failure_records_failed_attempt_without_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, data = _model(), _data()
    state, proposal = _state(model, data)
    actual_save = training_engine.save_training_artifact

    def fail_candidate(model, metadata, *, output_dir, run_id):
        if run_id.startswith("experiment-"):
            raise TrainingPersistenceError("simulated private save failure")
        return actual_save(model, metadata, output_dir=output_dir, run_id=run_id)

    monkeypatch.setattr(training_engine, "save_training_artifact", fail_candidate)
    result = run_controlled_experiment(
        model, proposal, state=state, data=data, config=_config(data),
        output_dir=tmp_path / "artifacts",
    )
    assert result.candidate is None and result.assessment is None
    assert result.state.current_experiment == 1
    assert result.state.experiment_history == []
    assert len(result.state.failed_experiments) == 1
    assert result.state.failed_experiments[0].experiment_number == 1
    assert "simulated private" not in (result.error or "")
    assert Path(result.baseline.model_ref).is_file()
    assert result.state.baseline_metrics == result.baseline.metrics


def test_baseline_save_failure_does_not_start_or_complete_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, data = _model(), _data()
    state, proposal = _state(model, data)
    original_state = state.model_dump_json()
    monkeypatch.setattr(training_engine, "save_training_artifact", lambda *a, **k: (
        (_ for _ in ()).throw(TrainingPersistenceError("private path"))
    ))
    with pytest.raises(ModelTrainingError) as error:
        run_controlled_experiment(
            model, proposal, state=state, data=data, config=_config(data),
            output_dir=tmp_path / "artifacts",
        )
    assert error.value.code == "save"
    assert "private path" not in str(error.value)
    assert state.model_dump_json() == original_state
    assert state.current_experiment == 0 and not state.experiment_history


def test_budget_and_split_mismatch_fail_before_training(tmp_path: Path) -> None:
    model, data = _model(), _data()
    state, proposal = _state(model, data)
    exhausted = state.with_updates(
        max_experiments=1, current_experiment=1,
        failed_experiments=[FailedExperiment(experiment_number=1, error="prior failure")],
    )
    with pytest.raises(ModelTrainingError, match="budget"):
        run_controlled_experiment(
            model, proposal, state=exhausted, data=data, config=_config(data),
            output_dir=tmp_path / "unused",
        )
    wrong_split = TrainingConfig.model_validate({
        **_config(data).model_dump(mode="python"),
        "validation_split_ref": "unverified",
    })
    with pytest.raises(ModelTrainingError, match="split"):
        run_controlled_experiment(
            model, proposal, state=state, data=data, config=wrong_split,
            output_dir=tmp_path / "unused",
        )
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize("kind", ["l1", "l2"])
def test_regularized_validation_loss_comparison_is_rejected_before_fit(tmp_path: Path, kind: str) -> None:
    model, data = _model(), _data()
    objective = OptimizationObjective(metric_name="validation_loss", direction="minimize")
    state, proposal = _state(model, data, kind=kind, objective=objective)
    with pytest.raises(ModelTrainingError, match="not comparable"):
        run_controlled_experiment(
            model, proposal, state=state, data=data,
            config=_config(data, objective=objective), output_dir=tmp_path / "unused",
        )
    assert not (tmp_path / "unused").exists()


def test_early_stopping_callback_receives_real_epoch_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, data = _model(), _data()
    state, proposal = _state(model, data, kind="early_stopping")
    observed: list[int] = []
    original = tf.keras.callbacks.EarlyStopping.on_epoch_end

    def count_epoch(self, epoch, logs=None):
        observed.append(epoch)
        return original(self, epoch, logs)

    monkeypatch.setattr(tf.keras.callbacks.EarlyStopping, "on_epoch_end", count_epoch)
    result = run_controlled_experiment(
        model, proposal, state=state, data=data, config=_config(data, epochs=2),
        output_dir=tmp_path / "artifacts",
    )
    assert result.candidate is not None
    assert len(observed) == result.candidate.epochs_completed


def test_candidate_fit_failure_is_recorded_after_attempt_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, data = _model(), _data()
    state, proposal = _state(model, data)
    original = training_engine._fit_and_measure
    calls = 0

    def fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise ModelTrainingError("fit", "private underlying training failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(training_engine, "_fit_and_measure", fail_second)
    result = run_controlled_experiment(
        model, proposal, state=state, data=data, config=_config(data),
        output_dir=tmp_path / "artifacts",
    )
    assert calls == 2
    assert result.candidate is None
    assert result.state.current_experiment == 1
    assert result.state.experiment_history == []
    assert len(result.state.failed_experiments) == 1
    assert "private underlying" not in (result.error or "")


def test_interrupted_candidate_resolves_started_attempt_as_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, data = _model(), _data()
    state, proposal = _state(model, data)
    original = training_engine._fit_and_measure
    calls = 0

    def interrupt_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise KeyboardInterrupt()
        return original(*args, **kwargs)

    monkeypatch.setattr(training_engine, "_fit_and_measure", interrupt_second)
    result = run_controlled_experiment(
        model, proposal, state=state, data=data, config=_config(data),
        output_dir=tmp_path / "artifacts",
    )
    assert result.candidate is None and result.assessment is None
    assert result.state.current_experiment == 1
    assert result.state.experiment_history == []
    assert len(result.state.failed_experiments) == 1
    assert "interrupted" in (result.error or "")


@pytest.mark.parametrize("field,value", [
    ("epochs", 0), ("epochs", 21), ("batch_size", True),
    ("batch_size", 257), ("seed", -1), ("initialization", "continue_weights"),
])
def test_training_configuration_rejects_unsafe_values(field: str, value: object) -> None:
    data = _data()
    payload = {**_config(data).model_dump(mode="python"), field: value}
    with pytest.raises(ValidationError):
        TrainingConfig.model_validate(payload)



def test_early_stopping_status_reads_keras_stopped_epoch() -> None:
    from neural_network_doctor.tools.model_training import early_stopping_status

    assert early_stopping_status((), 5) is None
    idle = tf.keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)
    idle.best_epoch, idle.best_weights = 4, ["weights"]  # best epoch was the last of 5
    assert early_stopping_status((idle,), 5)["had_effect"] is False

    stopped = tf.keras.callbacks.EarlyStopping(patience=1)
    stopped.stopped_epoch, stopped.best_epoch = 3, 2  # Keras sets these (0-based)
    status = early_stopping_status((stopped,), 4)
    assert status["triggered"] is True and status["stopped_after_epoch"] == 4
    assert status["had_effect"] is True


def test_restoring_an_earlier_epoch_counts_as_an_effect_without_stopping() -> None:
    """Keras 3 restores best weights at train end even when it never stops (live
    run 944dcd39fdca: patience 2 over 5 epochs restored the epoch-4 peak)."""
    from neural_network_doctor.tools.model_training import early_stopping_status

    callback = tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=True)
    callback.best_epoch, callback.best_weights = 3, ["weights"]
    status = early_stopping_status((callback,), 5)
    assert status["triggered"] is False
    assert status["restored_earlier_weights"] is True and status["had_effect"] is True
    assert status["best_epoch"] == 4
    no_restore = tf.keras.callbacks.EarlyStopping(patience=2, restore_best_weights=False)
    no_restore.best_epoch = 3
    assert early_stopping_status((no_restore,), 5)["had_effect"] is False
