"""One new candidate reuses a verified Task 14 baseline without retraining it."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pytest
import tensorflow as tf

import neural_network_doctor.tools.model_training as training
from neural_network_doctor.agents.modification import validate_modification_report
from neural_network_doctor.graph.state import (
    AttemptedModification, DiagnosisFinding, DoctorState, OptimizationObjective, ResearchEvidence,
)
from neural_network_doctor.tools.model_inspection import inspect_model
from neural_network_doctor.tools.model_training import (
    ModelTrainingError, TrainingConfig, run_continued_experiment,
    run_controlled_experiment, train_baseline,
)
from neural_network_doctor.tools.training_data import prepare_training_data


def _initial(tmp_path: Path):
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(4,)),
        tf.keras.layers.Dense(6, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ], name="continuation_source")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
        loss="binary_crossentropy", metrics=["accuracy"],
    )
    axis = np.linspace(-1, 1, 32, dtype=np.float32)
    features = np.column_stack((axis, axis * axis, np.sin(axis), np.cos(axis))).astype(np.float32)
    data = prepare_training_data(
        features, (axis > 0).astype(np.int64), seed=11,
        dataset_ref="local-continuation-fixture",
    )
    objective = OptimizationObjective(metric_name="validation_accuracy", direction="maximize")
    issue = "Possible optimization issue"
    state = DoctorState(
        model_ref="in-memory-source", architecture_summary=inspect_model(model).architecture_summary,
        dataset_ref=data.dataset_ref, optimization_objective=objective,
        diagnosis_findings=[DiagnosisFinding(issue=issue, evidence="A local test hypothesis.")],
        research_evidence=[
            ResearchEvidence(source="local-1", recommendation=f"For {issue}: Consider testing learning rate."),
            ResearchEvidence(source="local-2", recommendation=f"For {issue}: Consider testing dropout."),
        ],
    )
    _, proposals = validate_modification_report({
        "proposals": [
            {"kind": "learning_rate", "parameters": {"value": 0.003},
             "rationale": "Test one supported optimizer setting.", "research_evidence_index": 0},
            {"kind": "dropout", "parameters": {"rate": 0.2},
             "rationale": "Test one supported regularizer setting.", "research_evidence_index": 1},
        ],
        "summary": "Two controlled tests are proposed.",
    }, state)
    state = state.with_updates(proposed_modifications=proposals)
    config = TrainingConfig(
        epochs=1, batch_size=8, seed=11, dataset_ref=data.dataset_ref,
        validation_split_ref=data.validation_split_ref, objective=objective,
    )
    output_dir = tmp_path / "artifacts"
    first = run_controlled_experiment(
        model, proposals[0], state=state, data=data, config=config,
        output_dir=output_dir,
    )
    assert first.candidate is not None
    return model, data, config, output_dir, first, proposals


def test_real_second_candidate_reuses_saved_baseline_and_preserves_best(tmp_path: Path, monkeypatch):
    model, data, config, output_dir, first, proposals = _initial(tmp_path)
    source_weights = [weight.copy() for weight in model.get_weights()]
    baseline_weights = [weight.copy() for weight in first.baseline.model.get_weights()]
    fit_calls: list[tf.keras.Model] = []
    original = training._fit_and_measure

    def measured(model, *args, **kwargs):
        fit_calls.append(model)
        return original(model, *args, **kwargs)

    monkeypatch.setattr(training, "_fit_and_measure", measured)
    second = run_continued_experiment(
        model, proposals[1], state=first.state, data=data,
        config=config, output_dir=output_dir,
    )
    assert second.error is None and second.candidate is not None
    assert len(fit_calls) == 1 and fit_calls[0] is second.candidate.model
    assert second.state.current_experiment == 2
    assert [item.experiment_number for item in second.state.experiment_history] == [1, 2]
    assert second.state.baseline_metrics == first.state.baseline_metrics
    assert second.state.model_ref == first.baseline.model_ref
    assert second.state.training_history == first.state.training_history
    assert Path(first.baseline.model_ref).is_file()
    assert Path(first.candidate.model_ref).is_file()
    assert Path(second.candidate.model_ref).is_file()
    assert second.state.best_validation_score == max(
        first.baseline.metrics.validation_accuracy,
        first.candidate.metrics.validation_accuracy,
        second.candidate.metrics.validation_accuracy,
    )
    assert second.state.best_model_ref in {
        first.baseline.model_ref, first.candidate.model_ref, second.candidate.model_ref,
    }
    assert all(np.array_equal(a, b) for a, b in zip(source_weights, model.get_weights(), strict=True))
    assert all(np.array_equal(a, b) for a, b in zip(baseline_weights, first.baseline.model.get_weights(), strict=True))
    assert DoctorState.model_validate_json(second.state.model_dump_json()) == second.state


@pytest.mark.parametrize("kind,parameters,expected_optimizer,attribute,expected_value,legacy", [
    ("optimizer", {"name": "RMSprop"}, "RMSprop", None, None, False),
    ("gradient_clipping", {"clipnorm": 1.0}, "Adam", "clipnorm", 1.0, False),
    ("momentum", {"momentum": 0.8}, "SGD", "momentum", 0.8, False),
    ("adam_beta", {"beta_1": 0.8}, "Adam", "beta_1", 0.8, False),
    ("learning_rate", {"value": 0.005}, "Adam", None, None, True),
])
def test_optimizer_configuration_is_reconstructed_for_next_candidate(tmp_path: Path, monkeypatch,
                                                                          kind, parameters, expected_optimizer, attribute, expected_value, legacy):
    source = tf.keras.Sequential([tf.keras.Input(shape=(4,)), tf.keras.layers.Dense(6, activation="relu"),
                                  tf.keras.layers.Dense(1, activation="sigmoid")])
    optimizer = tf.keras.optimizers.SGD(0.01) if kind == "momentum" else tf.keras.optimizers.Adam(0.01)
    source.compile(optimizer=optimizer, loss="binary_crossentropy", metrics=["accuracy"])
    axis = np.linspace(-1, 1, 32, dtype=np.float32)
    x = np.column_stack((axis, axis * axis, np.sin(axis), np.cos(axis))).astype(np.float32)
    data = prepare_training_data(x, (axis > 0).astype(np.int64), seed=11, dataset_ref="optimizer-inheritance")
    objective = OptimizationObjective(metric_name="validation_accuracy", direction="maximize")
    state = DoctorState(dataset_ref=data.dataset_ref, optimization_objective=objective, build_on_best=True,
                        research_evidence=[ResearchEvidence(source="local", recommendation="Test optimizer settings.")])
    config = TrainingConfig(epochs=1, batch_size=8, seed=11, dataset_ref=data.dataset_ref,
                            validation_split_ref=data.validation_split_ref, objective=objective)
    root = tmp_path / "artifacts"
    baseline, state = train_baseline(source, state=state, data=data, config=config, output_dir=root)
    _, proposals = validate_modification_report({"proposals": [
        {"kind": kind, "parameters": parameters, "rationale": "Test an optimizer setting.", "research_evidence_index": 0},
        {"kind": "learning_rate", "parameters": {"value": 0.003}, "rationale": "Test its rate.", "research_evidence_index": 0},
    ], "summary": "Two controlled tests."}, state)
    state = state.with_updates(proposed_modifications=proposals)
    first = run_continued_experiment(source, proposals[0], state=state, data=data, config=config,
                                     output_dir=root, allow_first_attempt=True)
    assert first.candidate is not None and first.error is None
    parent = first.candidate
    if legacy:
        metadata_path = Path(parent.model_ref).with_name("metadata.json")
        metadata = json.loads(metadata_path.read_text())
        metadata["compilation"].pop("optimizer_config")
        metadata_path.write_text(json.dumps(metadata))
    state = first.state.with_updates(
        attempted_modifications=[AttemptedModification(experiment_number=1, proposal=proposals[0],
                                                        status="completed", parent_model_ref=baseline.model_ref)],
        best_architecture_summary=parent.architecture_summary,
        best_learning_rate=parent.compilation.learning_rate,
    )
    real_assess = training.assess_evaluation
    calls = 0
    def select_parent_once(current):
        nonlocal calls
        calls += 1
        if calls == 1:
            return SimpleNamespace(best_referenced=SimpleNamespace(model_ref=parent.model_ref,
                                   score=parent.metrics.validation_accuracy))
        return real_assess(current)
    monkeypatch.setattr(training, "assess_evaluation", select_parent_once)
    second = run_continued_experiment(source, proposals[1], state=state, data=data, config=config, output_dir=root)
    assert second.error is None and second.candidate is not None
    assert type(second.candidate.model.optimizer).__name__ == expected_optimizer
    if attribute:
        assert getattr(second.candidate.model.optimizer, attribute) == pytest.approx(expected_value)
    assert float(second.candidate.model.optimizer.learning_rate.numpy()) == pytest.approx(0.003)


def test_candidate_failure_resolves_only_new_attempt(tmp_path: Path, monkeypatch):
    model, data, config, output_dir, first, proposals = _initial(tmp_path)

    def broken(*args, **kwargs):
        raise ModelTrainingError("fit", "private runtime details")

    monkeypatch.setattr(training, "_fit_and_measure", broken)
    second = run_continued_experiment(
        model, proposals[1], state=first.state, data=data,
        config=config, output_dir=output_dir,
    )
    assert second.candidate is None and second.assessment is None
    assert second.state.current_experiment == 2
    assert [item.experiment_number for item in second.state.experiment_history] == [1]
    assert [item.experiment_number for item in second.state.failed_experiments] == [2]
    assert "private runtime details" not in second.error


def test_unverified_baseline_or_protocol_blocks_before_training(tmp_path: Path, monkeypatch):
    model, data, config, output_dir, first, proposals = _initial(tmp_path)
    monkeypatch.setattr(training, "_fit_and_measure", lambda *a, **k: (
        (_ for _ in ()).throw(AssertionError("must not fit"))
    ))
    missing = first.state.with_updates(model_ref="missing-model.keras")
    with pytest.raises(ModelTrainingError) as error:
        run_continued_experiment(
            model, proposals[1], state=missing, data=data,
            config=config, output_dir=output_dir,
        )
    assert error.value.code == "artifact"
    wrong = TrainingConfig.model_validate({
        **config.model_dump(mode="python"), "batch_size": 16,
    })
    with pytest.raises(ModelTrainingError) as error:
        run_continued_experiment(
            model, proposals[1], state=first.state, data=data,
            config=wrong, output_dir=output_dir,
        )
    assert error.value.code == "protocol"


def test_budget_and_invalid_proposal_block_before_training(tmp_path: Path, monkeypatch):
    model, data, config, output_dir, first, proposals = _initial(tmp_path)
    monkeypatch.setattr(training, "_fit_and_measure", lambda *a, **k: (
        (_ for _ in ()).throw(AssertionError("must not fit"))
    ))
    exhausted = first.state.with_updates(max_experiments=1)
    with pytest.raises(ModelTrainingError) as error:
        run_continued_experiment(
            model, proposals[1], state=exhausted, data=data,
            config=config, output_dir=output_dir,
        )
    assert error.value.code == "budget"
    invalid = proposals[1].model_copy(update={"parameters": {"rate": 0.99}})
    invalid_state = first.state.with_updates(proposed_modifications=[proposals[0], invalid])
    with pytest.raises(ModelTrainingError) as error:
        run_continued_experiment(
            model, invalid, state=invalid_state, data=data,
            config=config, output_dir=output_dir,
        )
    assert error.value.code == "modification"
