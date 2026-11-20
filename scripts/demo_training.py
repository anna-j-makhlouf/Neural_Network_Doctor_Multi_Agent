"""Train and compare real Keras models on local scikit-learn digits data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.datasets import load_digits

from neural_network_doctor.agents.modification import validate_modification_report
from neural_network_doctor.graph.state import (
    DiagnosisFinding,
    DoctorState,
    OptimizationObjective,
    ResearchEvidence,
)
from neural_network_doctor.tools.model_inspection import inspect_model
from neural_network_doctor.tools.model_training import TrainingConfig, run_controlled_experiment
from neural_network_doctor.tools.training_data import prepare_training_data


SEED = 42
OUTPUT_DIR = Path("artifacts/task14_demo")


def source_model() -> tf.keras.Sequential:
    """Create the small source architecture without training it."""
    tf.keras.utils.set_random_seed(SEED)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(64,), dtype="float32"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ], name="digits_source_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def validated_state(
    model: tf.keras.Sequential, objective: OptimizationObjective, dataset_ref: str,
) -> DoctorState:
    """Use the existing Modification Agent validator for a local proposal."""
    state = DoctorState(
        model_ref="in-memory-digits-source",
        architecture_summary=inspect_model(model).architecture_summary,
        dataset_ref=dataset_ref,
        optimization_objective=objective,
        diagnosis_findings=[DiagnosisFinding(
            issue="Possible optimization issue",
            evidence="This is a manually supplied demo hypothesis, not a measured diagnosis.",
            certainty="suspected",
        )],
        research_evidence=[ResearchEvidence(
            source="manual_demo | Synthetic supplied evidence | local example",
            recommendation=(
                "For Possible optimization issue: Consider testing a different learning rate. "
                "Supporting excerpt: Manually supplied demonstration text. "
                "Rationale: This is a local fixture, not a retrieved citation."
            ),
        )],
    )
    report, proposals = validate_modification_report({
        "proposals": [{
            "kind": "learning_rate",
            "parameters": {"value": 0.003},
            "rationale": "Test a supported optimizer setting under a controlled protocol.",
            "research_evidence_index": 0,
        }],
        "summary": "A controlled learning rate experiment is proposed; the outcome is unknown.",
    }, state)
    if len(proposals) != 1:
        raise AssertionError("The local proposal was not validated")
    return state.with_updates(
        proposed_modifications=proposals,
        modification_summary=report.summary,
    )


def main() -> int:
    print("Task 14: real offline Keras training and evaluation")
    print("Dataset: scikit-learn digits (bundled locally; no download)")
    print("The research recommendation is a manually supplied demonstration fixture.")
    print("Fixed division by 16 scales pixel values; no statistic is fitted on validation data.")
    digits = load_digits()
    features = (digits.data.astype("float32") / 16.0)
    labels = digits.target.astype("int64")
    data = prepare_training_data(
        features, labels,
        seed=SEED,
        validation_fraction=0.2,
        dataset_ref="sklearn-digits-v1",
    )
    objective = OptimizationObjective(metric_name="validation_accuracy", direction="maximize")
    original = source_model()
    original_config = original.get_config()
    original_weights = [weight.copy() for weight in original.get_weights()]
    original_optimizer = original.optimizer
    state = validated_state(original, objective, data.dataset_ref)
    proposal = state.proposed_modifications[0]
    config = TrainingConfig(
        epochs=5,
        batch_size=32,
        seed=SEED,
        dataset_ref=data.dataset_ref,
        validation_split_ref=data.validation_split_ref,
        objective=objective,
        initialization="from_scratch",
        shuffle=False,
        deterministic=False,
    )
    outcome = run_controlled_experiment(
        original, proposal,
        state=state,
        data=data,
        config=config,
        output_dir=OUTPUT_DIR,
    )
    if outcome.error is not None or outcome.baseline is None or outcome.candidate is None:
        print(f"Training demo failed: {outcome.error or 'incomplete measured result'}")
        return 1
    if outcome.assessment is None or len(outcome.assessment.comparisons) != 1:
        print("Training demo failed: measured results could not be compared.")
        return 1

    baseline = outcome.baseline
    candidate = outcome.candidate
    comparison = outcome.assessment.comparisons[0]
    baseline_accuracy = baseline.metrics.validation_accuracy
    candidate_accuracy = candidate.metrics.validation_accuracy
    if (
        baseline_accuracy is None or candidate_accuracy is None
        or baseline.metrics.validation_loss is None
        or candidate.metrics.validation_loss is None
    ):
        print("Training demo failed: required validation metrics were not measured.")
        return 1
    baseline_path = Path(baseline.model_ref)
    candidate_path = Path(candidate.model_ref)
    if not all(
        path.is_file() and path.with_name("metadata.json").is_file()
        for path in (baseline_path, candidate_path)
    ):
        print("Training demo failed: model or metadata artifact is missing.")
        return 1

    print(f"Objective: {objective.direction} {objective.metric_name}")
    print(f"Split: {len(data.x_train)} training, {len(data.x_val)} validation examples")
    print(f"Dataset fingerprint: {data.data_fingerprint}")
    print(f"Protocol: {outcome.state.experiment_protocol}")
    print(f"Random seed: {SEED}; maximum epochs per model: {config.epochs}")
    print("\nBASELINE")
    print(f"  Actual epochs: {baseline.epochs_completed}")
    print(f"  Measured validation accuracy: {baseline_accuracy:.6f}")
    print(f"  Measured validation loss: {baseline.metrics.validation_loss:.6f}")
    print(f"  Saved model: {baseline.model_ref}")
    print(f"  Saved metadata: {baseline_path.with_name('metadata.json')}")
    print("\nCANDIDATE")
    print(f"  Modification: {proposal.kind} {proposal.parameters}")
    print(f"  Actual epochs: {candidate.epochs_completed}")
    print(f"  Measured validation accuracy: {candidate_accuracy:.6f}")
    print(f"  Measured validation loss: {candidate.metrics.validation_loss:.6f}")
    print(f"  Saved model: {candidate.model_ref}")
    print(f"  Saved metadata: {candidate_path.with_name('metadata.json')}")
    print("\nCOMPARISON")
    print(f"  Measured validation accuracy difference: {comparison.difference_from_baseline:+}")
    print(f"  Outcome: {comparison.outcome}")
    print(f"  Completed experiment records: {len(outcome.state.experiment_history)}")
    print(f"  Started attempts: {outcome.state.current_experiment}")
    unchanged = (
        original.get_config() == original_config
        and original.optimizer is original_optimizer
        and len(original.get_weights()) == len(original_weights)
        and all(np.array_equal(before, after)
                for before, after in zip(original_weights, original.get_weights()))
    )
    print(f"Original source model unchanged: {unchanged}")
    if (
        not unchanged
        or len(outcome.state.experiment_history) != 1
        or outcome.state.experiment_history[0].model_ref != candidate.model_ref
        or outcome.state.model_ref != baseline.model_ref
        or outcome.state.baseline_metrics != baseline.metrics
        or outcome.state.baseline_protocol != outcome.state.experiment_protocol
    ):
        return 1
    print("Models trained and evaluated using real Keras. No Gemini API calls were made.")
    print("One small validation comparison does not establish general superiority.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
