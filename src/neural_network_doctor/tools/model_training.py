"""Bounded, measured Keras baseline and candidate experiments.

The source model is a template: this module rebuilds a fresh baseline, creates
one Task 13 candidate from the same starting point, then fits and evaluates
both on one verified split. The separate continuation entrypoint verifies that
saved baseline and trains one new candidate from a fresh source template. It
does not choose modifications or call an LLM.
"""

from __future__ import annotations

import time
import uuid
import json
import math
import zipfile
from dataclasses import dataclass
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import tensorflow as tf
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, ValidationError

from neural_network_doctor.agents.evaluation import (
    EvaluationAssessment, EvaluationEvidenceError, assess_evaluation,
)
from neural_network_doctor.agents.modification import EarlyStoppingParameters, validate_modification_report
from neural_network_doctor.graph.experiments import blocking_errors, record_failed_experiment, start_experiment
from neural_network_doctor.graph.experiments import record_completed_experiment
from neural_network_doctor.graph.state import (
    DoctorState, ExperimentProtocol, ExperimentResult, ModificationProposal,
    NonEmptyStr, OptimizationObjective,
)
from neural_network_doctor.tools.model_inspection import inspect_model
from neural_network_doctor.tools.model_modification import (
    CompilationSettings, CompilationSpec, MAX_MODEL_PARAMETERS, _OPTIMIZERS, _primitive_config,
    ModelModificationError, ModelModificationResult,
    apply_model_modification, build_fresh_supported_clone,
)
from neural_network_doctor.tools.training_data import (
    PreparedTrainingData, verify_prepared_training_data,
)
from neural_network_doctor.tools.training_persistence import (
    MAX_METADATA_BYTES, TrainingPersistenceError, save_training_artifact,
)
from neural_network_doctor.utils.metrics import (
    MetricHistory, StandardMetrics, normalize_keras_evaluation, normalize_keras_history,
)


class ModelTrainingError(ValueError):
    """Safe failure reason for preparation, baseline, or a training run."""

    def __init__(self, code: str, safe_reason: str) -> None:
        self.code = code
        self.safe_reason = safe_reason
        super().__init__(safe_reason)


class TrainingConfig(BaseModel):
    """One controlled, small local comparison; only from-scratch is supported."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    epochs: StrictInt = Field(ge=1, le=20)
    batch_size: StrictInt = Field(ge=1, le=256)
    seed: StrictInt = Field(ge=0, le=2**31 - 1)
    dataset_ref: NonEmptyStr
    validation_split_ref: NonEmptyStr
    objective: OptimizationObjective
    initialization: Literal["from_scratch"] = "from_scratch"
    shuffle: StrictBool = False
    deterministic: StrictBool = False


@dataclass(frozen=True)
class TrainingRun:
    model: tf.keras.Sequential
    history: MetricHistory
    metrics: StandardMetrics
    epochs_completed: int
    max_epochs: int
    dataset_ref: str
    validation_split_ref: str
    data_fingerprint: str
    seed: int
    initialization: Literal["from_scratch"]
    architecture_summary: str
    parameter_count: int
    compilation: CompilationSettings
    batch_size: int
    shuffle: bool
    deterministic: bool
    elapsed_seconds: float
    model_ref: str
    # None when no EarlyStopping callback ran; otherwise whether it actually
    # stopped training early (a callback that never fires tests nothing).
    early_stopping: dict[str, object] | None = None


def early_stopping_status(
    callbacks: tuple[tf.keras.callbacks.Callback, ...], epochs_completed: int,
) -> dict[str, object] | None:
    """Read Keras's own record of what EarlyStopping did during fit.

    Keras 3 changes the result in two ways: it stops training early
    (``stopped_epoch > 0``), and with ``restore_best_weights`` it restores the
    best epoch's weights at the end of training *even if it never stopped*.
    ``had_effect`` is False only when neither happened, i.e. the trained model
    is identical to training without the callback.
    """
    stopping = next((item for item in callbacks if isinstance(item, tf.keras.callbacks.EarlyStopping)), None)
    if stopping is None:
        return None
    stopped = int(getattr(stopping, "stopped_epoch", 0) or 0)
    best_epoch = getattr(stopping, "best_epoch", None)
    restored_earlier = bool(
        stopping.restore_best_weights and getattr(stopping, "best_weights", None) is not None
        and isinstance(best_epoch, int) and best_epoch < epochs_completed - 1
    )
    return {
        "triggered": stopped > 0,
        "stopped_after_epoch": stopped + 1 if stopped > 0 else None,
        "best_epoch": best_epoch + 1 if isinstance(best_epoch, int) else None,
        "restored_earlier_weights": restored_earlier,
        "had_effect": stopped > 0 or restored_earlier,
    }


@dataclass(frozen=True)
class TrainingExperimentOutcome:
    baseline: TrainingRun
    candidate: TrainingRun | None
    state: DoctorState
    assessment: EvaluationAssessment | None
    error: str | None


@dataclass(frozen=True)
class ContinuedTrainingOutcome:
    """One subsequent candidate; the measured baseline remains in DoctorState."""

    candidate: TrainingRun | None
    state: DoctorState
    assessment: EvaluationAssessment | None
    error: str | None


MAX_PRIOR_MODEL_BYTES = 128_000_000


def _protocol(config: TrainingConfig, data: PreparedTrainingData) -> ExperimentProtocol:
    return ExperimentProtocol(
        dataset_ref=config.dataset_ref,
        validation_split_ref=config.validation_split_ref,
        optimization_objective=config.objective,
        training_epochs=config.epochs,
        random_seed=config.seed,
        initialization=config.initialization,
        batch_size=config.batch_size,
        shuffle=config.shuffle,
        deterministic_execution=config.deterministic,
        data_fingerprint=data.data_fingerprint,
    )


def _seed(seed: int, deterministic: bool) -> None:
    try:
        tf.keras.utils.set_random_seed(seed)
        if deterministic:
            tf.config.experimental.enable_op_determinism()
    except Exception:
        raise ModelTrainingError("seed", "TensorFlow random-seed setup failed.") from None


def _verify_data(data: PreparedTrainingData, config: TrainingConfig) -> None:
    if type(data) is not PreparedTrainingData:
        raise ModelTrainingError("data", "A prepared, verified dataset is required.")
    try:
        verify_prepared_training_data(data)
    except Exception:
        raise ModelTrainingError("data", "Prepared dataset failed integrity validation.") from None
    if (
        config.dataset_ref != data.dataset_ref
        or config.validation_split_ref != data.validation_split_ref
        or config.seed != data.seed
    ):
        raise ModelTrainingError("split", "Training configuration does not match the verified dataset split.")
    if len(data.x_train) < 2 or len(data.x_val) < 1:
        raise ModelTrainingError("data", "Both training and validation splits are required.")


def _labels_for_loss(
    data: PreparedTrainingData, loss: str, output_units: int,
) -> tuple[np.ndarray, np.ndarray]:
    if loss == "binary_crossentropy":
        if data.class_count != 2 or output_units != 1:
            raise ModelTrainingError("labels", "Binary loss requires two classes and one output unit.")
        return data.y_train.astype(np.float32), data.y_val.astype(np.float32)
    if data.class_count != output_units or output_units < 2:
        raise ModelTrainingError("labels", "Class count does not match the model output dimension.")
    if loss == "sparse_categorical_crossentropy":
        return data.y_train, data.y_val
    if loss == "categorical_crossentropy":
        eye = np.eye(data.class_count, dtype=np.float32)
        return eye[data.y_train], eye[data.y_val]
    raise ModelTrainingError("loss", "Unsupported classification loss.")


def _settings(model: tf.keras.Sequential, source: Literal["original_model", "explicit_specification"]) -> CompilationSettings:
    config = model.get_compile_config()
    metrics = config.get("metrics") or []
    return CompilationSettings(
        optimizer=type(model.optimizer).__name__, loss=config["loss"],
        metrics=tuple(metrics), learning_rate=float(model.optimizer.learning_rate.numpy()),
        source=source,
    )


def _recorded_metrics(
    raw_history: object, raw_evaluation: object, objective: OptimizationObjective,
) -> tuple[MetricHistory, StandardMetrics, int]:
    try:
        history = normalize_keras_history(raw_history)
        validation = normalize_keras_evaluation(raw_evaluation)
        if history.training_loss is None or history.validation_loss is None:
            raise ValueError("Training and validation loss were not measured")
        count = len(history.training_loss)
        metrics = StandardMetrics.model_validate({
            **validation.model_dump(mode="python", exclude_none=True),
            "training_loss": history.training_loss[-1],
            "training_accuracy": (
                history.training_accuracy[-1] if history.training_accuracy is not None else None
            ),
        })
        if getattr(metrics, objective.metric_name) is None:
            raise ValueError("The selected objective metric was not measured")
        return history, metrics, count
    except (ValidationError, TypeError, ValueError, IndexError):
        raise ModelTrainingError("metrics", "Keras did not provide valid measured metrics or history.") from None


def _fit_and_measure(
    model: tf.keras.Sequential, data: PreparedTrainingData,
    config: TrainingConfig, *, callbacks: tuple[tf.keras.callbacks.Callback, ...],
) -> tuple[MetricHistory, StandardMetrics, int, float]:
    if not model.built or not model.compiled or model.count_params() > MAX_MODEL_PARAMETERS:
        raise ModelTrainingError("model", "Model is unbuilt, uncompiled, or exceeds the parameter limit.")
    if model.input_shape != (None, data.x_train.shape[1]):
        raise ModelTrainingError("shape", "Model input dimension differs from the verified dataset.")
    if len(callbacks) > 1 or any(type(item) is not tf.keras.callbacks.EarlyStopping for item in callbacks):
        raise ModelTrainingError("callbacks", "Only one validated EarlyStopping callback is supported.")
    y_train, y_val = _labels_for_loss(data, model.get_compile_config()["loss"], model.output_shape[-1])
    if int(model.optimizer.iterations.numpy()) != 0:
        raise ModelTrainingError("optimizer", "Training requires a fresh optimizer state.")
    _verify_data(data, config)
    _seed(config.seed, config.deterministic)
    started = time.perf_counter()
    try:
        fitted = model.fit(
            data.x_train, y_train,
            validation_data=(data.x_val, y_val),
            epochs=config.epochs, batch_size=config.batch_size,
            shuffle=config.shuffle, callbacks=[tf.keras.callbacks.TerminateOnNaN(), *callbacks],
            verbose=0,
        )
        raw_evaluation = model.evaluate(
            data.x_val, y_val, batch_size=config.batch_size,
            return_dict=True, verbose=0,
        )
    except (KeyboardInterrupt, SystemExit):
        raise
    except Exception:
        raise ModelTrainingError("fit", "Keras training or validation evaluation failed.") from None
    elapsed = time.perf_counter() - started
    history, metrics, count = _recorded_metrics(fitted, raw_evaluation, config.objective)
    if not 1 <= count <= config.epochs:
        raise ModelTrainingError("epochs", "Keras reported an invalid completed-epoch count.")
    return history, metrics, count, elapsed


def _metadata(
    role: Literal["baseline", "candidate"], model: tf.keras.Sequential,
    history: MetricHistory, metrics: StandardMetrics, epochs_completed: int,
    elapsed_seconds: float, data: PreparedTrainingData, config: TrainingConfig,
    compilation: CompilationSettings, modification: ModelModificationResult | None,
) -> dict[str, object]:
    inspection = inspect_model(model)
    return {
        "role": role,
        "dataset_ref": data.dataset_ref,
        "data_fingerprint": data.data_fingerprint,
        "validation_split_ref": data.validation_split_ref,
        "train_samples": len(data.x_train),
        "validation_samples": len(data.x_val),
        "objective": config.objective.model_dump(mode="json"),
        "seed": config.seed,
        "max_epochs": config.epochs,
        "epochs_completed": epochs_completed,
        "batch_size": config.batch_size,
        "shuffle": config.shuffle,
        "deterministic": config.deterministic,
        "initialization": config.initialization,
        "architecture_summary": inspection.architecture_summary,
        "parameter_count": inspection.total_parameters,
        "compilation": {
            "optimizer": compilation.optimizer, "loss": compilation.loss,
            "metrics": list(compilation.metrics),
            "learning_rate": compilation.learning_rate, "source": compilation.source,
            "optimizer_config": model.optimizer.get_config(),
        },
        "modification": (
            {"kind": modification.kind, "parameters": modification.parameters,
             "weight_policy": modification.weight_policy,
             "change_description": modification.change_description}
            if modification else None
        ),
        "validation_metrics": metrics.model_dump(mode="json", exclude_none=True),
        "training_history": history.model_dump(mode="json", exclude_none=True),
        "elapsed_seconds": elapsed_seconds,
        "tensorflow_version": tf.__version__,
        "keras_version": tf.keras.__version__,
    }


def _save_run(
    model: tf.keras.Sequential, history: MetricHistory, metrics: StandardMetrics,
    count: int, elapsed: float, data: PreparedTrainingData, config: TrainingConfig,
    output_dir: Path, run_id: str, role: Literal["baseline", "candidate"],
    compilation: CompilationSettings, modification: ModelModificationResult | None,
    *, parent_model_ref: str | None = None,
    active_early_stopping: dict[str, object] | None = None,
    early_stopping: dict[str, object] | None = None,
) -> TrainingRun:
    inspection = inspect_model(model)
    metadata = _metadata(
        role, model, history, metrics, count, elapsed, data, config, compilation, modification,
    )
    if early_stopping is not None:
        metadata["early_stopping_status"] = early_stopping
    if parent_model_ref is not None:
        metadata["parent_model_ref"] = parent_model_ref
        metadata["trained_weights_reused"] = False
        metadata["active_early_stopping"] = active_early_stopping
    try:
        model_ref = save_training_artifact(model, metadata, output_dir=output_dir, run_id=run_id)
    except TrainingPersistenceError:
        raise ModelTrainingError("save", "A trained model artifact could not be saved and verified.") from None
    return TrainingRun(
        model=model, history=history, metrics=metrics, epochs_completed=count,
        max_epochs=config.epochs, dataset_ref=data.dataset_ref,
        validation_split_ref=data.validation_split_ref,
        data_fingerprint=data.data_fingerprint, seed=config.seed,
        initialization=config.initialization,
        architecture_summary=inspection.architecture_summary,
        parameter_count=inspection.total_parameters, compilation=compilation,
        batch_size=config.batch_size, shuffle=config.shuffle,
        deterministic=config.deterministic, elapsed_seconds=elapsed, model_ref=model_ref,
        early_stopping=early_stopping,
    )


def train_baseline(
    source_model: tf.keras.Model, *, state: DoctorState, data: PreparedTrainingData,
    config: TrainingConfig, output_dir: Path,
    on_event: Callable[[str], None] | None = None,
) -> tuple[TrainingRun, DoctorState]:
    """Train and save a fresh baseline once, before agent diagnosis."""
    if (state.current_experiment or state.baseline_metrics is not None
            or state.experiment_history or state.failed_experiments
            or state.best_model_ref is not None or state.best_validation_score is not None
            or state.baseline_protocol is not None or state.experiment_protocol is not None):
        raise ModelTrainingError("state", "Baseline preparation requires a fresh state.")
    _verify_data(data, config)
    if state.dataset_ref not in (None, data.dataset_ref) or state.optimization_objective not in (None, config.objective):
        raise ModelTrainingError("state", "Baseline configuration does not match the supplied state.")
    try:
        _seed(config.seed, config.deterministic)
        model = build_fresh_supported_clone(source_model)
        if model.count_params() > MAX_MODEL_PARAMETERS:
            raise ModelModificationError("Baseline exceeds the parameter limit.")
        if config.objective.metric_name == "validation_accuracy" and not model.get_compile_config().get("metrics"):
            raise ModelModificationError("Accuracy objective requires measured accuracy.")
        _labels_for_loss(data, model.get_compile_config()["loss"], model.output_shape[-1])
        compilation = _settings(model, "original_model")
        if on_event:
            on_event("baseline training: started")
        history, metrics, count, elapsed = _fit_and_measure(model, data, config, callbacks=())
        baseline = _save_run(
            model, history, metrics, count, elapsed, data, config, output_dir,
            f"baseline-{uuid.uuid4().hex[:12]}", "baseline", compilation, None,
        )
        if on_event:
            on_event("baseline training: measured and saved")
    except ModelTrainingError:
        raise
    except Exception:
        raise ModelTrainingError("baseline", "Baseline training or recording failed.") from None
    protocol = _protocol(config, data)
    score = getattr(metrics, config.objective.metric_name)
    if score is None:
        raise ModelTrainingError("baseline", "Baseline objective metric was not measured.")
    return baseline, state.with_updates(
        dataset_ref=data.dataset_ref, model_ref=baseline.model_ref,
        architecture_summary=baseline.architecture_summary, training_history=history,
        evaluation_metrics=metrics, optimization_objective=config.objective,
        baseline_metrics=metrics, baseline_learning_rate=compilation.learning_rate,
        baseline_optimizer=compilation.optimizer, baseline_optimizer_config=baseline.model.optimizer.get_config(),
        best_architecture_summary=baseline.architecture_summary,
        best_learning_rate=compilation.learning_rate,
        best_optimizer=compilation.optimizer, best_optimizer_config=baseline.model.optimizer.get_config(),
        baseline_protocol=protocol, experiment_protocol=protocol,
        best_model_ref=baseline.model_ref, best_validation_score=score, stage="training",
    )


def run_controlled_experiment(
    source_model: tf.keras.Model,
    proposal: ModificationProposal,
    *,
    state: DoctorState,
    data: PreparedTrainingData,
    config: TrainingConfig,
    output_dir: Path,
    compilation_spec: CompilationSpec | None = None,
    on_event: Callable[[str], None] | None = None,
) -> TrainingExperimentOutcome:
    """Train one fresh baseline and one validated candidate on the same split.

    Baseline failure raises before an attempt is started. A candidate failure
    after the attempt starts returns a state with one FailedExperiment and no
    completed result. The source model is never trained or modified.
    """
    if type(state) is not DoctorState or type(config) is not TrainingConfig:
        raise ModelTrainingError("config", "Validated state and training configuration are required.")
    try:
        state = DoctorState.model_validate_json(state.model_dump_json(warnings="error"))
    except Exception:
        raise ModelTrainingError("state", "Experiment state failed validation.") from None
    if state.current_experiment >= state.max_experiments:
        raise ModelTrainingError("budget", "The experiment attempt budget is exhausted.")
    if (
        state.current_experiment or state.baseline_metrics is not None
        or state.experiment_history or state.best_model_ref is not None
        or state.best_validation_score is not None
    ):
        raise ModelTrainingError("protocol", "This initial engine requires a fresh baseline and one new candidate attempt.")
    _verify_data(data, config)
    if state.dataset_ref is not None and state.dataset_ref != data.dataset_ref:
        raise ModelTrainingError("data", "State dataset reference differs from the verified data.")
    if state.optimization_objective is not None and state.optimization_objective != config.objective:
        raise ModelTrainingError("objective", "State objective differs from the training objective.")
    if proposal.kind in ("l1", "l2") and config.objective.metric_name == "validation_loss":
        raise ModelTrainingError("comparison", f"{proposal.kind.upper()} total validation loss is not comparable with the baseline.")
    protocol = _protocol(config, data)
    if state.experiment_protocol is not None:
        try:
            state.experiment_protocol.assert_compatible(protocol)
        except ValueError:
            raise ModelTrainingError("protocol", "Configured experiment protocol is incompatible.") from None
    if state.baseline_protocol is not None:
        raise ModelTrainingError("protocol", "A preexisting baseline protocol cannot be replaced in this initial engine.")
    try:
        _seed(config.seed, config.deterministic)
        baseline_model = build_fresh_supported_clone(
            source_model, compilation_spec=compilation_spec,
        )
        if baseline_model.count_params() > MAX_MODEL_PARAMETERS:
            raise ModelModificationError("Baseline exceeds the parameter limit.")
        if config.objective.metric_name == "validation_accuracy" and not (
            baseline_model.get_compile_config().get("metrics") or []
        ):
            raise ModelModificationError("Accuracy objective requires a measured accuracy metric.")
        _seed(config.seed, config.deterministic)
        candidate_modification = apply_model_modification(
            baseline_model, proposal, state=state, compilation_spec=None,
        )
    except (ModelModificationError, ModelTrainingError):
        raise ModelTrainingError("modification", "The source model or proposed candidate is unsupported.") from None
    if candidate_modification.weight_policy not in (
        "copied_compatible_weights", "fresh_initialization"
    ) or candidate_modification.model is baseline_model:
        raise ModelTrainingError("initialization", "Candidate initialization policy is unsupported.")
    if proposal.kind in ("layer_width", "initializer") and candidate_modification.weight_policy != "fresh_initialization":
        raise ModelTrainingError("initialization", "A width change requires fresh initialization.")
    if proposal.kind not in ("layer_width", "initializer") and candidate_modification.weight_policy != "copied_compatible_weights":
        raise ModelTrainingError("initialization", "Compatible candidate weights were not copied from the fresh baseline.")
    if any(
        not np.array_equal(left, right)
        for left, right in zip(baseline_model.get_weights(), candidate_modification.model.get_weights())
    ) and candidate_modification.weight_policy == "copied_compatible_weights":
        raise ModelTrainingError("initialization", "Candidate initial weights differ from the fresh baseline.")
    _labels_for_loss(data, candidate_modification.compilation.loss, candidate_modification.model.output_shape[-1])
    _labels_for_loss(data, baseline_model.get_compile_config()["loss"], baseline_model.output_shape[-1])
    baseline_compilation = _settings(
        baseline_model, "explicit_specification" if compilation_spec is not None else "original_model"
    )
    uid = uuid.uuid4().hex[:12]
    try:
        if on_event:
            on_event("baseline training: started")
        base_history, base_metrics, base_count, base_elapsed = _fit_and_measure(
            baseline_model, data, config, callbacks=(),
        )
        baseline = _save_run(
            baseline_model, base_history, base_metrics, base_count, base_elapsed,
            data, config, output_dir, f"baseline-{uid}", "baseline", baseline_compilation, None,
        )
        if on_event:
            on_event("baseline training: measured and saved")
    except ModelTrainingError:
        raise
    except KeyboardInterrupt:
        raise ModelTrainingError("interrupted", "Baseline training was interrupted.") from None
    except SystemExit:
        raise
    except Exception:
        raise ModelTrainingError("baseline", "Baseline training or recording failed.") from None
    baseline_state = state.with_updates(
        dataset_ref=data.dataset_ref,
        model_ref=baseline.model_ref,
        architecture_summary=baseline.architecture_summary,
        training_history=baseline.history,
        evaluation_metrics=baseline.metrics,
        optimization_objective=config.objective,
        baseline_metrics=baseline.metrics,
        baseline_learning_rate=baseline.compilation.learning_rate,
        baseline_optimizer=baseline.compilation.optimizer,
        baseline_optimizer_config=baseline.model.optimizer.get_config(),
        baseline_protocol=protocol,
        experiment_protocol=protocol,
        stage="training",
    )
    try:
        started = baseline_state.with_updates(**start_experiment(baseline_state))
    except ValueError:
        raise ModelTrainingError("budget", "A candidate attempt could not be started.") from None
    try:
        _verify_data(data, config)
        candidate_model = candidate_modification.model
        if on_event:
            on_event("candidate training: started")
        cand_history, cand_metrics, cand_count, cand_elapsed = _fit_and_measure(
            candidate_model, data, config, callbacks=candidate_modification.callbacks,
        )
        candidate = _save_run(
            candidate_model, cand_history, cand_metrics, cand_count, cand_elapsed,
            data, config, output_dir, f"experiment-001-{uid}", "candidate",
            candidate_modification.compilation, candidate_modification,
            early_stopping=early_stopping_status(candidate_modification.callbacks, cand_count),
        )
        if on_event:
            on_event("candidate training: measured and saved")
        result = ExperimentResult(
            experiment_number=started.current_experiment,
            validation_metrics=candidate.metrics,
            model_ref=candidate.model_ref,
            protocol=protocol,
            epochs_completed=candidate.epochs_completed,
            early_stopping_had_effect=(
                bool(candidate.early_stopping["had_effect"]) if candidate.early_stopping is not None else None
            ),
        )
        final_state = started.with_updates(
            experiment_history=[*started.experiment_history, result],
            stage="evaluation",
        )
        assessment = assess_evaluation(final_state)
        return TrainingExperimentOutcome(
            baseline=baseline, candidate=candidate, state=final_state,
            assessment=assessment, error=None,
        )
    except KeyboardInterrupt:
        safe = "Candidate training was interrupted."
        failed = started.with_updates(**record_failed_experiment(started, safe))
        return TrainingExperimentOutcome(
            baseline=baseline, candidate=None, state=failed,
            assessment=None, error=safe,
        )
    except SystemExit:
        raise
    except Exception:
        safe = "Candidate training, measurement, or persistence failed."
        failed = started.with_updates(**record_failed_experiment(started, safe))
        return TrainingExperimentOutcome(
            baseline=baseline, candidate=None, state=failed,
            assessment=None, error=safe,
        )


def _verified_saved_run(
    model_ref: str | None, metrics: StandardMetrics, *, role: str,
    data: PreparedTrainingData, config: TrainingConfig, output_dir: Path,
) -> dict[str, object]:
    """Check a prior Task 14 artifact before it can affect another comparison."""
    try:
        if not model_ref or not isinstance(output_dir, Path):
            raise ValueError("missing artifact")
        path = Path(model_ref)
        root = output_dir.resolve(strict=True)
        metadata_path = path.with_name("metadata.json")
        if (
            not path.is_absolute() or path.name != "model.keras"
            or path.parent.parent.resolve(strict=True) != root
            or path.is_symlink() or path.parent.is_symlink() or metadata_path.is_symlink()
            or not path.is_file() or not 0 < path.stat().st_size <= MAX_PRIOR_MODEL_BYTES
            or not metadata_path.is_file()
            or not 0 < metadata_path.stat().st_size <= MAX_METADATA_BYTES
        ):
            raise ValueError("invalid artifact")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or any((
            metadata.get("role") != role,
            metadata.get("model_ref") != model_ref,
            metadata.get("dataset_ref") != data.dataset_ref,
            metadata.get("validation_split_ref") != data.validation_split_ref,
            metadata.get("data_fingerprint") != data.data_fingerprint,
            metadata.get("objective") != config.objective.model_dump(mode="json"),
            metadata.get("seed") != config.seed,
            metadata.get("max_epochs") != config.epochs,
            metadata.get("batch_size") != config.batch_size,
            metadata.get("shuffle") != config.shuffle,
            metadata.get("deterministic") != config.deterministic,
            metadata.get("initialization") != config.initialization,
            metadata.get("validation_metrics") != metrics.model_dump(mode="json", exclude_none=True),
        )):
            raise ValueError("metadata mismatch")
        reloaded = tf.keras.models.load_model(path, compile=False, safe_mode=True)
        inspected = inspect_model(reloaded)
        if (
            metadata.get("architecture_summary") != inspected.architecture_summary
            or metadata.get("parameter_count") != inspected.total_parameters
        ):
            raise ValueError("model mismatch")
        return metadata
    except Exception:
        raise ModelTrainingError(
            "artifact", "Prior measured model artifact or metadata could not be verified."
        ) from None


def _verified_active_stopping(state: DoctorState, model_ref: str) -> dict[str, object] | None:
    """Derive callback lineage from recorded attempts, not an untrusted path."""
    results = {item.model_ref: item.experiment_number for item in state.experiment_history if item.model_ref}
    attempts = {item.experiment_number: item for item in state.attempted_modifications}
    visited: set[str] = set()
    current = model_ref
    while current != state.model_ref:
        if current in visited or len(visited) >= 3:
            raise ValueError("Invalid candidate ancestry")
        visited.add(current)
        attempt = attempts[results[current]]
        if attempt.status != "completed" or not attempt.parent_model_ref:
            raise ValueError("Candidate ancestry is incomplete")
        if attempt.proposal.kind == "early_stopping":
            return EarlyStoppingParameters.model_validate(attempt.proposal.parameters).model_dump(mode="python")
        current = attempt.parent_model_ref
    return None


def run_continued_experiment(
    source_model: tf.keras.Model,
    proposal: ModificationProposal,
    *,
    state: DoctorState,
    data: PreparedTrainingData,
    config: TrainingConfig,
    output_dir: Path,
    compilation_spec: CompilationSpec | None = None,
    on_event: Callable[[str], None] | None = None,
    allow_first_attempt: bool = False,
) -> ContinuedTrainingOutcome:
    """Train one fresh candidate against a persisted, already measured baseline.

    This is a separate authorized continuation path. It never trains the
    baseline again and never derives new weights from a trained candidate.
    Callers must provide a fresh proposal selection for each invocation.
    """
    if type(state) is not DoctorState or type(config) is not TrainingConfig:
        raise ModelTrainingError("config", "Validated state and training configuration are required.")
    try:
        state = DoctorState.model_validate_json(state.model_dump_json(warnings="error"))
    except Exception:
        raise ModelTrainingError("state", "Experiment state failed validation.") from None
    if (
        (state.current_experiment < 1 and not allow_first_attempt)
        or (state.current_experiment > 0 and not (state.experiment_history or state.failed_experiments))
        or (state.current_experiment == 0 and (state.experiment_history or state.failed_experiments))
        or state.baseline_metrics is None or state.baseline_protocol is None
        or state.experiment_protocol is None or state.model_ref is None
        or state.optimization_objective != config.objective
        or state.dataset_ref != data.dataset_ref or blocking_errors(state)
    ):
        raise ModelTrainingError("state", "A completed, measured baseline and prior experiment are required.")
    if state.current_experiment >= state.max_experiments:
        raise ModelTrainingError("budget", "The experiment attempt budget is exhausted.")
    if proposal.kind in ("l1", "l2") and config.objective.metric_name == "validation_loss":
        raise ModelTrainingError("comparison", f"{proposal.kind.upper()} total validation loss is not comparable with the baseline.")
    _verify_data(data, config)
    protocol = _protocol(config, data)
    try:
        state.baseline_protocol.assert_compatible(protocol)
        state.experiment_protocol.assert_compatible(protocol)
        assessment_before = assess_evaluation(state) if state.current_experiment else None
    except (ValueError, EvaluationEvidenceError):
        raise ModelTrainingError("protocol", "Existing experiment measurements are not comparable.") from None
    best = assessment_before.best_referenced if assessment_before else None
    if state.current_experiment and best is None:
        raise ModelTrainingError("artifact", "No verified best-model reference is available.")
    baseline_metadata = _verified_saved_run(
        state.model_ref, state.baseline_metrics, role="baseline",
        data=data, config=config, output_dir=output_dir,
    )
    prior_metadata: dict[str, dict[str, object]] = {}
    for previous in state.experiment_history:
        metadata = _verified_saved_run(
            previous.model_ref, previous.validation_metrics, role="candidate",
            data=data, config=config, output_dir=output_dir,
        )
        if previous.model_ref is not None:
            prior_metadata[previous.model_ref] = metadata
    try:
        if proposal not in state.proposed_modifications:
            raise ValueError("Proposal is absent from state")
        _, checked = validate_modification_report({
            "proposals": [proposal.model_dump(mode="python")],
            "summary": "A proposed candidate.",
        }, state)
        if checked != [proposal]:
            raise ValueError("Proposal does not match its validated representation")
    except (TypeError, ValueError):
        raise ModelTrainingError("modification", "The proposed candidate failed parameter validation.") from None
    try:
        _seed(config.seed, config.deterministic)
        fresh_baseline_template = build_fresh_supported_clone(
            source_model, compilation_spec=compilation_spec,
        )
        if fresh_baseline_template.count_params() > MAX_MODEL_PARAMETERS:
            raise ModelModificationError("Template exceeds the parameter limit.")
        if state.architecture_summary != inspect_model(fresh_baseline_template).architecture_summary:
            raise ModelModificationError("Source template differs from the measured baseline.")
        compilation = baseline_metadata.get("compilation")
        actual = _settings(
            fresh_baseline_template,
            "explicit_specification" if compilation_spec is not None else "original_model",
        )
        if (
            not isinstance(compilation, dict)
            or compilation.get("optimizer") != actual.optimizer
            or compilation.get("loss") != actual.loss
            or compilation.get("metrics") != list(actual.metrics)
            or compilation.get("source") != actual.source
            or not math.isclose(
                float(compilation.get("learning_rate")), actual.learning_rate,
                rel_tol=1e-7, abs_tol=1e-9,
            )
        ):
            raise ModelModificationError("Source compilation differs from the measured baseline.")
    except (ModelModificationError, ModelTrainingError, TypeError, ValueError):
        raise ModelTrainingError("modification", "The source model or baseline configuration is unsupported.") from None

    parent_ref = state.model_ref
    active_early_stopping: dict[str, object] | None = None
    if state.build_on_best and best is not None and best.model_ref != state.model_ref:
        parent_ref = best.model_ref
        try:
            parent_metadata = prior_metadata[parent_ref]
            parent_compilation = parent_metadata["compilation"]
            if (not isinstance(parent_compilation, dict)
                    or parent_compilation.get("loss") != actual.loss
                    or parent_compilation.get("metrics") != list(actual.metrics)):
                raise ValueError("Parent compilation is incompatible")
            parent_rate = float(parent_compilation["learning_rate"])
            if not math.isfinite(parent_rate) or not 0 < parent_rate <= 0.1:
                raise ValueError("Parent learning rate is unsupported")
            if (state.best_learning_rate is None
                    or not math.isclose(parent_rate, state.best_learning_rate, rel_tol=1e-7, abs_tol=1e-9)
                    or parent_metadata.get("architecture_summary") != state.best_architecture_summary):
                raise ValueError("Parent configuration differs from recorded best state")
            parent_number = next(item.experiment_number for item in state.experiment_history if item.model_ref == parent_ref)
            parent_attempt = next(item for item in state.attempted_modifications if item.experiment_number == parent_number)
            if parent_metadata.get("parent_model_ref") != parent_attempt.parent_model_ref:
                raise ValueError("Parent ancestry differs from recorded attempt")
            parent_model = tf.keras.models.load_model(parent_ref, compile=False, safe_mode=True)
            with zipfile.ZipFile(parent_ref) as archive:
                info = archive.getinfo("config.json")
                if info.file_size > MAX_METADATA_BYTES:
                    raise ValueError("Saved model configuration is oversized")
                serialized = json.loads(archive.read(info))["compile_config"]["optimizer"]
            if (not isinstance(serialized, dict) or serialized.get("module") != "keras.optimizers"
                    or serialized.get("registered_name") is not None
                    or serialized.get("class_name") not in _OPTIMIZERS):
                raise ValueError("Saved optimizer is unsupported")
            optimizer_class = _OPTIMIZERS[serialized["class_name"]]
            if optimizer_class.__name__ != parent_compilation.get("optimizer"):
                raise ValueError("Saved optimizer differs from recorded configuration")
            recorded_config = parent_compilation.get("optimizer_config")
            optimizer_config = serialized.get("config")
            if not isinstance(optimizer_config, dict) or not _primitive_config(optimizer_config):
                raise ValueError("Saved optimizer configuration is unavailable")
            if recorded_config is not None and recorded_config != optimizer_config:
                raise ValueError("Saved optimizer settings differ from recorded configuration")
            if recorded_config is None:
                expected_config = source_model.optimizer.get_config()
                expected_config["learning_rate"] = parent_rate
                if optimizer_class is not type(source_model.optimizer) or optimizer_config != expected_config:
                    raise ValueError("Legacy optimizer settings cannot be verified")
            optimizer_config["learning_rate"] = parent_rate
            parent_model.compile(
                optimizer=optimizer_class.from_config(optimizer_config),
                loss=actual.loss, metrics=list(actual.metrics),
                run_eagerly=False, steps_per_execution=1, jit_compile=False,
            )
            _seed(config.seed, config.deterministic)
            fresh_baseline_template = build_fresh_supported_clone(parent_model)
            inherited = parent_metadata.get("active_early_stopping")
            active_early_stopping = _verified_active_stopping(state, parent_ref)
            if inherited != active_early_stopping:
                raise ValueError("Parent callback differs from recorded ancestry")
        except (KeyError, ValueError, TypeError, AttributeError, StopIteration, ModelModificationError, zipfile.BadZipFile):
            raise ModelTrainingError("artifact", "The best configuration could not be safely reconstructed.") from None
    try:
        _seed(config.seed, config.deterministic)
        modification_state = state.with_updates(
            architecture_summary=inspect_model(fresh_baseline_template).architecture_summary,
            model_ref=parent_ref,
        ) if state.build_on_best else state
        modification = apply_model_modification(fresh_baseline_template, proposal, state=modification_state)
    except (ModelModificationError, TypeError, ValueError):
        safe = "The proposed candidate is unsupported for this model."
        started = state.with_updates(**start_experiment(state))
        failed = started.with_updates(**record_failed_experiment(started, safe))
        return ContinuedTrainingOutcome(candidate=None, state=failed, assessment=None, error=safe)
    if (
        modification.model is fresh_baseline_template
        or (proposal.kind in ("layer_width", "initializer") and modification.weight_policy != "fresh_initialization")
        or (proposal.kind not in ("layer_width", "initializer") and modification.weight_policy != "copied_compatible_weights")
    ):
        raise ModelTrainingError("initialization", "Candidate initialization policy is unsupported.")
    original_weights = fresh_baseline_template.get_weights()
    candidate_weights = modification.model.get_weights()
    if modification.weight_policy == "copied_compatible_weights" and (
        len(original_weights) != len(candidate_weights) or any(
            not np.array_equal(left, right)
            for left, right in zip(original_weights, candidate_weights, strict=True)
        )
    ):
        raise ModelTrainingError("initialization", "Candidate initial weights differ from the fresh baseline.")
    _labels_for_loss(data, modification.compilation.loss, modification.model.output_shape[-1])
    prior_best_state = state.with_updates(
        best_model_ref=best.model_ref if best is not None else state.model_ref,
        best_validation_score=float(best.score) if best is not None else getattr(state.baseline_metrics, config.objective.metric_name),
    )
    try:
        started = prior_best_state.with_updates(**start_experiment(prior_best_state))
    except ValueError:
        raise ModelTrainingError("budget", "A subsequent candidate attempt could not be started.") from None
    try:
        _verify_data(data, config)
        if on_event:
            on_event("candidate training: started")
        callbacks = modification.callbacks
        if state.build_on_best:
            if proposal.kind == "early_stopping":
                active_early_stopping = dict(modification.parameters)
            elif active_early_stopping is not None:
                stopping = EarlyStoppingParameters.model_validate(active_early_stopping)
                callbacks = (*callbacks, tf.keras.callbacks.EarlyStopping(
                    monitor=stopping.monitor, patience=stopping.patience,
                    restore_best_weights=stopping.restore_best_weights,
                    mode="min" if stopping.monitor == "val_loss" else "max",
                ))
        history, metrics, count, elapsed = _fit_and_measure(
            modification.model, data, config, callbacks=callbacks,
        )
        candidate = _save_run(
            modification.model, history, metrics, count, elapsed,
            data, config, output_dir,
            f"experiment-{started.current_experiment:03d}-{uuid.uuid4().hex[:12]}",
            "candidate", modification.compilation, modification,
            parent_model_ref=parent_ref if state.build_on_best else None,
            active_early_stopping=active_early_stopping,
            early_stopping=early_stopping_status(callbacks, count),
        )
        if on_event:
            on_event("candidate training: measured and saved")
        result = ExperimentResult(
            experiment_number=started.current_experiment,
            validation_metrics=candidate.metrics,
            model_ref=candidate.model_ref,
            protocol=protocol,
            epochs_completed=candidate.epochs_completed,
            early_stopping_had_effect=(
                bool(candidate.early_stopping["had_effect"]) if candidate.early_stopping is not None else None
            ),
        )
        recorded = started.with_updates(**record_completed_experiment(started, result), stage="evaluation")
        assessment = assess_evaluation(recorded)
        return ContinuedTrainingOutcome(candidate=candidate, state=recorded, assessment=assessment, error=None)
    except (KeyboardInterrupt, SystemExit):
        safe = "Candidate training was interrupted."
    except Exception:
        safe = "Candidate training, measurement, or persistence failed."
    failed = started.with_updates(**record_failed_experiment(started, safe))
    return ContinuedTrainingOutcome(candidate=None, state=failed, assessment=None, error=safe)
