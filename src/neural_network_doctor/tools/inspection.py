"""Populate existing DoctorState fields from explicit, read-only inspections."""

from __future__ import annotations

from collections.abc import Mapping

from neural_network_doctor.graph.state import DoctorState, OptimizationObjective
from neural_network_doctor.tools.dataset_inspection import Split, Task, inspect_dataset
from neural_network_doctor.tools.history_analysis import analyze_history
from neural_network_doctor.tools.model_inspection import inspect_model
from neural_network_doctor.utils.metrics import normalize_keras_evaluation


def inspect_model_to_state(
    model: object, *, state: DoctorState | None = None,
    model_ref: str | None = None, dataset_features: object | None = None,
    dataset_labels: object | None = None, dataset_split: Split = "unspecified",
    dataset_task: Task = "unspecified",
    dataset_ref: str | None = None, history: object | None = None,
    evaluation: Mapping[str, object] | None = None,
    optimization_objective: OptimizationObjective | None = None,
) -> DoctorState:
    """Inspect a supplied model and only the measurements explicitly supplied.

    The caller must ensure supplied history/evaluation belong to this model.
    No model method for fitting, evaluation, or prediction is invoked.
    """
    current = state if state is not None else DoctorState()
    if model_ref is not None and current.model_ref is not None and model_ref != current.model_ref:
        raise ValueError("Cannot replace the model reference on an existing state")
    if dataset_labels is not None and dataset_features is None:
        raise ValueError("Dataset labels require supplied features")
    changes: dict[str, object] = {"architecture_summary": inspect_model(model).architecture_summary}
    if model_ref is not None:
        changes["model_ref"] = model_ref
    if dataset_ref is not None:
        changes["dataset_ref"] = dataset_ref
    if dataset_features is not None:
        changes["dataset_summary"] = inspect_dataset(
            dataset_features, dataset_labels, split=dataset_split, task=dataset_task,
        ).dataset_summary
    if history is not None:
        changes["training_history"] = analyze_history(history).history
    if evaluation is not None:
        changes["evaluation_metrics"] = normalize_keras_evaluation(evaluation)
    if optimization_objective is not None:
        changes["optimization_objective"] = optimization_objective
    return current.with_updates(**changes)
