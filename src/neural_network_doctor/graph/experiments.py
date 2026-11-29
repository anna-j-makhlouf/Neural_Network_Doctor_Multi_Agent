"""Validated partial updates for the experiment attempt lifecycle.

``current_experiment`` counts starts. Completed and failed attempts are stored
separately; history fields use full-list replacement in LangGraph updates.
"""

from __future__ import annotations

from neural_network_doctor.graph.state import DoctorState, ExperimentResult, FailedExperiment


def _attempt_is_resolved(state: DoctorState, number: int) -> bool:
    return any(result.experiment_number == number for result in state.experiment_history) or any(
        failure.experiment_number == number for failure in state.failed_experiments
    )


def start_experiment(state: DoctorState) -> dict[str, object]:
    """Start one attempt without inventing a result or changing earlier attempts."""
    if state.current_experiment >= state.max_experiments:
        raise ValueError("Maximum experiment attempts reached")
    if any(not _attempt_is_resolved(state, number)
           for number in range(1, state.current_experiment + 1)):
        raise ValueError("A previous experiment attempt is still pending")
    number = state.current_experiment + 1
    state.with_updates(current_experiment=number)
    return {"current_experiment": number}


def record_completed_experiment(
    state: DoctorState, result: ExperimentResult
) -> dict[str, object]:
    """Record a measured result and update the best referenced model when better."""
    if not isinstance(result, ExperimentResult):
        raise TypeError("result must be an ExperimentResult")
    number = state.current_experiment
    if number == 0 or result.experiment_number != number:
        raise ValueError("Result must match the current started experiment")
    if _attempt_is_resolved(state, number):
        raise ValueError("Experiment attempt has already been recorded")
    objective = state.optimization_objective
    if objective is None:
        raise ValueError("Optimization objective is required to compare experiments")
    if state.experiment_protocol is not None:
        if result.protocol is None:
            raise ValueError("Result must include the configured experiment protocol")
        state.experiment_protocol.assert_compatible(result.protocol)
    score = getattr(result.validation_metrics, objective.metric_name)
    if score is None:
        raise ValueError(f"Result must include {objective.metric_name}")

    def better(candidate: float, reference: float) -> bool:
        return candidate > reference if objective.direction == "maximize" else candidate < reference

    best_score = state.best_validation_score
    best_ref = state.best_model_ref
    baseline_score = (
        getattr(state.baseline_metrics, objective.metric_name)
        if state.baseline_metrics is not None else None
    )
    if baseline_score is not None and state.model_ref is not None:
        if best_score is None or better(baseline_score, best_score):
            best_score, best_ref = baseline_score, state.model_ref
    references = [value for value in (best_score, baseline_score) if value is not None]
    if result.model_ref is not None and all(better(score, value) for value in references):
        best_score, best_ref = score, result.model_ref

    history = [*state.experiment_history, result]
    state.with_updates(
        experiment_history=history,
        best_validation_score=best_score,
        best_model_ref=best_ref,
    )
    return {
        "experiment_history": history,
        "best_validation_score": best_score,
        "best_model_ref": best_ref,
    }


def record_failed_experiment(state: DoctorState, error: str) -> dict[str, object]:
    """Resolve a started attempt as failed, retaining its number and error."""
    number = state.current_experiment
    if number == 0:
        raise ValueError("No experiment has been started")
    if _attempt_is_resolved(state, number):
        raise ValueError("Experiment attempt has already been recorded")
    failure = FailedExperiment(experiment_number=number, error=error)
    failures = [*state.failed_experiments, failure]
    errors = [*state.errors, f"Experiment {number} failed: {failure.error}"]
    state.with_updates(failed_experiments=failures, errors=errors)
    return {"failed_experiments": failures, "errors": errors}


def blocking_errors(state: DoctorState) -> list[str]:
    """Keep resolved candidate failures visible without treating them as blockers."""
    recorded = {
        f"Experiment {failure.experiment_number} failed: {failure.error}"
        for failure in state.failed_experiments
    }
    return [error for error in state.errors if error not in recorded]
