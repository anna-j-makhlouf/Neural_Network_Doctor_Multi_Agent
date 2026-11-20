"""Experiment attempts, comparisons, and compact protocol validation."""

import pytest
from pydantic import ValidationError
from langgraph.graph import END, START, StateGraph

from neural_network_doctor.graph.experiments import (
    record_completed_experiment, record_failed_experiment, start_experiment,
)
from neural_network_doctor.graph.state import (
    DoctorState, ExperimentProtocol, ExperimentResult, OptimizationObjective,
)


def objective(metric: str = "validation_accuracy") -> OptimizationObjective:
    return OptimizationObjective(metric_name=metric, direction="maximize" if metric == "validation_accuracy" else "minimize")


def result(number: int, score: float, *, metric: str = "validation_accuracy", ref: str | None = None,
           protocol: ExperimentProtocol | None = None) -> ExperimentResult:
    return ExperimentResult(experiment_number=number, validation_metrics={metric: score}, model_ref=ref, protocol=protocol)


def apply(state: DoctorState, update: dict[str, object]) -> DoctorState:
    return state.with_updates(**update)


def test_start_first_attempt_without_fabricating_result() -> None:
    original = DoctorState(optimization_objective=objective())
    update = start_experiment(original)
    started = apply(original, update)
    assert update == {"current_experiment": 1}
    assert started.experiment_history == []
    assert started.failed_experiments == []
    assert original.current_experiment == 0
    with pytest.raises(ValueError, match="pending"):
        start_experiment(started)


def test_maximum_attempts_includes_failures() -> None:
    state = DoctorState(optimization_objective=objective(), max_experiments=2)
    state = apply(state, start_experiment(state))
    state = apply(state, record_failed_experiment(state, "training stopped"))
    state = apply(state, start_experiment(state))
    assert state.current_experiment == 2
    with pytest.raises(ValueError, match="Maximum"):
        start_experiment(state)


def test_start_rejects_any_unresolved_earlier_attempt() -> None:
    state = DoctorState(
        optimization_objective=objective(),
        current_experiment=2,
        experiment_history=[result(2, 0.7)],
    )
    with pytest.raises(ValueError, match="pending"):
        start_experiment(state)


def test_record_improvement_then_worse_result_preserves_best_and_history() -> None:
    state = DoctorState(model_ref="baseline.keras", baseline_metrics={"validation_accuracy": 0.6},
                        optimization_objective=objective())
    state = apply(state, start_experiment(state))
    first = result(1, 0.8, ref="first.keras")
    state = apply(state, record_completed_experiment(state, first))
    assert state.best_validation_score == 0.8
    assert state.best_model_ref == "first.keras"
    state = apply(state, start_experiment(state))
    state = apply(state, record_completed_experiment(state, result(2, 0.7, ref="second.keras")))
    assert state.best_validation_score == 0.8
    assert state.best_model_ref == "first.keras"
    assert [item.experiment_number for item in state.experiment_history] == [1, 2]


def test_minimize_uses_lower_score_and_retains_baseline_if_worse() -> None:
    state = DoctorState(model_ref="baseline.keras", baseline_metrics={"validation_loss": 0.5},
                        optimization_objective=objective("validation_loss"))
    state = apply(state, start_experiment(state))
    state = apply(state, record_completed_experiment(state, result(1, 0.7, metric="validation_loss", ref="worse.keras")))
    assert (state.best_validation_score, state.best_model_ref) == (0.5, "baseline.keras")
    state = apply(state, start_experiment(state))
    state = apply(state, record_completed_experiment(state, result(2, -0.2, metric="validation_loss", ref="better.keras")))
    assert (state.best_validation_score, state.best_model_ref) == (-0.2, "better.keras")


def test_missing_model_reference_never_replaces_best_model() -> None:
    state = DoctorState(model_ref="baseline.keras", baseline_metrics={"validation_accuracy": 0.6},
                        optimization_objective=objective())
    state = apply(state, start_experiment(state))
    state = apply(state, record_completed_experiment(state, result(1, 0.9)))
    assert (state.best_validation_score, state.best_model_ref) == (0.6, "baseline.keras")
    assert state.experiment_history[0].validation_metrics.validation_accuracy == 0.9


def test_duplicate_result_and_wrong_attempt_are_rejected() -> None:
    state = apply(DoctorState(optimization_objective=objective()), {"current_experiment": 1})
    with pytest.raises(ValueError, match="current started"):
        record_completed_experiment(state, result(2, 0.8))
    state = apply(state, record_completed_experiment(state, result(1, 0.8)))
    with pytest.raises(ValueError, match="already been recorded"):
        record_completed_experiment(state, result(1, 0.9))


def test_failure_records_error_without_results_or_counter_reset() -> None:
    state = apply(DoctorState(optimization_objective=objective()), {"current_experiment": 1})
    updated = apply(state, record_failed_experiment(state, "out of memory"))
    assert updated.current_experiment == 1
    assert updated.experiment_history == []
    assert updated.failed_experiments[0].error == "out of memory"
    assert "out of memory" in updated.errors[0]
    with pytest.raises(ValueError, match="already been recorded"):
        record_failed_experiment(updated, "again")


def test_missing_objective_metric_is_rejected() -> None:
    state = apply(DoctorState(optimization_objective=objective()), {"current_experiment": 1})
    with pytest.raises(ValueError, match="validation_accuracy"):
        record_completed_experiment(state, result(1, 0.4, metric="validation_loss"))


def protocol(*, dataset: str = "dataset-a", split: str = "split-a", epochs: int = 5,
             seed: int | None = 42, initialization: str = "from_scratch") -> ExperimentProtocol:
    return ExperimentProtocol(dataset_ref=dataset, validation_split_ref=split,
                              optimization_objective=objective(),
                              training_epochs=epochs, random_seed=seed, initialization=initialization)


def test_protocol_compatibility_and_recording() -> None:
    expected = protocol()
    expected.assert_compatible(protocol())
    for variant in (protocol(dataset="dataset-b"), protocol(split="split-b"),
                    protocol(epochs=6), protocol(seed=43),
                    protocol(initialization="continue_weights")):
        with pytest.raises(ValueError, match="not compatible"):
            expected.assert_compatible(variant)
    state = DoctorState(optimization_objective=objective(), experiment_protocol=expected)
    state = apply(state, start_experiment(state))
    with pytest.raises(ValueError, match="protocol"):
        record_completed_experiment(state, result(1, 0.8))
    with pytest.raises(ValueError, match="not compatible"):
        record_completed_experiment(state, result(1, 0.8, protocol=protocol(split="split-b")))
    state = apply(state, record_completed_experiment(state, result(1, 0.8, protocol=protocol())))
    assert state.experiment_history[0].protocol == expected
    assert DoctorState.model_validate_json(state.model_dump_json()) == state


def test_invalid_protocol_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        protocol(epochs=0)
    with pytest.raises(ValidationError):
        DoctorState(optimization_objective=objective("validation_loss"), experiment_protocol=protocol())
    with pytest.raises(ValidationError, match="dataset_ref"):
        DoctorState(dataset_ref="dataset-b", optimization_objective=objective(),
                    experiment_protocol=protocol())


def test_task14_protocol_compares_batch_shuffle_and_data_identity() -> None:
    base = ExperimentProtocol(
        dataset_ref="dataset-a", validation_split_ref="sha256:split-a",
        optimization_objective=objective(), training_epochs=5,
        random_seed=42, initialization="from_scratch", batch_size=16,
        shuffle=False, deterministic_execution=False,
        data_fingerprint="sha256:data-a",
    )
    base.assert_compatible(base)
    for field, value in (
        ("batch_size", 32), ("shuffle", True),
        ("deterministic_execution", True), ("data_fingerprint", "sha256:data-b"),
    ):
        changed = ExperimentProtocol.model_validate({
            **base.model_dump(mode="python"), field: value,
        })
        with pytest.raises(ValueError, match="not compatible"):
            base.assert_compatible(changed)


def test_lifecycle_updates_apply_as_langgraph_partial_node_updates() -> None:
    graph = StateGraph(DoctorState)
    graph.add_node("start", start_experiment)
    graph.add_node("record", lambda state: record_completed_experiment(
        state, result(1, 0.75, ref="trial.keras")
    ))
    graph.add_edge(START, "start")
    graph.add_edge("start", "record")
    graph.add_edge("record", END)
    output = DoctorState.model_validate(graph.compile().invoke(
        DoctorState(optimization_objective=objective())
    ))
    assert output.current_experiment == 1
    assert output.experiment_history[0].experiment_number == 1
    assert (output.best_validation_score, output.best_model_ref) == (0.75, "trial.keras")
