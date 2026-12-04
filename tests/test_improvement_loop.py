"""Task 16 bounded loop: mocked agent decisions, real measured Keras work."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import tensorflow as tf
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from neural_network_doctor.agents.modification import validate_modification_report
from neural_network_doctor.agents.research import ResearchSource
from neural_network_doctor.agents.evaluation import assess_evaluation
from neural_network_doctor.graph.improvement_loop import (
    ImprovementLoopError, _Runtime, _best_fields, _final_report, _route_node,
    invoke_improvement_loop,
)
from neural_network_doctor.graph.state import (
    AttemptedModification, DiagnosisFinding, DoctorState, ExperimentProtocol,
    ExperimentResult, ModificationProposal, OptimizationObjective, ResearchEvidence,
)
from neural_network_doctor.tools.model_inspection import inspect_model
from neural_network_doctor.tools.model_training import TrainingConfig
from neural_network_doctor.tools.training_data import prepare_training_data
from neural_network_doctor.utils.metrics import StandardMetrics


def _small_fixture(tmp_path: Path, *, max_experiments: int = 3):
    """Two grounded modifications and one tiny real binary dataset."""
    tf.keras.utils.set_random_seed(11)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(4,)),
        tf.keras.layers.Dense(6, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ], name="loop_fixture")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
        loss="binary_crossentropy", metrics=["accuracy"],
    )
    axis = np.linspace(-1, 1, 32, dtype=np.float32)
    features = np.column_stack((axis, axis * axis, np.sin(axis), np.cos(axis))).astype(np.float32)
    labels = (axis > 0).astype(np.int64)
    data = prepare_training_data(features, labels, seed=11, dataset_ref="loop-fixture")
    objective = OptimizationObjective(metric_name="validation_accuracy", direction="maximize")
    issue = "Possible optimization issue"
    state = DoctorState(
        model_ref="in-memory-source", architecture_summary=inspect_model(model).architecture_summary,
        dataset_ref=data.dataset_ref, optimization_objective=objective,
        max_experiments=max_experiments,
        diagnosis_findings=[DiagnosisFinding(issue=issue, evidence="A local hypothesis for testing.")],
        research_evidence=[
            ResearchEvidence(source="local learning rate fixture", recommendation=(
                f"For {issue}: Consider testing learning rate as a controlled experiment."
            )),
            ResearchEvidence(source="local dropout fixture", recommendation=(
                f"For {issue}: Consider testing dropout as a controlled experiment."
            )),
        ],
    )
    _, proposals = validate_modification_report({
        "proposals": [
            {"kind": "learning_rate", "parameters": {"value": 0.003},
             "rationale": "Test one supported optimizer setting.", "research_evidence_index": 0},
            {"kind": "dropout", "parameters": {"rate": 0.2},
             "rationale": "Test one supported regularization setting.", "research_evidence_index": 1},
        ],
        "summary": "Two bounded candidate experiments are proposed.",
    }, state)
    state = state.with_updates(proposed_modifications=proposals)
    config = TrainingConfig(
        epochs=1, batch_size=8, seed=11, dataset_ref=data.dataset_ref,
        validation_split_ref=data.validation_split_ref, objective=objective,
        initialization="from_scratch", shuffle=False, deterministic=False,
    )
    return model, data, state, config, tmp_path / "artifacts"


def _with_third_proposal(state: DoctorState) -> DoctorState:
    evidence = [*state.research_evidence, ResearchEvidence(
        source="local early stopping fixture",
        recommendation=(
            "For Possible optimization issue: Consider testing early stopping as a controlled experiment."
        ),
    )]
    state = state.with_updates(research_evidence=evidence)
    _, proposals = validate_modification_report({
        "proposals": [{
            "kind": "early_stopping",
            "parameters": {"monitor": "val_loss", "patience": 1, "restore_best_weights": True},
            "rationale": "Test one supported stopping condition.",
            "research_evidence_index": 2,
        }],
        "summary": "A bounded stopping experiment is proposed.",
    }, state)
    return state.with_updates(proposed_modifications=[*state.proposed_modifications, *proposals])


def _tool_client(indices: list[int]) -> MagicMock:
    """Script only the LLM's proposal-index selection, never measurements."""
    client = MagicMock()
    requests = [AIMessage(content=[], tool_calls=[{
        "name": "run_verified_experiment", "args": {"proposal_index": index},
        "id": f"loop-call-{number}", "type": "tool_call",
    }]) for number, index in enumerate(indices, start=1)]
    client.bind_tools.return_value.invoke.side_effect = requests
    return client


def _evaluation_client(decisions: list[str]) -> MagicMock:
    """Return a schema-valid qualitative response from Python's supplied label."""
    client = MagicMock()
    choices = iter(decisions)

    def response(messages, **kwargs):
        payload = json.loads(messages[1].content)
        decision = next(choices)
        return {
            "interpretation": payload["verified_interpretation"],
            "findings": [],
            "summary": "The verified result warrants cautious interpretation.",
            "recommended_decision": decision,
            "rationale": "Another controlled trial may clarify the evidence." if decision == "continue"
                         else "The available evidence supports stopping.",
        }

    client.with_structured_output.return_value.invoke.side_effect = response
    return client


def test_progress_events_follow_real_loop_stages(tmp_path: Path) -> None:
    model, data, state, config, output_dir = _small_fixture(tmp_path, max_experiments=1)
    events: list[str] = []
    result = invoke_improvement_loop(
        state, source_model=model, data=data, config=config, output_dir=output_dir,
        authorized=True, experiment_client_factory=lambda: _tool_client([0]),
        evaluation_client_factory=lambda: _evaluation_client(["stop"]),
        on_event=events.append, checkpointer=InMemorySaver(), thread_id="trained-run",
    )
    assert len(result.state.experiment_history) == 1
    assert events.index("experiment: started; attempts used: 0") < events.index("experiment: finished")
    assert events.index("baseline training: measured and saved") < events.index("candidate training: started")
    assert events.index("candidate training: measured and saved") < events.index("experiment: finished")
    assert events.index("experiment: finished") < events.index("evaluation: started; attempts used: 1")
    assert events[-1] == "routing: finished"
    snapshot = result.checkpoint_graph.get_state({"configurable": {"thread_id": "trained-run"}})
    assert snapshot.values["current_experiment"] == 1
    assert snapshot.values["best_model_ref"] == result.state.best_model_ref


def test_loop_checkpoints_are_isolated_and_cannot_be_replayed(tmp_path: Path) -> None:
    model, data, state, config, output_dir = _small_fixture(tmp_path)
    state = state.with_updates(proposed_modifications=[])
    saver = InMemorySaver()
    tool, evaluator = MagicMock(), MagicMock()
    kwargs = dict(source_model=model, data=data, config=config, output_dir=output_dir,
                  authorized=True, experiment_client_factory=tool,
                  evaluation_client_factory=evaluator, checkpointer=saver)
    first = invoke_improvement_loop(state, thread_id="first", **kwargs)
    second = invoke_improvement_loop(state.with_updates(dataset_summary="second session"),
                                     thread_id="second", **kwargs)
    assert first.checkpoint_graph.get_state({"configurable": {"thread_id": "first"}}).values["dataset_summary"] is None
    assert second.checkpoint_graph.get_state({"configurable": {"thread_id": "second"}}).values["dataset_summary"] == "second session"
    with pytest.raises(ImprovementLoopError, match="already has a checkpoint"):
        invoke_improvement_loop(state, thread_id="first", **kwargs)
    tool.assert_not_called()
    evaluator.assert_not_called()


def _run(
    tmp_path: Path, *, max_experiments: int = 3,
    indices: list[int] | None = None, decisions: list[str] | None = None,
    authorized: bool = True,
):
    model, data, state, config, output_dir = _small_fixture(
        tmp_path, max_experiments=max_experiments,
    )
    initial_weights = [item.copy() for item in model.get_weights()]
    tool_client = _tool_client([0, 1] if indices is None else indices)
    evaluation_client = _evaluation_client(["continue", "stop"] if decisions is None else decisions)
    result = invoke_improvement_loop(
        state, source_model=model, data=data, config=config, output_dir=output_dir,
        authorized=authorized,
        experiment_client_factory=lambda: tool_client,
        evaluation_client_factory=lambda: evaluation_client,
    )
    return result, model, initial_weights, tool_client, evaluation_client, output_dir


def test_real_loop_trains_two_distinct_candidates_and_preserves_best_artifact(tmp_path: Path) -> None:
    result, source, source_weights, tool_client, evaluator, output_dir = _run(tmp_path)
    state = result.state
    assert len(result.attempts) == 2
    assert state.current_experiment == 2
    assert [item.experiment_number for item in state.experiment_history] == [1, 2]
    assert state.failed_experiments == []
    assert [item.status for item in state.attempted_modifications] == ["completed", "completed"]
    assert [item.proposal.kind for item in state.attempted_modifications] == ["learning_rate", "dropout"]
    assert state.baseline_metrics is not None
    assert result.baseline_run is not None
    assert state.model_ref == result.baseline_run.model_ref
    assert Path(state.model_ref).is_file()
    assert Path(state.model_ref).with_name("metadata.json").is_file()
    assert all(Path(item.model_ref).is_file() for item in state.experiment_history)
    assert all(Path(item.model_ref).with_name("metadata.json").is_file()
               for item in state.experiment_history)
    assert tool_client.bind_tools.return_value.invoke.call_count == 2
    assert evaluator.with_structured_output.return_value.invoke.call_count == 2
    pairs = [(state.messages[index], state.messages[index + 1])
             for index in range(len(state.messages) - 1)
             if isinstance(state.messages[index], AIMessage)
             and isinstance(state.messages[index + 1], ToolMessage)]
    assert len(pairs) == 2
    assert [request.tool_calls[0]["args"]["proposal_index"] for request, _ in pairs] == [0, 1]
    assert all(request.tool_calls[0]["id"] == message.tool_call_id
               for request, message in pairs)
    assert all(json.loads(message.content)["status"] == "completed" for _, message in pairs)
    for number, (_, message) in enumerate(pairs, start=1):
        payload = json.loads(message.content)
        candidate_score = state.experiment_history[number - 1].validation_metrics.validation_accuracy
        baseline_score = state.baseline_metrics.validation_accuracy
        expected = "improved" if candidate_score > baseline_score else (
            "tied" if candidate_score == baseline_score else "worse"
        )
        assert payload["experiment_number"] == number
        assert payload["candidate_validation_accuracy"] == candidate_score
        assert payload["outcome"] == expected
    for number, (_, message) in enumerate(pairs, start=1):
        payload = json.loads(message.content)
        assert payload["experiment_number"] == number
        assert payload["candidate_validation_accuracy"] == state.experiment_history[number - 1].validation_metrics.validation_accuracy
        assert payload["outcome"] == assess_evaluation(state).comparisons[number - 1].outcome
    assert {json.loads(Path(item.model_ref).with_name("metadata.json").read_text())["modification"]["kind"]
            for item in state.experiment_history} == {"learning_rate", "dropout"}
    candidates = [(state.baseline_metrics.validation_accuracy, state.model_ref)] + [
        (item.validation_metrics.validation_accuracy, item.model_ref)
        for item in state.experiment_history
    ]
    score, reference = max(candidates, key=lambda item: item[0])
    assert state.best_validation_score == score
    assert state.best_model_ref == reference
    assert Path(state.best_model_ref).is_file()
    assert all(np.array_equal(before, after) for before, after in
               zip(source_weights, source.get_weights(), strict=True))
    assert DoctorState.model_validate_json(state.model_dump_json()) == state
    assert state.routing_decision == "finish"


def test_loop_requires_explicit_authorization_before_any_training(tmp_path: Path) -> None:
    model, data, state, config, output_dir = _small_fixture(tmp_path)
    tool_client = _tool_client([0])
    with pytest.raises((ValueError, PermissionError)):
        invoke_improvement_loop(
            state, source_model=model, data=data, config=config, output_dir=output_dir,
            authorized=False,
            experiment_client_factory=lambda: tool_client,
            evaluation_client_factory=lambda: _evaluation_client(["stop"]),
        )
    assert tool_client.bind_tools.return_value.invoke.call_count == 0
    assert not output_dir.exists()


def test_budget_one_overrides_evaluation_continue_and_never_replays_tool(tmp_path: Path) -> None:
    result, _, _, tool_client, _, _ = _run(
        tmp_path, max_experiments=1, indices=[0, 1], decisions=["continue"],
    )
    assert result.state.current_experiment == 1, result.state.errors
    assert len(result.state.experiment_history) == 1
    assert tool_client.bind_tools.return_value.invoke.call_count == 1
    assert result.state.routing_decision == "finish"
    assert "budget" in result.state.routing_reason


def test_explicit_evaluation_stop_ends_after_one_real_attempt(tmp_path: Path) -> None:
    result, _, _, tool_client, _, _ = _run(
        tmp_path, indices=[0, 1], decisions=["stop"],
    )
    assert result.state.current_experiment == 1
    assert len(result.state.experiment_history) == 1
    assert tool_client.bind_tools.return_value.invoke.call_count == 1
    assert result.state.routing_decision == "finish"


def test_repeated_proposal_index_never_retrains_identical_candidate(tmp_path: Path) -> None:
    """A re-chosen (already tried) index is rejected before training; Python
    then runs the untried proposal, clearly labelled, instead of ending the loop."""
    result, _, _, tool_client, _, _ = _run(
        tmp_path, indices=[0, 0], decisions=["continue", "stop"],
    )
    state = result.state
    assert tool_client.bind_tools.return_value.invoke.call_count == 2
    assert state.current_experiment == 2, state.errors
    assert [item.proposal.kind for item in state.attempted_modifications] == ["learning_rate", "dropout"]
    assert len({item.model_ref for item in state.experiment_history}) == 2  # no identical retrain
    assert result.attempts[1].tool_call_id == "python-fallback-2"
    assert any("fell back to Python (unavailable_index)" in item for item in state.warnings)
    assert any("python_fallback selection (unavailable_index)" in item.note
               for item in state.execution_trace if item.node == "experiment")
    # Only the model's genuine first exchange appears in the message history.
    tool_ids = [item.tool_call_id for item in state.messages if isinstance(item, ToolMessage)]
    assert tool_ids == ["loop-call-1"]
    assert not any(error.startswith("Experiment tool request") for error in state.errors)
    assert state.routing_decision == "finish"


def test_missing_tool_call_falls_back_before_training_and_is_labelled(tmp_path: Path) -> None:
    model, data, state, config, output_dir = _small_fixture(tmp_path, max_experiments=1)
    silent = MagicMock()
    silent.bind_tools.return_value.invoke.return_value = AIMessage(content="I would pick the first one.")
    events: list[str] = []
    result = invoke_improvement_loop(
        state, source_model=model, data=data, config=config, output_dir=output_dir,
        authorized=True, experiment_client_factory=lambda: silent,
        evaluation_client_factory=lambda: _evaluation_client(["stop"]), on_event=events.append,
    )
    final = result.state
    assert len(final.experiment_history) == 1
    assert final.attempted_modifications[0].proposal == state.proposed_modifications[0]
    assert any("(no_tool_call)" in item for item in final.warnings)
    assert any("Python fallback runs proposal 0" in item for item in events)
    assert not [item for item in final.messages if isinstance(item, ToolMessage)]
    assert final.errors == []


def test_failure_after_training_started_is_never_replaced_by_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neural_network_doctor.graph.experiment_tool_workflow as tool_workflow

    monkeypatch.setattr(tool_workflow, "MAX_TOOL_RESULT_CHARS", 1)
    result, _, _, tool_client, _, _ = _run(tmp_path, indices=[0], decisions=["continue"])
    state = result.state
    assert len(state.experiment_history) == 1  # measured once, not re-run
    assert any("(invalid_tool_result)" in error for error in state.errors)
    assert not any("fell back" in item for item in state.warnings)
    assert tool_client.bind_tools.return_value.invoke.call_count == 1


def test_no_unused_proposal_stops_after_one_measured_attempt(tmp_path: Path) -> None:
    model, data, state, config, output_dir = _small_fixture(tmp_path)
    state = state.with_updates(proposed_modifications=state.proposed_modifications[:1])
    tool_client = _tool_client([0, 0])
    result = invoke_improvement_loop(
        state, source_model=model, data=data, config=config, output_dir=output_dir,
        authorized=True,
        experiment_client_factory=lambda: tool_client,
        evaluation_client_factory=lambda: _evaluation_client(["continue"]),
    )
    assert result.state.current_experiment == 1
    assert len(result.state.experiment_history) == 1
    assert result.state.routing_decision == "finish"
    assert tool_client.bind_tools.return_value.invoke.call_count == 1


def test_evaluation_failure_keeps_python_selected_best(tmp_path: Path) -> None:
    model, data, state, config, output_dir = _small_fixture(tmp_path)
    tool_client = _tool_client([0, 1])
    failed_evaluator = MagicMock()
    failed_evaluator.with_structured_output.return_value.invoke.side_effect = RuntimeError(
        "private provider data"
    )
    result = invoke_improvement_loop(
        state, source_model=model, data=data, config=config, output_dir=output_dir,
        authorized=True,
        experiment_client_factory=lambda: tool_client,
        evaluation_client_factory=lambda: failed_evaluator,
    )
    assert result.state.current_experiment == 1
    assert len(result.state.experiment_history) == 1
    assert result.state.routing_decision == "finish"
    assert result.state.best_model_ref is not None
    assert Path(result.state.best_model_ref).is_file()
    assert "private provider data" not in result.state.model_dump_json()


def test_failed_candidate_is_counted_once_and_baseline_artifact_is_retained(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neural_network_doctor.tools.model_training as training_engine
    from neural_network_doctor.tools.training_persistence import TrainingPersistenceError

    original_save = training_engine.save_training_artifact

    def save_or_fail(model, metadata, *, output_dir, run_id):
        if run_id.startswith("experiment-"):
            raise TrainingPersistenceError("private candidate failure")
        return original_save(model, metadata, output_dir=output_dir, run_id=run_id)

    monkeypatch.setattr(training_engine, "save_training_artifact", save_or_fail)
    model, data, state, config, output_dir = _small_fixture(tmp_path)
    tool_client = _tool_client([0, 1])
    result = invoke_improvement_loop(
        state, source_model=model, data=data, config=config, output_dir=output_dir,
        authorized=True,
        experiment_client_factory=lambda: tool_client,
        evaluation_client_factory=lambda: _evaluation_client(["stop"]),
    )
    final = result.state
    assert final.current_experiment == 1
    assert len(final.failed_experiments) == 1
    assert len(final.attempted_modifications) == 1
    assert final.attempted_modifications[0].status == "failed"
    assert final.experiment_history == []
    assert final.routing_decision == "finish"
    assert final.baseline_metrics is not None
    assert Path(final.model_ref).is_file()
    assert final.best_model_ref == final.model_ref
    assert final.best_validation_score == final.baseline_metrics.validation_accuracy
    assert tool_client.bind_tools.return_value.invoke.call_count == 1
    assert "private candidate failure" not in final.model_dump_json()
    tool_messages = [item for item in final.messages if isinstance(item, ToolMessage)]
    assert len(tool_messages) == 1
    assert json.loads(tool_messages[0].content)["candidate_validation_accuracy"] is None


def test_failed_first_candidate_can_be_followed_by_new_experiment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neural_network_doctor.tools.model_training as training_engine
    from neural_network_doctor.tools.training_persistence import TrainingPersistenceError

    original_save = training_engine.save_training_artifact
    baseline_saves = []
    failed_once = False

    def save_once_failing(model, metadata, *, output_dir, run_id):
        nonlocal failed_once
        if run_id.startswith("baseline-"):
            baseline_saves.append(run_id)
        if run_id.startswith("experiment-") and not failed_once:
            failed_once = True
            raise TrainingPersistenceError("injected candidate failure")
        return original_save(model, metadata, output_dir=output_dir, run_id=run_id)

    monkeypatch.setattr(training_engine, "save_training_artifact", save_once_failing)
    model, data, state, config, output_dir = _small_fixture(tmp_path, max_experiments=2)
    tool = _tool_client([0, 1])
    evaluator = _evaluation_client(["continue", "stop"])
    result = invoke_improvement_loop(
        state, source_model=model, data=data, config=config, output_dir=output_dir,
        authorized=True, experiment_client_factory=lambda: tool,
        evaluation_client_factory=lambda: evaluator,
    )
    assert len(baseline_saves) == 1
    assert result.state.current_experiment == 2
    assert [item.experiment_number for item in result.state.failed_experiments] == [1]
    assert [item.experiment_number for item in result.state.experiment_history] == [2]
    assert [item.status for item in result.state.attempted_modifications] == ["failed", "completed"]
    assert result.state.routing_decision == "finish"
    assert Path(result.state.best_model_ref).is_file()


def test_measured_attempt_is_accounted_when_tool_result_validation_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neural_network_doctor.graph.experiment_tool_workflow as tool_workflow

    # Reject the result after the real tool has trained and saved its candidate.
    monkeypatch.setattr(tool_workflow, "MAX_TOOL_RESULT_CHARS", 1)
    result, _, _, tool_client, _, _ = _run(
        tmp_path, indices=[0], decisions=["continue"],
    )
    state = result.state
    assert state.current_experiment == 1
    assert len(state.experiment_history) == 1
    assert len(state.attempted_modifications) == 1
    assert len(result.attempts) == 1
    assert result.attempts[0].status == "completed"
    assert result.attempts[0].tool_call_id is None
    assert Path(result.attempts[0].model_ref).is_file()
    assert state.routing_decision == "finish"
    assert tool_client.bind_tools.return_value.invoke.call_count == 1


def test_default_three_attempt_budget_prevents_a_fourth_tool_call(tmp_path: Path) -> None:
    model, data, state, config, output_dir = _small_fixture(tmp_path)
    state = _with_third_proposal(state)
    tool_client = _tool_client([0, 1, 2, 0])
    evaluator = _evaluation_client(["continue", "continue", "continue"])
    result = invoke_improvement_loop(
        state, source_model=model, data=data, config=config, output_dir=output_dir,
        authorized=True,
        experiment_client_factory=lambda: tool_client,
        evaluation_client_factory=lambda: evaluator,
    )
    assert result.state.current_experiment == 3
    assert len(result.state.experiment_history) == 3
    assert len(result.state.attempted_modifications) == 3
    assert result.state.routing_decision == "finish"
    assert "budget" in result.state.routing_reason
    assert tool_client.bind_tools.return_value.invoke.call_count == 3


@pytest.mark.parametrize("fail_first", [False, True])
def test_existing_agents_feed_two_real_authorized_experiments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_first: bool,
) -> None:
    import neural_network_doctor.tools.model_training as training_engine
    from neural_network_doctor.tools.training_persistence import TrainingPersistenceError

    fit_models = []
    original_fit = training_engine._fit_and_measure

    def count_fit(model, *args, **kwargs):
        fit_models.append(model)
        return original_fit(model, *args, **kwargs)

    monkeypatch.setattr(training_engine, "_fit_and_measure", count_fit)
    original_save = training_engine.save_training_artifact
    injected = False

    def save_with_optional_failure(model, metadata, *, output_dir, run_id):
        nonlocal injected
        if fail_first and run_id.startswith("experiment-") and not injected:
            injected = True
            raise TrainingPersistenceError("injected first candidate failure")
        return original_save(model, metadata, output_dir=output_dir, run_id=run_id)

    monkeypatch.setattr(training_engine, "save_training_artifact", save_with_optional_failure)
    model, data, state, config, output_dir = _small_fixture(tmp_path)
    state = state.with_updates(evaluation_metrics=StandardMetrics(
        training_accuracy=0.7, validation_accuracy=0.5,
        training_loss=0.6, validation_loss=0.9,
    ))
    source = ResearchSource(
        source_id="keras_dropout", title="Dropout local summary",
        source_reference="https://keras.io/api/layers/regularization_layers/dropout/",
        excerpt="Dropout can help prevent overfitting during training.",
    )
    reports = {
        "diagnosis": {
            "findings": [{
                "issue": "Possible overfitting",
                "evidence": "Training accuracy is 0.7 and latest validation accuracy is 0.5.",
                "certainty": "suspected",
            }],
            "summary": "The supplied gap may be consistent with overfitting.",
        },
        "research": {
            "recommendations": [{
                "source_id": "keras_dropout", "related_issue": "Possible overfitting",
                "recommendation": "Consider testing dropout as a controlled experiment.",
                "supporting_quote": "can help prevent overfitting",
                "supporting_rationale": "The source describes a possible option, not a measured effect here.",
            }],
            "summary": "The source supports testing; the outcome remains unknown.",
        },
        "modification": {
            "proposals": [
                {
                    "kind": "dropout", "parameters": {"rate": rate},
                    "rationale": "Test a supported regularization setting for the suspected issue.",
                    "research_evidence_index": 0,
                }
                for rate in (0.2, 0.1)
            ],
            "summary": "Two grounded experiments are proposed; their outcomes are unknown.",
        },
    }
    clients = {}
    for name, response in reports.items():
        client = MagicMock()
        client.with_structured_output.return_value.invoke.return_value = response
        clients[name] = client
    tool = _tool_client([0, 1])
    evaluator = _evaluation_client(["continue", "stop"])
    result = invoke_improvement_loop(
        state, source_model=model, data=data, config=config, output_dir=output_dir,
        authorized=True, run_agents=True, research_sources=(source,),
        diagnosis_client_factory=lambda: clients["diagnosis"],
        research_client_factory=lambda: clients["research"],
        modification_client_factory=lambda: clients["modification"],
        experiment_client_factory=lambda: tool,
        evaluation_client_factory=lambda: evaluator,
        checkpointer=InMemorySaver(), thread_id="agent-loop",
    )
    assert result.state.current_experiment == 2, result.state.errors
    assert len(result.state.experiment_history) == (1 if fail_first else 2)
    assert len(result.state.failed_experiments) == (1 if fail_first else 0)
    assert len(fit_models) == 3  # one baseline and two independent candidates
    saved = result.checkpoint_graph.get_state({"configurable": {"thread_id": "agent-loop"}})
    assert saved.values["current_experiment"] == 2
    first_diagnosis = clients["diagnosis"].with_structured_output.return_value.invoke.call_args_list[0]
    first_evidence = json.loads(first_diagnosis.args[0][1].content)
    assert first_evidence["baseline_evaluation"]["metrics"]["validation_accuracy"] == result.baseline_run.metrics.validation_accuracy
    assert result.state.baseline_metrics == result.baseline_run.metrics
    assert [item.parameters["rate"] for item in result.state.proposed_modifications] == [0.2, 0.1]
    assert [entry.node for entry in result.state.execution_trace if entry.node in (
        "diagnosis", "research", "modification", "experiment", "evaluation",
    )] == ["diagnosis", "research", "modification", "experiment", "evaluation",
           "diagnosis", "research", "modification", "experiment", "evaluation"]
    second_diagnosis = clients["diagnosis"].with_structured_output.return_value.invoke.call_args_list[1]
    feedback = json.loads(second_diagnosis.args[0][1].content)["experiment_feedback"]
    if fail_first:
        assert feedback["failed"][0]["experiment_number"] == 1
        assert feedback["measurements"] == []
    else:
        assert feedback["measurements"][0]["experiment_number"] == 1
    second_modification = clients["modification"].with_structured_output.return_value.invoke.call_args_list[1]
    assert json.loads(second_modification.args[0][1].content)["previous_attempts"][0]["experiment_number"] == 1
    assert result.state.routing_decision == "finish"
    assert len(result.attempts) == 2
    assert Path(result.state.best_model_ref).is_file()


def test_baseline_is_retained_when_diagnosis_has_no_findings(tmp_path: Path) -> None:
    model, data, state, config, output_dir = _small_fixture(tmp_path)
    diagnosis = MagicMock()
    diagnosis.with_structured_output.return_value.invoke.return_value = {
        "findings": [], "summary": "No issue was identified."
    }
    research, modification, tool, evaluator = (MagicMock() for _ in range(4))
    result = invoke_improvement_loop(
        state, source_model=model, data=data, config=config, output_dir=output_dir,
        authorized=True, run_agents=True,
        diagnosis_client_factory=lambda: diagnosis, research_client_factory=research,
        modification_client_factory=modification, experiment_client_factory=tool,
        evaluation_client_factory=evaluator,
    )
    assert result.baseline_run is not None
    assert result.state.current_experiment == 0
    assert result.state.best_model_ref == result.baseline_run.model_ref
    assert Path(result.state.best_model_ref).is_file()
    research.assert_not_called()
    modification.assert_not_called()
    tool.assert_not_called()


def test_unsupported_candidate_is_recorded_against_saved_baseline(tmp_path: Path) -> None:
    from neural_network_doctor.tools.model_training import train_baseline, run_continued_experiment

    model, data, state, config, output_dir = _small_fixture(tmp_path)
    baseline, state = train_baseline(model, state=state, data=data, config=config, output_dir=output_dir)
    proposal = ModificationProposal(
        kind="layer_width", parameters={"target_layer_index": 1, "units": 8},
        rationale="Try changing the output layer width.", research_evidence_index=0,
    )
    state = state.with_updates(proposed_modifications=[proposal])
    outcome = run_continued_experiment(
        model, proposal, state=state, data=data, config=config, output_dir=output_dir,
        allow_first_attempt=True,
    )
    assert outcome.candidate is None
    assert outcome.state.current_experiment == 1
    assert len(outcome.state.failed_experiments) == 1
    assert not outcome.state.experiment_history
    assert outcome.state.best_model_ref == baseline.model_ref


def test_uploaded_template_can_run_controlled_baseline_and_candidate(tmp_path: Path) -> None:
    from neural_network_doctor.tools.model_training import run_controlled_experiment
    from neural_network_doctor.tools.user_inputs import load_model_template, load_numpy_dataset

    model, data, state, config, output_dir = _small_fixture(tmp_path)
    model_path, data_path = tmp_path / "model.keras", tmp_path / "dataset.npz"
    model.save(model_path)
    x = np.concatenate((data.x_train, data.x_val))
    y = np.concatenate((data.y_train, data.y_val))
    np.savez_compressed(data_path, x=x, y=y)
    loaded_model = load_model_template(model_path)
    loaded_x, loaded_y = load_numpy_dataset(data_path)
    loaded_data = prepare_training_data(loaded_x, loaded_y, seed=11, dataset_ref=data.dataset_ref)
    loaded_config = config.model_copy(update={"validation_split_ref": loaded_data.validation_split_ref})
    outcome = run_controlled_experiment(
        loaded_model, state.proposed_modifications[0], state=state, data=loaded_data,
        config=loaded_config, output_dir=output_dir,
    )
    assert outcome.candidate is not None
    assert Path(outcome.baseline.model_ref).is_file()
    assert Path(outcome.candidate.model_ref).is_file()


def test_unresolved_or_invalid_plan_stops_before_any_tool_request(tmp_path: Path) -> None:
    model, data, state, config, output_dir = _small_fixture(tmp_path)
    tool = _tool_client([0])
    for blocked in (
        state.with_updates(current_experiment=1),
        state.with_updates(proposed_modifications=[
            state.proposed_modifications[0].model_copy(update={"parameters": {"value": -0.1}}),
        ]),
    ):
        result = invoke_improvement_loop(
            blocked, source_model=model, data=data, config=config, output_dir=output_dir,
            authorized=True, experiment_client_factory=lambda: tool,
            evaluation_client_factory=lambda: _evaluation_client(["stop"]),
        )
        assert result.state.routing_decision == "finish"
        assert result.state.current_experiment == blocked.current_experiment
    assert tool.bind_tools.return_value.invoke.call_count == 0
    assert not output_dir.exists()
    with pytest.raises(ImprovementLoopError):
        invoke_improvement_loop(
            state, source_model=None, data=data, config=config, output_dir=output_dir,
            authorized=True, experiment_client_factory=lambda: tool,
            evaluation_client_factory=lambda: _evaluation_client(["stop"]),
        )


def test_final_report_uses_verified_outcomes_and_preserves_prior_best(tmp_path: Path) -> None:
    objective = OptimizationObjective(metric_name="validation_accuracy", direction="maximize")
    protocol = ExperimentProtocol(
        dataset_ref="fixture", validation_split_ref="split",
        optimization_objective=objective, training_epochs=1,
        random_seed=11, initialization="from_scratch",
    )
    baseline_path = tmp_path / "baseline.keras"
    winner_path = tmp_path / "winner.keras"
    baseline_path.write_bytes(b"fixture")
    winner_path.write_bytes(b"fixture")
    proposals = [
        ModificationProposal(kind="learning_rate", parameters={"value": 0.003},
                             rationale="Controlled test.", research_evidence_index=0),
        ModificationProposal(kind="dropout", parameters={"rate": 0.2},
                             rationale="Controlled test.", research_evidence_index=0),
    ]
    state = DoctorState(
        model_ref=str(baseline_path), dataset_ref="fixture",
        optimization_objective=objective,
        baseline_metrics=StandardMetrics(validation_accuracy=0.7),
        baseline_protocol=protocol, experiment_protocol=protocol,
        current_experiment=2,
        experiment_history=[
            ExperimentResult(experiment_number=1,
                             validation_metrics=StandardMetrics(validation_accuracy=0.9),
                             model_ref=str(winner_path), protocol=protocol),
            ExperimentResult(experiment_number=2,
                             validation_metrics=StandardMetrics(validation_accuracy=0.7),
                             model_ref=str(tmp_path / "tied.keras"), protocol=protocol),
        ],
        attempted_modifications=[
            AttemptedModification(experiment_number=1, proposal=proposals[0], status="completed"),
            AttemptedModification(experiment_number=2, proposal=proposals[1], status="completed"),
        ],
        best_model_ref=str(winner_path), best_validation_score=0.9,
        routing_reason="evaluated decision recommends stopping",
    )
    assert _best_fields(state, SimpleNamespace(baseline_run=None), None) == {
        "best_model_ref": str(winner_path), "best_validation_score": 0.9,
    }
    report = _final_report(state)
    assert "Attempt 1: learning_rate" in report and "improved" in report
    assert "Attempt 2: dropout" in report and "tied" in report
    assert "No tested modification improved" not in report
    worse = state.with_updates(
        experiment_history=[
            state.experiment_history[0].model_copy(update={
                "validation_metrics": StandardMetrics(validation_accuracy=0.6),
            }),
            state.experiment_history[1],
        ],
        best_model_ref=str(baseline_path), best_validation_score=0.7,
    )
    assert "No tested modification improved the baseline; the original trained baseline was retained." in _final_report(worse)


def test_loop_trace_reports_effective_three_attempt_cap(tmp_path: Path) -> None:
    model, data, state, config, output_dir = _small_fixture(tmp_path, max_experiments=5)
    runtime = _Runtime(model, data, config, output_dir, lambda: _tool_client([0]))
    update = _route_node(runtime)(state)
    assert update["routing_decision"] == "continue"
    assert "3 attempts remain" in update["routing_reason"]
    assert "5 attempts remain" not in update["execution_trace"][-1].note


def test_early_stopping_with_no_effect_is_reported_to_the_agents(tmp_path: Path) -> None:
    """Mirrors live run 10d251e88983: early stopping that neither stops nor restores
    an earlier epoch leaves the model unchanged (1 epoch here, so the best is the last)."""
    model, data, state, config, output_dir = _small_fixture(tmp_path, max_experiments=1)
    state = _with_third_proposal(state)  # early_stopping, patience 1, and config trains 1 epoch
    tool_client = _tool_client([2])
    evaluator = _evaluation_client(["stop"])
    result = invoke_improvement_loop(
        state, source_model=model, data=data, config=config, output_dir=output_dir,
        authorized=True, experiment_client_factory=lambda: tool_client,
        evaluation_client_factory=lambda: evaluator,
    )
    final = result.state
    [measured] = final.experiment_history
    assert final.attempted_modifications[0].proposal.kind == "early_stopping"
    assert measured.early_stopping_had_effect is False
    assert measured.epochs_completed == config.epochs
    # The Modification tool turn receives the fact in its ToolMessage...
    tool_payload = json.loads(next(m for m in final.messages if isinstance(m, ToolMessage)).content)
    assert tool_payload["early_stopping"]["had_effect"] is False
    assert tool_payload["early_stopping"]["triggered"] is False
    assert tool_payload["epochs_completed"] == tool_payload["max_epochs"] == config.epochs
    # ...the Evaluation agent's input states it explicitly...
    sent = evaluator.with_structured_output.return_value.invoke.call_args.args[0]
    payload = json.loads(sent[1].content)
    assert payload["completed_experiments"][0]["early_stopping_had_effect"] is False
    assert "early_stopping_had_effect is false" in sent[0].content
    assert any("early stopping was active but had no effect" in finding for finding in final.evaluation_findings)
    # ...and the saved artifact metadata records it.
    metadata = json.loads(Path(measured.model_ref).with_name("metadata.json").read_text())
    assert metadata["early_stopping_status"]["had_effect"] is False
    assert metadata["early_stopping_status"]["best_epoch"] == 1


def test_candidates_without_early_stopping_report_no_status(tmp_path: Path) -> None:
    result, *_ = _run(tmp_path, max_experiments=1, indices=[0], decisions=["stop"])
    [measured] = result.state.experiment_history
    assert measured.early_stopping_had_effect is None
    assert measured.epochs_completed is not None


def test_expired_deadline_skips_training_and_finishes_cleanly(tmp_path: Path) -> None:
    import time

    from neural_network_doctor.graph.improvement_loop import TIME_LIMIT_ERROR

    model, data, state, config, output_dir = _small_fixture(tmp_path)
    tool_client = _tool_client([0])
    events: list[str] = []
    result = invoke_improvement_loop(
        state, source_model=model, data=data, config=config, output_dir=output_dir,
        authorized=True, experiment_client_factory=lambda: tool_client,
        evaluation_client_factory=lambda: _evaluation_client(["stop"]),
        on_event=events.append, deadline=time.monotonic() - 1,
    )
    final = result.state
    assert final.errors.count(TIME_LIMIT_ERROR) == 1
    assert final.current_experiment == 0 and final.experiment_history == []
    assert tool_client.bind_tools.return_value.invoke.call_count == 0  # no LLM call started
    assert final.stage == "finished" and final.routing_decision == "finish"
    assert final.final_report is not None
    assert "experiment: skipped; run time limit reached" in events


def test_final_report_recommends_more_epochs_only_when_baseline_had_not_converged() -> None:
    from neural_network_doctor.utils.metrics import MetricHistory

    objective = OptimizationObjective(metric_name="validation_accuracy", direction="maximize")
    protocol = ExperimentProtocol(
        dataset_ref="fixture", validation_split_ref="split",
        optimization_objective=objective, training_epochs=5,
        random_seed=11, initialization="from_scratch",
    )
    still_learning = DoctorState(
        optimization_objective=objective, experiment_protocol=protocol,
        baseline_metrics=StandardMetrics(validation_accuracy=0.675),
        training_history=MetricHistory(
            training_loss=[2.272, 2.023, 1.816, 1.593, 1.347],
            validation_loss=[2.2, 2.0, 1.8, 1.65, 1.55],
        ),
    )
    report = _final_report(still_learning)
    assert "Recommendation: baseline training loss was still falling" in report
    assert "(15.4% drop)" in report and "5-epoch budget" in report
    levelled = still_learning.with_updates(training_history=MetricHistory(
        training_loss=[0.330, 0.238, 0.155, 0.126, 0.1226],
        validation_loss=[0.309, 0.115, 0.090, 0.078, 0.0695],
    ))
    assert "Recommendation:" not in _final_report(levelled)
