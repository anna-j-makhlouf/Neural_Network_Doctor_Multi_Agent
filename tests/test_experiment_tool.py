"""Opt-in Modification tool calling runs at most one measured Keras experiment."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
import tensorflow as tf
from langchain_core.messages import AIMessage, ToolMessage
from pydantic import ValidationError

from neural_network_doctor.agents.modification import validate_modification_report
from neural_network_doctor.graph.state import (
    DiagnosisFinding, DoctorState, OptimizationObjective, ResearchEvidence,
)
from neural_network_doctor.tools.model_inspection import inspect_model
from neural_network_doctor.tools.model_training import TrainingConfig
from neural_network_doctor.tools.training_data import prepare_training_data
from neural_network_doctor.tools.agent_tools import (
    OBSERVATION_TOOL, RETRIEVAL_TOOL, build_agent_tool_registry,
)
from neural_network_doctor.tools.experiment_tool import (
    EXPERIMENT_TOOL, ExperimentToolArguments, ExperimentToolContext,
)
from neural_network_doctor.tools.tool_execution import ToolExecutionError, execute_tool_calls
from neural_network_doctor.graph.experiment_tool_workflow import (
    execute_experiment_tool_call, invoke_experiment_tool_session,
)


def _fixture():
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(4,)),
        tf.keras.layers.Dense(6, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ], name="experiment_tool_fixture")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
        loss="binary_crossentropy", metrics=["accuracy"],
    )
    axis = np.linspace(-1, 1, 32, dtype=np.float32)
    features = np.column_stack((axis, axis * axis, np.sin(axis), np.cos(axis))).astype(np.float32)
    labels = (axis > 0).astype(np.int64)
    data = prepare_training_data(features, labels, seed=11, dataset_ref="experiment-tool-fixture")
    objective = OptimizationObjective(metric_name="validation_accuracy", direction="maximize")
    issue = "Possible optimization issue"
    state = DoctorState(
        model_ref="in-memory-template",
        architecture_summary=inspect_model(model).architecture_summary,
        dataset_ref=data.dataset_ref,
        optimization_objective=objective,
        diagnosis_findings=[DiagnosisFinding(issue=issue, evidence="A local test hypothesis.")],
        research_evidence=[ResearchEvidence(
            source="local_fixture",
            recommendation=f"For {issue}: Consider testing learning rate as an experiment.",
        )],
    )
    _, proposals = validate_modification_report({
        "proposals": [{
            "kind": "learning_rate", "parameters": {"value": 0.003},
            "rationale": "Test one supported change under a fixed protocol.",
            "research_evidence_index": 0,
        }],
        "summary": "One controlled trial is proposed.",
    }, state)
    state = state.with_updates(proposed_modifications=proposals)
    config = TrainingConfig(
        epochs=1, batch_size=8, seed=11, dataset_ref=data.dataset_ref,
        validation_split_ref=data.validation_split_ref, objective=objective,
        initialization="from_scratch", shuffle=False, deterministic=False,
    )
    return model, data, state, config


def _request(*, name: str = "run_verified_experiment", args: dict | None = None,
             identifier: str | None = "experiment_call_001") -> AIMessage:
    return AIMessage(
        content=[{"type": "text", "text": "Request the approved experiment."}],
        tool_calls=[{
            "name": name, "args": {"proposal_index": 0} if args is None else args,
            "id": identifier, "type": "tool_call",
        }],
    )


def _client(message: AIMessage):
    client = MagicMock()
    client.bind_tools.return_value.invoke.return_value = message
    return client


def _context(tmp_path: Path, *, state: DoctorState | None = None):
    model, data, initial_state, config = _fixture()
    return ExperimentToolContext(
        state=initial_state if state is None else state,
        source_model=model, data=data, config=config,
        output_dir=tmp_path / "artifacts",
    )


def _invoke(context: ExperimentToolContext, response: AIMessage):
    client = _client(response)
    result = invoke_experiment_tool_session(
        context, client_factory=lambda: client, enabled=True,
    )
    return result, client


def test_registry_preserves_default_permissions_and_adds_only_one_opt_in_tool(
    tmp_path: Path,
) -> None:
    context = _context(tmp_path)
    retriever = lambda state: ()
    ordinary = build_agent_tool_registry(context.state, retriever)
    assert [item.name for item in ordinary["diagnosis"]] == [OBSERVATION_TOOL]
    assert {item.name for item in ordinary["research"]} == {RETRIEVAL_TOOL, OBSERVATION_TOOL}
    assert ordinary["modification"] == ordinary["evaluation"] == ()

    authorized = build_agent_tool_registry(
        context.state, retriever, experiment_context=context,
    )
    all_names = {item.name for group in authorized.values() for item in group}
    assert all_names == {RETRIEVAL_TOOL, OBSERVATION_TOOL, EXPERIMENT_TOOL}
    assert [item.name for item in authorized["modification"]] == [EXPERIMENT_TOOL]
    assert [item.name for item in authorized["diagnosis"]] == [OBSERVATION_TOOL]
    assert {item.name for item in authorized["research"]} == {RETRIEVAL_TOOL, OBSERVATION_TOOL}
    assert authorized["evaluation"] == ()
    for agent in ("research", "diagnosis", "evaluation"):
        with pytest.raises(ToolExecutionError) as error:
            execute_experiment_tool_call(_request(), agent=agent, registry=authorized)
        assert error.value.code == "unauthorized_tool"
    with pytest.raises(ToolExecutionError) as error:
        execute_tool_calls(_request(), agent="modification", registry=authorized)
    assert error.value.code == "stateful_tool"
    assert not context.tool_used
    assert not context.output_dir.exists()


def test_experiment_executor_rejects_non_modification_agent_even_if_registry_is_misconfigured(
    tmp_path: Path,
) -> None:
    context = _context(tmp_path)
    registry = build_agent_tool_registry(
        context.state, lambda state: (), experiment_context=context,
    )
    registry["research"] = (*registry["research"], *registry["modification"])
    with pytest.raises(ToolExecutionError) as error:
        execute_experiment_tool_call(_request(), agent="research", registry=registry)
    assert error.value.code == "unauthorized_tool"
    assert not context.tool_used
    assert not context.output_dir.exists()


@pytest.mark.parametrize("arguments", [
    {"proposal_index": -1}, {"proposal_index": 3},
    {"proposal_index": True}, {"proposal_index": 0, "epochs": 99},
    {}, {"proposal_index": "0"},
])
def test_experiment_tool_arguments_are_strict(arguments: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ExperimentToolArguments.model_validate(arguments)


def test_valid_ai_tool_call_trains_one_real_experiment_and_records_matching_message(
    tmp_path: Path,
) -> None:
    context = _context(tmp_path)
    source_weights = [weight.copy() for weight in context.source_model.get_weights()]
    request = _request()
    result, client = _invoke(context, request)
    assert client.bind_tools.call_count == 1
    assert isinstance(result.request, AIMessage) and result.request is request
    assert isinstance(result.tool_message, ToolMessage)
    assert result.tool_message.tool_call_id == request.tool_calls[0]["id"]
    assert result.tool_message.name == EXPERIMENT_TOOL
    payload = json.loads(result.tool_message.content)
    assert payload["status"] == "completed"
    assert payload["experiment_number"] == 1
    assert payload["modification"] == "learning_rate"
    assert payload["attempts_remaining"] == 2
    assert result.outcome is not None and result.outcome.candidate is not None
    assert payload["baseline_validation_accuracy"] == result.outcome.baseline.metrics.validation_accuracy
    assert payload["candidate_validation_accuracy"] == result.outcome.candidate.metrics.validation_accuracy
    assert payload["outcome"] == result.outcome.assessment.comparisons[0].outcome
    assert result.state.experiment_history[0].validation_metrics == result.outcome.candidate.metrics
    assert result.state.baseline_metrics == result.outcome.baseline.metrics
    assert result.state.current_experiment == 1
    assert len(result.state.experiment_history) == 1
    assert result.state.failed_experiments == []
    assert result.state.messages[-2:] == [request, result.tool_message]
    assert DoctorState.model_validate_json(result.state.model_dump_json()) == result.state
    for run in (result.outcome.baseline, result.outcome.candidate):
        assert Path(run.model_ref).is_file()
        assert Path(run.model_ref).with_name("metadata.json").is_file()
    assert all(np.array_equal(before, after) for before, after in zip(
        source_weights, context.source_model.get_weights()
    ))
    assert str(tmp_path) not in result.tool_message.content
    assert "model_ref" not in payload and "training_history" not in payload


def test_session_is_single_use_after_success(tmp_path: Path) -> None:
    context = _context(tmp_path)
    client = _client(_request())
    result = invoke_experiment_tool_session(context, client_factory=lambda: client, enabled=True)
    assert result.state.current_experiment == 1
    with pytest.raises(ToolExecutionError):
        invoke_experiment_tool_session(context, client_factory=lambda: client, enabled=True)
    assert client.bind_tools.return_value.invoke.call_count == 1


@pytest.mark.parametrize("message", [
    _request(name="run_shell"),
    _request(name=RETRIEVAL_TOOL),
    _request(args={"proposal_index": 1}),
    _request(args={"proposal_index": True}),
    _request(args={"proposal_index": 0, "output_dir": "/private"}),
    _request(identifier=None),
    AIMessage(content=[{"type": "text", "text": "x" * 17_000}], tool_calls=[
        {"name": EXPERIMENT_TOOL, "args": {"proposal_index": 0}, "id": "a", "type": "tool_call"},
    ]),
    AIMessage(content=[{"type": "executable_code", "code": "print(1)"}], tool_calls=[
        {"name": EXPERIMENT_TOOL, "args": {"proposal_index": 0}, "id": "a", "type": "tool_call"},
    ]),
    AIMessage(content="", tool_calls=[
        {"name": EXPERIMENT_TOOL, "args": {"proposal_index": 0}, "id": "a", "type": "tool_call"},
        {"name": EXPERIMENT_TOOL, "args": {"proposal_index": 0}, "id": "b", "type": "tool_call"},
    ]),
    AIMessage(content="", tool_calls=[
        {"name": EXPERIMENT_TOOL, "args": {"proposal_index": 0}, "id": "same", "type": "tool_call"},
        {"name": EXPERIMENT_TOOL, "args": {"proposal_index": 0}, "id": "same", "type": "tool_call"},
    ]),
    AIMessage(content="", invalid_tool_calls=[{
        "name": EXPERIMENT_TOOL, "args": "{bad", "id": "bad", "error": "parse failed",
    }]),
])
def test_invalid_requests_never_train_and_consume_session(
    tmp_path: Path, message: AIMessage,
) -> None:
    context = _context(tmp_path)
    client = _client(message)
    with pytest.raises(ToolExecutionError):
        invoke_experiment_tool_session(context, client_factory=lambda: client, enabled=True)
    assert not context.output_dir.exists()
    with pytest.raises(ToolExecutionError):
        invoke_experiment_tool_session(context, client_factory=lambda: client, enabled=True)
    assert client.bind_tools.return_value.invoke.call_count == 1


def test_disabled_session_does_not_bind_model_or_train(tmp_path: Path) -> None:
    context = _context(tmp_path)
    client = _client(_request())
    with pytest.raises(ToolExecutionError):
        invoke_experiment_tool_session(context, client_factory=lambda: client)
    client.bind_tools.assert_not_called()
    assert not context.output_dir.exists()


def test_invalid_stored_proposal_is_rejected_before_any_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    model, data, state, config = _fixture()
    invalid = state.proposed_modifications[0].model_copy(
        update={"parameters": {"value": -0.1}},
    )
    context = ExperimentToolContext(
        state=state.with_updates(proposed_modifications=[invalid]),
        source_model=model, data=data, config=config, output_dir=tmp_path / "artifacts",
    )
    fit_calls: list[int] = []

    def forbidden_fit(*args, **kwargs):
        fit_calls.append(1)
        raise AssertionError("Invalid proposal must be rejected before fit")

    monkeypatch.setattr(tf.keras.Model, "fit", forbidden_fit)
    result, _ = _invoke(context, _request())
    payload = json.loads(result.tool_message.content)
    assert payload["status"] == "failed"
    assert payload["candidate_validation_accuracy"] is None
    assert result.outcome is None and result.state.current_experiment == 0
    assert fit_calls == []
    assert not context.output_dir.exists()


@pytest.mark.parametrize("changes", [
    {"proposed_modifications": []},
    {"current_experiment": 1, "max_experiments": 1},
])
def test_unready_or_exhausted_state_cannot_reach_model_or_training(
    tmp_path: Path, changes: dict[str, object],
) -> None:
    context = _context(tmp_path)
    context.state = context.state.with_updates(**changes)
    client = _client(_request())
    with pytest.raises(ToolExecutionError) as error:
        invoke_experiment_tool_session(context, client_factory=lambda: client, enabled=True)
    assert error.value.code == "not_ready"
    client.bind_tools.assert_not_called()
    assert not context.output_dir.exists()


def test_failed_candidate_is_returned_without_fabricating_measurements(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neural_network_doctor.tools.model_training as training_engine
    from neural_network_doctor.tools.training_persistence import TrainingPersistenceError

    actual_save = training_engine.save_training_artifact

    def save_or_fail(model, metadata, *, output_dir, run_id):
        if run_id.startswith("experiment-"):
            raise TrainingPersistenceError("private failure detail")
        return actual_save(model, metadata, output_dir=output_dir, run_id=run_id)

    monkeypatch.setattr(training_engine, "save_training_artifact", save_or_fail)
    context = _context(tmp_path)
    result, _ = _invoke(context, _request())
    payload = json.loads(result.tool_message.content)
    assert payload["status"] == "failed"
    assert result.state.current_experiment == 1
    assert result.state.experiment_history == []
    assert len(result.state.failed_experiments) == 1
    assert result.outcome is not None and result.outcome.candidate is None
    assert "candidate_validation_accuracy" not in payload or payload["candidate_validation_accuracy"] is None
    assert "private failure detail" not in result.tool_message.content
    with pytest.raises(ToolExecutionError):
        invoke_experiment_tool_session(context, client_factory=lambda: _client(_request()), enabled=True)


def test_provider_failure_never_trains_or_retries(tmp_path: Path) -> None:
    context = _context(tmp_path)
    client = MagicMock()
    client.bind_tools.return_value.invoke.side_effect = RuntimeError("secret provider payload")
    with pytest.raises(Exception) as error:
        invoke_experiment_tool_session(context, client_factory=lambda: client, enabled=True)
    assert "secret provider payload" not in str(error.value)
    assert client.bind_tools.return_value.invoke.call_count == 1
    assert not context.output_dir.exists()
    with pytest.raises(ToolExecutionError):
        invoke_experiment_tool_session(context, client_factory=lambda: client, enabled=True)
