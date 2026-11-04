"""Tests for the Task 2B placeholder LangGraph workflow."""

from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import ValidationError
import pytest

from neural_network_doctor.graph import nodes, workflow
from neural_network_doctor.graph.state import (
    DoctorState,
    ExperimentResult,
    OptimizationObjective,
)


STAGE_ORDER = ["inspection", "diagnosis", "research", "modification", "evaluation"]


def test_graph_compiles_with_doctor_state() -> None:
    graph = workflow.build_doctor_graph()

    assert isinstance(graph, CompiledStateGraph)
    assert graph.builder.state_schema is DoctorState
    assert {"inspection", "diagnosis", "research", "modification", "evaluation"} <= set(
        graph.get_graph().nodes
    )


def test_graph_stream_runs_every_node_in_order() -> None:
    graph = workflow.build_doctor_graph()
    events = list(graph.stream(DoctorState(), stream_mode="updates"))

    assert [next(iter(event)) for event in events] == STAGE_ORDER
    assert [event[name]["stage"] for event, name in zip(events, STAGE_ORDER)] == [
        "inspection", "diagnosis", "research", "modification", "finished"
    ]


@pytest.mark.parametrize(
    ("node", "previous_stage", "new_stage", "trace_name"),
    [
        (nodes.inspection_node, "input", "inspection", "inspection"),
        (nodes.diagnosis_node, "inspection", "diagnosis", "diagnosis"),
        (nodes.research_node, "diagnosis", "research", "research"),
        (nodes.modification_node, "research", "modification", "modification"),
        (nodes.evaluation_node, "modification", "finished", "evaluation"),
    ],
)
def test_placeholder_nodes_return_only_valid_partial_updates(
    node, previous_stage: str, new_stage: str, trace_name: str
) -> None:
    state = DoctorState(stage=previous_stage, model_ref="original.keras")

    update = node(state)

    assert set(update) == {"stage", "messages"}
    assert update["stage"] == new_stage
    assert isinstance(update["messages"][0], SystemMessage)
    assert update["messages"][0].id == f"doctor-demo:{trace_name}"
    assert f"received stage '{previous_stage}'" in update["messages"][0].content
    assert state.stage == previous_stage
    assert state.model_ref == "original.keras"


def test_full_run_exposes_previous_stage_to_each_node() -> None:
    result = workflow.invoke_doctor_graph(DoctorState())

    assert result.stage == "finished"
    assert [message.id for message in result.messages] == [
        f"doctor-demo:{name}" for name in STAGE_ORDER
    ]
    assert [
        f"received stage '{stage}'" in message.content
        for message, stage in zip(
            result.messages,
            ["input", "inspection", "diagnosis", "research", "modification"],
        )
    ] == [True] * 5


def test_input_data_is_preserved_and_no_results_are_fabricated() -> None:
    initial = DoctorState(
        model_ref="baseline.keras",
        architecture_summary="Provided two-layer summary",
        training_history={"validation_loss": [0.8, 0.7]},
        evaluation_metrics={"validation_loss": 0.7},
        dataset_ref="dataset-1",
        dataset_summary="Provided dataset summary",
        optimization_objective=OptimizationObjective(
            metric_name="validation_loss", direction="minimize"
        ),
        baseline_metrics={"validation_loss": 0.7},
        warnings=["Provided warning"],
    )

    result = workflow.invoke_doctor_graph(initial)

    assert result.stage == "finished"
    for name in (
        "model_ref", "architecture_summary", "training_history", "evaluation_metrics",
        "dataset_ref", "dataset_summary", "optimization_objective", "baseline_metrics",
        "warnings",
    ):
        assert getattr(result, name) == getattr(initial, name)
    assert result.diagnosis_findings == []
    assert result.research_evidence == []
    assert result.proposed_modifications == []
    assert result.evaluation_findings == []
    assert result.evaluation_decision is None
    assert result.experiment_history == []
    assert result.current_experiment == 0
    assert result.best_model_ref is None
    assert result.best_validation_score is None
    assert result.final_report is None


def test_messages_accumulate_after_preexisting_conversation() -> None:
    user_message = HumanMessage(content="Investigate my model", id="user-1")
    tool_message = ToolMessage(content="Existing tool result", tool_call_id="call-1", id="tool-1")
    initial = DoctorState(messages=[user_message, tool_message])

    result = workflow.invoke_doctor_graph(initial)

    assert len(result.messages) == 7
    assert [type(message) for message in result.messages[:2]] == [
        HumanMessage, ToolMessage
    ]
    assert [message.content for message in result.messages[:2]] == [
        user_message.content, tool_message.content
    ]
    assert all(isinstance(message, SystemMessage) for message in result.messages[2:])
    assert len(initial.messages) == 2


def test_experiment_history_is_preserved_without_new_entries_or_counter_changes() -> None:
    completed = ExperimentResult(
        experiment_number=1,
        validation_metrics={"validation_accuracy": 0.71},
        model_ref="experiment-1.keras",
    )
    initial = DoctorState(
        current_experiment=1,
        experiment_history=[completed],
        best_model_ref="experiment-1.keras",
        best_validation_score=0.71,
        optimization_objective=OptimizationObjective(
            metric_name="validation_accuracy", direction="maximize"
        ),
    )

    first_result = workflow.invoke_doctor_graph(initial)
    second_result = workflow.invoke_doctor_graph(first_result)

    assert first_result.experiment_history == [completed]
    assert second_result.experiment_history == [completed]
    assert first_result.current_experiment == second_result.current_experiment == 1
    assert second_result.best_model_ref == "experiment-1.keras"
    assert len(second_result.messages) == len(first_result.messages) == 5


def test_reusing_compiled_graph_does_not_leak_state_between_runs() -> None:
    graph = workflow.build_doctor_graph()

    first = workflow.invoke_doctor_graph(DoctorState(model_ref="first.keras"), graph)
    second = workflow.invoke_doctor_graph(DoctorState(model_ref="second.keras"), graph)

    assert first.model_ref == "first.keras"
    assert second.model_ref == "second.keras"
    assert len(first.messages) == len(second.messages) == 5
    assert first.model_dump() | {"model_ref": second.model_ref} == second.model_dump()


@pytest.mark.parametrize(
    "invalid_input",
    [
        {"model_ref": 123},
        {"baseline_metrics": {"validation_accuracy": 1.5}},
        {"current_experiment": 4},
        {"unknown_field": "unexpected"},
    ],
)
def test_invocation_rejects_invalid_inputs(invalid_input: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        workflow.invoke_doctor_graph(invalid_input)


def test_invalid_final_node_update_is_rejected_at_output_boundary(monkeypatch) -> None:
    def invalid_evaluation(_state: DoctorState) -> dict[str, object]:
        return {"max_experiments": 0}

    monkeypatch.setattr(workflow.nodes, "evaluation_node", invalid_evaluation)
    graph = workflow.build_doctor_graph()

    with pytest.raises(ValidationError, match="max_experiments"):
        workflow.invoke_doctor_graph(DoctorState(), graph)


def test_invalid_intermediate_update_is_rejected_before_next_node(monkeypatch) -> None:
    def invalid_research(_state: DoctorState) -> dict[str, object]:
        return {"current_experiment": 4}

    monkeypatch.setattr(workflow.nodes, "research_node", invalid_research)
    graph = workflow.build_doctor_graph()

    with pytest.raises(ValidationError, match="current_experiment cannot exceed"):
        workflow.invoke_doctor_graph(DoctorState(), graph)
