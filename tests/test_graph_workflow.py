"""DoctorState reducers and the validated invocation boundary, via a placeholder graph."""

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import ValidationError
import pytest

import placeholder_graph as workflow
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
        (workflow.inspection_node, "input", "inspection", "inspection"),
        (workflow.diagnosis_node, "inspection", "diagnosis", "diagnosis"),
        (workflow.research_node, "diagnosis", "research", "research"),
        (workflow.modification_node, "research", "modification", "modification"),
        (workflow.evaluation_node, "modification", "finished", "evaluation"),
    ],
)
def test_placeholder_nodes_return_only_valid_partial_updates(
    node, previous_stage: str, new_stage: str, trace_name: str
) -> None:
    state = DoctorState(stage=previous_stage, model_ref="original.keras")

    update = node(state)

    assert set(update) == {"stage", "execution_trace"}
    assert update["stage"] == new_stage
    assert update["execution_trace"][-1].node == trace_name
    assert update["execution_trace"][-1].received_stage == previous_stage
    assert state.stage == previous_stage
    assert state.model_ref == "original.keras"


def test_full_run_exposes_previous_stage_to_each_node() -> None:
    result = workflow.invoke_doctor_graph(DoctorState())

    assert result.stage == "finished"
    assert [entry.node for entry in result.execution_trace] == STAGE_ORDER
    assert [entry.received_stage for entry in result.execution_trace] == [
        "input", "inspection", "diagnosis", "research", "modification"
    ]
    assert result.messages == []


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

    assert len(result.messages) == 2
    assert [type(message) for message in result.messages] == [
        HumanMessage, ToolMessage
    ]
    assert [message.content for message in result.messages] == [
        user_message.content, tool_message.content
    ]
    assert len(result.execution_trace) == 5
    assert len(initial.messages) == 2


def test_trace_json_round_trip_and_repeated_run_reset() -> None:
    initial = DoctorState(messages=[HumanMessage(content="Please inspect", id="user-1")])
    first = workflow.invoke_doctor_graph(initial)
    restored = DoctorState.model_validate_json(first.model_dump_json())
    second = workflow.invoke_doctor_graph(restored)

    assert restored == first
    assert [entry.node for entry in second.execution_trace] == STAGE_ORDER
    assert len(second.execution_trace) == 5
    assert second.execution_trace[0].received_stage == "finished"
    assert len(second.messages) == 1
    assert isinstance(second.messages[0], HumanMessage)


def test_repeated_placeholder_node_keeps_one_logical_trace_entry() -> None:
    inspected = DoctorState().with_updates(**workflow.inspection_node(DoctorState()))
    diagnosed = inspected.with_updates(**workflow.diagnosis_node(inspected))
    repeated = diagnosed.with_updates(**workflow.diagnosis_node(diagnosed))
    assert [entry.node for entry in repeated.execution_trace] == ["inspection", "diagnosis"]
    assert repeated.execution_trace == diagnosed.execution_trace


def test_messages_still_use_add_messages_reducer() -> None:
    graph = StateGraph(DoctorState)
    graph.add_node("reply", lambda _state: {"messages": [AIMessage(content="Done", id="reply-1")]})
    graph.add_edge(START, "reply")
    graph.add_edge("reply", END)
    initial = DoctorState(messages=[HumanMessage(content="Inspect", id="user-1")])
    output = DoctorState.model_validate(graph.compile().invoke(initial))
    assert [type(message) for message in output.messages] == [HumanMessage, AIMessage]
    assert output.execution_trace == []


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
    assert len(second_result.execution_trace) == len(first_result.execution_trace) == 5
    assert second_result.messages == first_result.messages == []


def test_reusing_compiled_graph_does_not_leak_state_between_runs() -> None:
    graph = workflow.build_doctor_graph()

    first = workflow.invoke_doctor_graph(DoctorState(model_ref="first.keras"), graph)
    second = workflow.invoke_doctor_graph(DoctorState(model_ref="second.keras"), graph)

    assert first.model_ref == "first.keras"
    assert second.model_ref == "second.keras"
    assert len(first.execution_trace) == len(second.execution_trace) == 5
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

    monkeypatch.setattr(workflow, "evaluation_node", invalid_evaluation)
    graph = workflow.build_doctor_graph()

    with pytest.raises(ValidationError, match="max_experiments"):
        workflow.invoke_doctor_graph(DoctorState(), graph)


def test_invalid_intermediate_update_is_rejected_before_next_node(monkeypatch) -> None:
    def invalid_research(_state: DoctorState) -> dict[str, object]:
        return {"current_experiment": 4}

    monkeypatch.setattr(workflow, "research_node", invalid_research)
    graph = workflow.build_doctor_graph()

    with pytest.raises(ValidationError, match="current_experiment cannot exceed"):
        workflow.invoke_doctor_graph(DoctorState(), graph)
