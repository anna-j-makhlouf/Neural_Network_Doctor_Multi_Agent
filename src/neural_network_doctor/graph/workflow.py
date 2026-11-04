"""Minimal LangGraph orchestration for the Task 2B placeholder workflow."""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from neural_network_doctor.graph import nodes
from neural_network_doctor.graph.state import DoctorState


def build_doctor_graph() -> CompiledStateGraph:
    """Compile the five-stage placeholder workflow using ``DoctorState``."""
    builder = StateGraph(DoctorState)
    builder.add_node("inspection", nodes.inspection_node)
    builder.add_node("diagnosis", nodes.diagnosis_node)
    builder.add_node("research", nodes.research_node)
    builder.add_node("modification", nodes.modification_node)
    builder.add_node("evaluation", nodes.evaluation_node)

    builder.add_edge(START, "inspection")
    builder.add_edge("inspection", "diagnosis")
    builder.add_edge("diagnosis", "research")
    builder.add_edge("research", "modification")
    builder.add_edge("modification", "evaluation")
    builder.add_edge("evaluation", END)
    return builder.compile()


def invoke_doctor_graph(
    initial_state: DoctorState | dict[str, object],
    graph: CompiledStateGraph | None = None,
) -> DoctorState:
    """Validate input and output around LangGraph's partial-update execution.

    LangGraph validates Pydantic state when a node receives it, but the last
    node's update is not revalidated before ``invoke`` returns. This boundary
    also rejects invalid input even when a graph might ignore extra keys.
    """
    input_values = (
        initial_state.model_dump(mode="python")
        if isinstance(initial_state, DoctorState)
        else initial_state
    )
    validated_input = DoctorState.model_validate(input_values)
    result = (graph if graph is not None else build_doctor_graph()).invoke(validated_input)
    return DoctorState.model_validate(result)
