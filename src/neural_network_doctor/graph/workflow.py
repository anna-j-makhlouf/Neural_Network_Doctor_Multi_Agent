"""Validated invocation boundary shared by the per-agent graphs."""

from __future__ import annotations

from langgraph.graph.state import CompiledStateGraph

from neural_network_doctor.graph.state import DoctorState


def invoke_doctor_graph(
    initial_state: DoctorState | dict[str, object],
    graph: CompiledStateGraph,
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
    return DoctorState.model_validate(graph.invoke(validated_input))
