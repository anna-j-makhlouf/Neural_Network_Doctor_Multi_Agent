"""Deterministic placeholder nodes for the Task 2B graph demonstration."""

from __future__ import annotations

from neural_network_doctor.graph.state import DoctorState, ExecutionTrace


def _placeholder_update(
    state: DoctorState, *, stage: str, trace_name: str, note: str
) -> dict[str, object]:
    """Validate the proposed state, then return only the changed graph fields."""
    entry = ExecutionTrace(node=trace_name, received_stage=state.stage, note=note)
    # Inspection starts a fresh run. A retry of the latest node keeps one
    # logical stage record; all updates replace the complete trace list.
    if trace_name == "inspection":
        trace = [entry]
    elif state.execution_trace and state.execution_trace[-1].node == trace_name:
        trace = state.execution_trace
    else:
        trace = [*state.execution_trace, entry]
    state.with_updates(stage=stage, execution_trace=trace)
    return {"stage": stage, "execution_trace": trace}


def inspection_node(state: DoctorState) -> dict[str, object]:
    """Record that inspection will be implemented in a later task."""
    return _placeholder_update(
        state,
        stage="inspection",
        trace_name="inspection",
        note="model inspection is not implemented yet",
    )


def diagnosis_node(state: DoctorState) -> dict[str, object]:
    """Record that diagnosis requires the future Diagnosis Agent."""
    return _placeholder_update(
        state,
        stage="diagnosis",
        trace_name="diagnosis",
        note="actual diagnosis requires the future Diagnosis Agent",
    )


def research_node(state: DoctorState) -> dict[str, object]:
    """Record that no evidence has been retrieved yet."""
    return _placeholder_update(
        state,
        stage="research",
        trace_name="research",
        note="research retrieval is not implemented yet",
    )


def modification_node(state: DoctorState) -> dict[str, object]:
    """Record that no model changes have been proposed or applied."""
    return _placeholder_update(
        state,
        stage="modification",
        trace_name="modification",
        note="model modification is not implemented yet",
    )


def evaluation_node(state: DoctorState) -> dict[str, object]:
    """Finish the placeholder workflow without producing experiment results."""
    return _placeholder_update(
        state,
        stage="finished",
        trace_name="evaluation",
        note="training and evaluation were not performed",
    )
