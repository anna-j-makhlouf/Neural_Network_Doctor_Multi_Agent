"""Deterministic placeholder nodes for the Task 2B graph demonstration."""

from __future__ import annotations

from langchain_core.messages import SystemMessage

from neural_network_doctor.graph.state import DoctorState


def _placeholder_update(
    state: DoctorState, *, stage: str, trace_name: str, note: str
) -> dict[str, object]:
    """Validate the proposed state, then return only the changed graph fields."""
    message = SystemMessage(
        content=(
            f"[Task 2B placeholder] {trace_name} received stage "
            f"'{state.stage}': {note}"
        ),
        id=f"doctor-demo:{trace_name}",
    )
    state.with_updates(stage=stage, messages=[*state.messages, message])
    return {"stage": stage, "messages": [message]}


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
