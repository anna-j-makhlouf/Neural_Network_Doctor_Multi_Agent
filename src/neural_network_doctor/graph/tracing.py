"""Execution-trace wrapper for agent nodes in the improvement loop.

``traced_agent_node`` adds one compact trace entry (executed / skipped /
failed) to an agent node's partial update; it never returns a full state
snapshot to LangGraph's reducers and never records the agent's text.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from neural_network_doctor.graph.diagnosis_workflow import (
    DIAGNOSIS_ERROR_PREFIX, INSUFFICIENT_EVIDENCE,
)
from neural_network_doctor.graph.evaluation_workflow import (
    ERROR_PREFIX as EVALUATION_ERROR_PREFIX,
    WARNING_PREFIX as EVALUATION_WARNING_PREFIX,
)
from neural_network_doctor.graph.modification_workflow import (
    ERROR_PREFIX as MODIFICATION_ERROR_PREFIX,
    NO_DIAGNOSIS as MODIFICATION_NO_DIAGNOSIS,
    NO_RESEARCH as MODIFICATION_NO_RESEARCH,
)
from neural_network_doctor.graph.research_workflow import (
    ERROR_PREFIX as RESEARCH_ERROR_PREFIX,
    NO_DIAGNOSIS as RESEARCH_NO_DIAGNOSIS,
    NO_SOURCES as RESEARCH_NO_SOURCES,
    NO_RETRIEVED_SOURCES,
    NO_TOOL_CALL, NO_RETRIEVAL_TOOL,
)
from neural_network_doctor.graph.state import DoctorState, ExecutionTrace


AgentName = Literal["diagnosis", "research", "modification", "evaluation"]
AgentNode = Callable[[DoctorState], dict[str, object]]
MAX_TRACE_ENTRIES = 24


def _has_value(update: dict[str, object], key: str, value: str) -> bool:
    entries = update.get(key, ())
    return isinstance(entries, (list, tuple)) and value in entries


def _has_prefix(update: dict[str, object], key: str, prefix: str) -> bool:
    entries = update.get(key, ())
    return isinstance(entries, (list, tuple)) and any(
        isinstance(entry, str) and entry.startswith(prefix) for entry in entries
    )


def stage_outcome(name: AgentName, update: dict[str, object]) -> tuple[str, str]:
    """Classify the actual isolated-node result without recording its contents."""
    error_prefix = {
        "diagnosis": DIAGNOSIS_ERROR_PREFIX,
        "research": RESEARCH_ERROR_PREFIX,
        "modification": MODIFICATION_ERROR_PREFIX,
        "evaluation": EVALUATION_ERROR_PREFIX,
    }[name]
    if _has_prefix(update, "errors", error_prefix):
        return "failed", "sanitized stage error recorded"
    if name == "diagnosis" and _has_value(update, "warnings", INSUFFICIENT_EVIDENCE):
        return "skipped", "no measured diagnostic evidence"
    if name == "research":
        if _has_value(update, "warnings", RESEARCH_NO_DIAGNOSIS):
            return "skipped", "no diagnosis findings"
        if _has_value(update, "warnings", RESEARCH_NO_SOURCES):
            return "skipped", "no supplied research sources"
        if _has_value(update, "warnings", NO_RETRIEVED_SOURCES):
            return "skipped", "no relevant retrieved research sources"
        if _has_value(update, "warnings", NO_TOOL_CALL):
            return "skipped", "research did not request a tool"
        if _has_value(update, "warnings", NO_RETRIEVAL_TOOL):
            return "skipped", "research did not request retrieval"
    if name == "modification":
        if _has_value(update, "warnings", MODIFICATION_NO_DIAGNOSIS):
            return "skipped", "no diagnosis findings"
        if _has_value(update, "warnings", MODIFICATION_NO_RESEARCH):
            return "skipped", "no validated research evidence"
    if name == "evaluation" and _has_prefix(
        update, "warnings", EVALUATION_WARNING_PREFIX
    ):
        return "skipped", "no comparable completed measurements"
    return "executed", "validated stage output recorded"


def traced_agent_node(name: AgentName, node: AgentNode) -> AgentNode:
    def run(state: DoctorState) -> dict[str, object]:
        # The isolated node validates its own partial update against DoctorState.
        update = node(state)
        status, reason = stage_outcome(name, update)
        next_stage = update.get("stage", state.stage)
        entry = ExecutionTrace(
            node=name,
            received_stage=state.stage,
            note=f"{status}: {reason}; stage {state.stage} -> {next_stage}.",
        )
        traced_update = {
            **update,
            "execution_trace": [
                *state.execution_trace,
                entry,
            ][-MAX_TRACE_ENTRIES:],
        }
        state.with_updates(**traced_update)
        return traced_update

    return run
