"""Deterministic continue/finish edges for validated experiment state.

This graph records readiness or a safe finish. It never starts a training job,
reuses a tool session, changes an attempt count, or invents an evaluation.
"""

from __future__ import annotations

from typing import Literal

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from neural_network_doctor.agents.evaluation import EvaluationEvidenceError, assess_evaluation
from neural_network_doctor.agents.modification import (
    validate_modification_input, validate_modification_report,
)
from neural_network_doctor.graph.state import DoctorState, ExecutionTrace
from neural_network_doctor.graph.experiments import blocking_errors
from neural_network_doctor.graph.workflow import invoke_doctor_graph


Route = Literal["continue", "finish"]
MAX_ROUTING_TRACE_ENTRIES = 24


def usable_proposal_indices(state: DoctorState) -> tuple[int, ...]:
    """Recheck state proposals against Task 6 grounding and parameter rules."""
    try:
        validate_modification_input(state)
    except (TypeError, ValueError):
        return ()
    indices: list[int] = []
    for index, proposal in enumerate(state.proposed_modifications[:3]):
        try:
            _, checked = validate_modification_report({
                "proposals": [proposal.model_dump(mode="python")],
                "summary": "A controlled experiment is proposed.",
            }, state)
            if checked == [proposal]:
                indices.append(index)
        except (TypeError, ValueError):
            continue
    return tuple(indices)


def _usable_proposal(state: DoctorState) -> bool:
    return bool(usable_proposal_indices(state))


def routing_choice(state: DoctorState) -> tuple[Route, str]:
    """Choose a route using Python facts; never trust a lone continue label."""
    if type(state) is not DoctorState:
        raise TypeError("Routing requires validated DoctorState.")
    state = DoctorState.model_validate_json(state.model_dump_json(warnings="error"))
    if state.stage == "finished":
        return "finish", "workflow is already finished"
    if state.current_experiment >= state.max_experiments:
        return "finish", "experiment attempt budget exhausted"
    if blocking_errors(state):
        return "finish", "blocking errors are recorded"
    resolved = {
        item.experiment_number for item in state.experiment_history
    } | {
        item.experiment_number for item in state.failed_experiments
    }
    if any(number not in resolved for number in range(1, state.current_experiment + 1)):
        return "finish", "an earlier experiment attempt is unresolved"
    if (
        state.optimization_objective is None or state.dataset_ref is None
        or state.model_ref is None or state.architecture_summary is None
        or not state.diagnosis_findings or not state.research_evidence
    ):
        return "finish", "required model, objective, or grounding evidence is missing"
    if not state.proposed_modifications and state.modification_summary is not None and state.experiment_history:
        return "finish", "the Modification agent found no further experiment worth testing"
    if not _usable_proposal(state):
        return "finish", "no usable validated modification proposal is available"
    if state.current_experiment == 0:
        if state.evaluation_decision is not None:
            return "finish", "an evaluation decision cannot authorize a first experiment"
        if state.experiment_history or state.failed_experiments:
            return "finish", "first-experiment state contains incompatible prior results"
        has_baseline = any(item is not None for item in (
            state.baseline_metrics, state.baseline_protocol, state.experiment_protocol,
        ))
        if has_baseline:
            if (state.baseline_metrics is None or state.baseline_protocol is None
                    or state.experiment_protocol is None
                    or state.baseline_protocol != state.experiment_protocol
                    or state.baseline_protocol.optimization_objective != state.optimization_objective
                    or getattr(state.baseline_metrics, state.optimization_objective.metric_name) is None):
                return "finish", "first-experiment baseline is incomplete or incompatible"
        return "continue", f"validated first proposal is ready; {state.max_experiments} attempts remain"
    if state.evaluation_decision == "stop":
        return "finish", "evaluated decision recommends stopping"
    if state.evaluation_decision != "continue":
        return "finish", "validated evaluation decision is unavailable"
    if not state.experiment_history and not state.failed_experiments:
        return "finish", "no resolved experiment is available"
    try:
        assessment = assess_evaluation(state)
    except EvaluationEvidenceError:
        return "finish", "completed results or protocols are not comparable"
    if assessment.remaining_attempts <= 0:
        return "finish", "experiment attempt budget exhausted"
    return "continue", f"evaluated continuation is ready; {assessment.remaining_attempts} attempts remain"


def decide_next_route(state: DoctorState) -> Route:
    """LangGraph conditional-edge selector."""
    return routing_choice(state)[0]


def _branch_node(decision: Route):
    def run(state: DoctorState) -> dict[str, object]:
        actual, reason = routing_choice(state)
        if actual != decision:
            raise ValueError("Routing state changed between edge selection and branch execution.")
        trace = [*state.execution_trace, ExecutionTrace(
            node="routing", received_stage=state.stage,
            note=f"{decision}: {reason}.",
        )][-MAX_ROUTING_TRACE_ENTRIES:]
        update: dict[str, object] = {
            "routing_decision": decision, "routing_reason": reason,
            "execution_trace": trace,
        }
        if decision == "finish":
            update["stage"] = "finished"
        state.with_updates(**update)
        return update
    return run


def add_routing_branches(builder: StateGraph, source: str) -> None:
    """Attach the same two terminal branches after an existing graph node."""
    builder.add_node("routing_continue", _branch_node("continue"))
    builder.add_node("routing_finish", _branch_node("finish"))
    builder.add_conditional_edges(source, decide_next_route, {
        "continue": "routing_continue", "finish": "routing_finish",
    })
    builder.add_edge("routing_continue", END)
    builder.add_edge("routing_finish", END)


def build_conditional_routing_graph() -> CompiledStateGraph:
    """Compile the routing boundary for an already validated workflow state."""
    builder = StateGraph(DoctorState)
    builder.add_node("routing_input", lambda state: {})
    builder.add_edge(START, "routing_input")
    add_routing_branches(builder, "routing_input")
    return builder.compile()


def invoke_conditional_routing_graph(initial_state: DoctorState | dict[str, object]) -> DoctorState:
    """Validate both graph boundaries and return its recorded branch decision."""
    return invoke_doctor_graph(initial_state, build_conditional_routing_graph())
