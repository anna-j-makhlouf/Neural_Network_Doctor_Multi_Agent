"""Explicitly authorized, bounded LangGraph improvement loop.

Agents may provide validated proposals and qualitative evaluation. Python owns
the experiment tool, measurements, proposal identity, routing, and best model.
Every tool request receives a fresh one-use context; Task 14's first-experiment
contract remains unchanged and later candidates use its safe continuation path.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

import tensorflow as tf
from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph

from neural_network_doctor.agents.research import ResearchSource
from neural_network_doctor.graph.conditional_routing import (
    invoke_conditional_routing_graph, usable_proposal_indices,
)
from neural_network_doctor.graph.diagnosis_workflow import make_diagnosis_node
from neural_network_doctor.graph.evaluation_workflow import make_evaluation_node
from neural_network_doctor.graph.experiment_tool_workflow import invoke_experiment_tool_session
from neural_network_doctor.graph.integrated_workflow import _traced
from neural_network_doctor.graph.modification_workflow import make_modification_node
from neural_network_doctor.graph.research_workflow import make_research_node
from neural_network_doctor.graph.state import (
    AttemptedModification, DoctorState, ExecutionTrace,
)
from neural_network_doctor.tools.experiment_tool import (
    ContinuedExperimentToolContext, ExperimentToolContext,
)
from neural_network_doctor.tools.model_training import TrainingConfig, TrainingRun
from neural_network_doctor.tools.tool_execution import ToolExecutionError
from neural_network_doctor.tools.training_data import PreparedTrainingData


MAX_LOOP_ATTEMPTS = 3
MAX_LOOP_TRACE_ENTRIES = 24


class ImprovementLoopError(ValueError):
    """A safe configuration or execution-boundary failure."""


@dataclass(frozen=True)
class LoopAttempt:
    experiment_number: int
    proposal_index: int
    modification: str
    status: str
    tool_call_id: str | None
    model_ref: str | None


@dataclass(frozen=True)
class LoopRoute:
    decision: str
    reason: str


@dataclass(frozen=True)
class ImprovementLoopResult:
    state: DoctorState
    attempts: tuple[LoopAttempt, ...]
    route_history: tuple[LoopRoute, ...]
    baseline_run: TrainingRun | None


@dataclass
class _Runtime:
    source_model: tf.keras.Model
    data: PreparedTrainingData
    config: TrainingConfig
    output_dir: Path
    experiment_client_factory: Callable[[], BaseChatModel]
    attempts: list[LoopAttempt] = field(default_factory=list)
    routes: list[LoopRoute] = field(default_factory=list)
    baseline_run: TrainingRun | None = None


def _signature(proposal: object) -> tuple[object, ...]:
    return (proposal.kind, tuple(sorted(proposal.parameters.items())))


def _available_indices(state: DoctorState) -> tuple[int, ...]:
    attempted = {_signature(item.proposal) for item in state.attempted_modifications}
    seen: set[tuple[object, ...]] = set()
    indices: list[int] = []
    for index in usable_proposal_indices(state):
        signature = _signature(state.proposed_modifications[index])
        if signature not in attempted and signature not in seen:
            indices.append(index)
            seen.add(signature)
    return tuple(indices)


def _state_changes(before: DoctorState, after: DoctorState) -> dict[str, object]:
    """Return only changed fields; LangGraph's message reducer gets new pairs."""
    changes = {
        name: getattr(after, name)
        for name in DoctorState.model_fields
        if name not in ("messages", "execution_trace")
        and getattr(before, name) != getattr(after, name)
    }
    return changes


def _best_fields(state: DoctorState, runtime: _Runtime, assessment: object) -> dict[str, object]:
    best = assessment.best_referenced if assessment is not None else None
    if best is not None and best.model_ref is not None and Path(best.model_ref).is_file():
        return {"best_model_ref": best.model_ref, "best_validation_score": float(best.score)}
    if (
        state.best_model_ref is not None and state.best_validation_score is not None
        and Path(state.best_model_ref).is_file()
    ):
        return {
            "best_model_ref": state.best_model_ref,
            "best_validation_score": state.best_validation_score,
        }
    if runtime.baseline_run is not None:
        metric = state.optimization_objective.metric_name
        score = getattr(runtime.baseline_run.metrics, metric)
        if score is not None and Path(runtime.baseline_run.model_ref).is_file():
            return {
                "best_model_ref": runtime.baseline_run.model_ref,
                "best_validation_score": float(score),
            }
    return {}


def _attempt_node(runtime: _Runtime):
    def run(state: DoctorState) -> dict[str, object]:
        available = _available_indices(state)
        if not available or state.current_experiment >= min(state.max_experiments, MAX_LOOP_ATTEMPTS):
            return {"errors": [*state.errors, "No authorized, untried experiment is available."]}
        trusted = dict(
            state=state, source_model=runtime.source_model, data=runtime.data,
            config=runtime.config, output_dir=runtime.output_dir,
        )
        context = (
            ExperimentToolContext(**trusted, allowed_indices=available)
            if state.current_experiment == 0
            else ContinuedExperimentToolContext(**trusted, allowed_indices=available)
        )
        session = None
        try:
            session = invoke_experiment_tool_session(
                context, client_factory=runtime.experiment_client_factory, enabled=True,
            )
        except ToolExecutionError:
            # A tool request is never retried. Preserve any already measured
            # state if execution occurred before trace/result validation failed.
            measured = context.outcome.state if context.outcome is not None else state
            selected = context.selected_index
            if context.outcome is not None and selected is not None:
                status = "completed" if context.outcome.candidate is not None else "failed"
                measured = measured.with_updates(attempted_modifications=[
                    *measured.attempted_modifications,
                    AttemptedModification(
                        experiment_number=measured.current_experiment,
                        proposal=state.proposed_modifications[selected], status=status,
                    ),
                ])
                if isinstance(context.outcome, object) and hasattr(context.outcome, "baseline"):
                    runtime.baseline_run = context.outcome.baseline
                measured = measured.with_updates(**_best_fields(
                    measured, runtime, context.outcome.assessment,
                ))
                runtime.attempts.append(LoopAttempt(
                    experiment_number=measured.current_experiment,
                    proposal_index=selected,
                    modification=state.proposed_modifications[selected].kind,
                    status=status, tool_call_id=None,
                    model_ref=context.outcome.candidate.model_ref
                    if context.outcome.candidate is not None else None,
                ))
            safe = "Experiment tool request or result failed; no retry was made."
            measured = measured.with_updates(errors=[*measured.errors, safe])
            trace = [*state.execution_trace, ExecutionTrace(
                node="experiment", received_stage=state.stage,
                note="failed: experiment tool request or result was rejected.",
            )][-MAX_LOOP_TRACE_ENTRIES:]
            return {**_state_changes(state, measured), "execution_trace": trace}

        assert session is not None
        measured = session.state
        if hasattr(session.outcome, "baseline"):
            runtime.baseline_run = session.outcome.baseline
        selected = context.selected_index
        if selected is not None and session.outcome is not None:
            status = "completed" if session.outcome.candidate is not None else "failed"
            measured = measured.with_updates(attempted_modifications=[
                *measured.attempted_modifications,
                AttemptedModification(
                    experiment_number=measured.current_experiment,
                    proposal=state.proposed_modifications[selected], status=status,
                ),
            ])
            measured = measured.with_updates(**_best_fields(
                measured, runtime, session.outcome.assessment,
            ))
            runtime.attempts.append(LoopAttempt(
                experiment_number=measured.current_experiment,
                proposal_index=selected,
                modification=state.proposed_modifications[selected].kind,
                status=status, tool_call_id=session.tool_message.tool_call_id,
                model_ref=session.outcome.candidate.model_ref
                if session.outcome.candidate is not None else None,
            ))
        elif session.outcome is None:
            measured = measured.with_updates(errors=[
                *measured.errors, "Baseline or proposal validation failed before an experiment started.",
            ])
        trace = [*state.execution_trace, ExecutionTrace(
            node="experiment", received_stage=state.stage,
            note=("completed: measured candidate recorded." if session.outcome is not None
                  and session.outcome.candidate is not None else
                  "failed: no completed candidate measurement."),
        )][-MAX_LOOP_TRACE_ENTRIES:]
        changes = _state_changes(state, measured)
        changes["execution_trace"] = trace
        changes["messages"] = [session.request, session.tool_message]
        state.with_updates(**{**changes, "messages": [*state.messages, *changes["messages"]]})
        return changes
    return run


def _route_node(runtime: _Runtime):
    def run(state: DoctorState) -> dict[str, object]:
        routed = invoke_conditional_routing_graph(state)
        decision, reason = routed.routing_decision, routed.routing_reason
        if decision == "continue" and state.max_experiments > MAX_LOOP_ATTEMPTS:
            remaining = MAX_LOOP_ATTEMPTS - state.current_experiment
            reason = f"validated continuation is ready; {remaining} attempts remain within the loop limit"
        if decision == "continue" and state.current_experiment >= MAX_LOOP_ATTEMPTS:
            decision, reason = "finish", "three-attempt loop limit reached"
        if decision == "continue" and state.current_experiment > 0 and (
            len(state.attempted_modifications) != state.current_experiment
        ):
            decision, reason = "finish", "prior attempts lack verified proposal identity"
        if decision == "continue" and not _available_indices(state):
            decision, reason = "finish", "no untried validated proposal remains"
        runtime.routes.append(LoopRoute(decision, reason))
        if decision == routed.routing_decision and reason == routed.routing_reason:
            return {
                "routing_decision": decision, "routing_reason": reason,
                "stage": routed.stage,
                "execution_trace": routed.execution_trace,
            }
        trace = [*state.execution_trace, ExecutionTrace(
            node="routing", received_stage=state.stage, note=f"{decision}: {reason}.",
        )][-MAX_LOOP_TRACE_ENTRIES:]
        return {
            "routing_decision": decision, "routing_reason": reason,
            "stage": "finished" if decision == "finish" else routed.stage,
            "execution_trace": trace,
        }
    return run


def _final_report(state: DoctorState) -> str:
    objective = state.optimization_objective
    metric = objective.metric_name if objective is not None else "unavailable"
    direction = objective.direction if objective is not None else "unavailable"
    baseline = (
        getattr(state.baseline_metrics, metric) if state.baseline_metrics is not None
        and objective is not None else None
    )
    lines = [
        "Verified Python experiment summary (LLM recommendations are hypotheses).",
        f"Objective: {direction} {metric}.",
        f"Dataset reference: {state.dataset_ref or 'unavailable'}.",
        f"Baseline validation metric: {baseline if baseline is not None else 'unavailable'}.",
        f"Attempts started: {state.current_experiment}; completed: {len(state.experiment_history)}; "
        f"failed: {len(state.failed_experiments)}.",
    ]
    completed = {item.experiment_number: item for item in state.experiment_history}
    failed = {item.experiment_number: item for item in state.failed_experiments}
    improved = False
    for attempted in state.attempted_modifications:
        number, proposal = attempted.experiment_number, attempted.proposal
        change = f"Attempt {number}: {proposal.kind} {proposal.parameters}."
        if number in completed and baseline is not None and objective is not None:
            result = completed[number]
            score = getattr(result.validation_metrics, metric)
            difference = Decimal(str(score)) - Decimal(str(baseline))
            better = difference > 0 if direction == "maximize" else difference < 0
            improved |= better
            outcome = "improved" if better else "tied" if difference == 0 else "worse"
            lines.append(f"{change} Measured {metric}: {score}; baseline difference: {difference}; {outcome}.")
        elif number in failed:
            lines.append(f"{change} Failed without a candidate validation measurement.")
    lines.append(f"Best verified model: {state.best_model_ref or 'unavailable'}.")
    lines.append(f"Best measured score: {state.best_validation_score if state.best_validation_score is not None else 'unavailable'}.")
    lines.append(f"Stop reason: {state.routing_reason or 'unavailable'}.")
    if baseline is not None and not improved and state.experiment_history:
        lines.append("No tested modification improved the baseline; the original trained baseline was retained.")
    return "\n".join(lines)


def invoke_improvement_loop(
    initial_state: DoctorState, *,
    source_model: tf.keras.Model, data: PreparedTrainingData,
    config: TrainingConfig, output_dir: Path,
    experiment_client_factory: Callable[[], BaseChatModel],
    evaluation_client_factory: Callable[[], BaseChatModel],
    authorized: bool = False, run_agents: bool = False,
    diagnosis_client_factory: Callable[[], BaseChatModel] | None = None,
    research_client_factory: Callable[[], BaseChatModel] | None = None,
    modification_client_factory: Callable[[], BaseChatModel] | None = None,
    research_sources: Sequence[ResearchSource] = (),
    research_retriever: Callable[[DoctorState], Sequence[ResearchSource]] | None = None,
    research_tool_calling: bool = False,
) -> ImprovementLoopResult:
    """Run at most three distinct authorized attempts through a real graph.

    With ``run_agents=True``, existing Diagnosis, Research, and Modification
    nodes generate grounded proposals once. Otherwise caller supplies existing
    validated agent outputs. The Evaluation Agent runs after every successful
    candidate. No client is created unless explicitly supplied by the caller.
    """
    if authorized is not True:
        raise ImprovementLoopError("Automatic experiment execution requires explicit authorization.")
    if (
        type(initial_state) is not DoctorState or not isinstance(source_model, tf.keras.Model)
        or type(data) is not PreparedTrainingData or type(config) is not TrainingConfig
        or not isinstance(output_dir, Path) or not callable(experiment_client_factory)
        or not callable(evaluation_client_factory)
    ):
        raise ImprovementLoopError("Validated state, model, data, config, directory, and clients are required.")
    if run_agents and not all(callable(item) for item in (
        diagnosis_client_factory, research_client_factory, modification_client_factory,
    )):
        raise ImprovementLoopError("Agent client factories are required when agent preparation is enabled.")
    try:
        initial_state = DoctorState.model_validate_json(initial_state.model_dump_json(warnings="error"))
    except Exception:
        raise ImprovementLoopError("Initial experiment state failed validation.") from None
    runtime = _Runtime(source_model, data, config, output_dir, experiment_client_factory)
    builder = StateGraph(DoctorState)
    builder.add_node("route", _route_node(runtime))
    builder.add_node("experiment", _attempt_node(runtime))
    builder.add_node("evaluation", _traced("evaluation", make_evaluation_node(evaluation_client_factory)))
    builder.add_node("finalize", lambda state: {
        "stage": "finished", "final_report": _final_report(state),
    })
    if run_agents:
        builder.add_node("diagnosis", _traced("diagnosis", make_diagnosis_node(diagnosis_client_factory)))
        builder.add_node("research", _traced("research", make_research_node(
            research_sources, research_client_factory,
            source_provider=None if research_tool_calling else research_retriever,
            tool_calling=research_tool_calling,
            tool_retriever=research_retriever if research_tool_calling else None,
        )))
        builder.add_node("modification", _traced("modification", make_modification_node(
            modification_client_factory,
        )))
        builder.add_edge(START, "diagnosis")
        builder.add_edge("diagnosis", "research")
        builder.add_edge("research", "modification")
        builder.add_edge("modification", "route")
    else:
        builder.add_edge(START, "route")
    builder.add_conditional_edges("route", lambda state: state.routing_decision, {
        "continue": "experiment", "finish": "finalize",
    })
    builder.add_conditional_edges("experiment", lambda state: "route" if state.errors else "evaluation", {
        "route": "route", "evaluation": "evaluation",
    })
    builder.add_edge("evaluation", "route")
    builder.add_edge("finalize", END)
    graph = builder.compile()
    final = DoctorState.model_validate(graph.invoke(initial_state, config={"recursion_limit": 32}))
    return ImprovementLoopResult(
        state=final, attempts=tuple(runtime.attempts),
        route_history=tuple(runtime.routes), baseline_run=runtime.baseline_run,
    )
