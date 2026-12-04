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
import time

import tensorflow as tf
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from neural_network_doctor.agents.diagnosis import convergence_assessment
from neural_network_doctor.agents.research import ResearchSource
from neural_network_doctor.graph.conditional_routing import (
    invoke_conditional_routing_graph, usable_proposal_indices,
)
from neural_network_doctor.graph.diagnosis_workflow import make_diagnosis_node
from neural_network_doctor.graph.evaluation_workflow import make_evaluation_node
from neural_network_doctor.graph.experiment_tool_workflow import invoke_experiment_tool_session
from neural_network_doctor.graph.modification_workflow import make_modification_node
from neural_network_doctor.graph.memory import thread_config
from neural_network_doctor.graph.experiments import blocking_errors
from neural_network_doctor.graph.research_workflow import make_research_node
from neural_network_doctor.graph.state import (
    AttemptedModification, DoctorState, ExecutionTrace,
)
from neural_network_doctor.graph.tracing import traced_agent_node
from neural_network_doctor.tools.data_checks import measure_data_checks
from neural_network_doctor.tools.experiment_tool import (
    BaselineReadyExperimentToolContext, ContinuedExperimentToolContext, ExperimentToolContext,
)
from neural_network_doctor.tools.model_training import ModelTrainingError, TrainingConfig, TrainingRun, train_baseline
from neural_network_doctor.tools.tool_execution import ToolExecutionError
from neural_network_doctor.tools.training_data import PreparedTrainingData


MAX_LOOP_ATTEMPTS = 3
MAX_LOOP_TRACE_ENTRIES = 24
TIME_LIMIT_ERROR = "Run time limit reached; remaining agent and training steps were skipped."
# Nodes that may start new LLM calls or training; routing/finalize always run.
_TIME_LIMITED_NODES = frozenset({"baseline", "diagnosis", "research", "modification", "experiment", "evaluation"})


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
    agent_history: tuple[dict[str, object], ...] = ()
    checkpoint_graph: object | None = None
    thread_id: str | None = None


@dataclass
class _Runtime:
    source_model: tf.keras.Model
    data: PreparedTrainingData
    config: TrainingConfig
    output_dir: Path
    experiment_client_factory: Callable[[], BaseChatModel]
    on_event: Callable[[str], None] | None = None
    on_message: Callable[[ToolMessage, int], None] | None = None
    attempts: list[LoopAttempt] = field(default_factory=list)
    routes: list[LoopRoute] = field(default_factory=list)
    agent_history: list[dict[str, object]] = field(default_factory=list)
    baseline_run: TrainingRun | None = None


def _signature(proposal: object) -> tuple[object, ...]:
    return (proposal.kind, tuple(sorted(proposal.parameters.items())))


def _available_indices(state: DoctorState) -> tuple[int, ...]:
    attempted = {
        _signature(item.proposal) for item in state.attempted_modifications
        if not state.build_on_best or item.parent_model_ref is None
        or item.parent_model_ref == state.best_model_ref
    }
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
            config=runtime.config, output_dir=runtime.output_dir, on_event=runtime.on_event,
        )
        context = (
            (BaselineReadyExperimentToolContext(**trusted, allowed_indices=available)
             if state.baseline_metrics is not None else
             ExperimentToolContext(**trusted, allowed_indices=available))
            if state.current_experiment == 0
            else ContinuedExperimentToolContext(**trusted, allowed_indices=available)
        )
        session = None
        try:
            session = invoke_experiment_tool_session(
                context, client_factory=runtime.experiment_client_factory, enabled=True,
                fallback_on_selection_failure=True,
            )
        except ToolExecutionError as tool_error:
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
                        parent_model_ref=state.best_model_ref if state.build_on_best else None,
                    ),
                ])
                if isinstance(context.outcome, object) and hasattr(context.outcome, "baseline"):
                    runtime.baseline_run = context.outcome.baseline
                measured = measured.with_updates(**_best_fields(
                    measured, runtime, context.outcome.assessment,
                ))
                if context.outcome.candidate is not None and measured.best_model_ref == context.outcome.candidate.model_ref:
                    measured = measured.with_updates(
                        best_architecture_summary=context.outcome.candidate.architecture_summary,
                        best_learning_rate=context.outcome.candidate.compilation.learning_rate,
                        best_optimizer=context.outcome.candidate.compilation.optimizer,
                        best_optimizer_config=context.outcome.candidate.model.optimizer.get_config(),
                    )
                runtime.attempts.append(LoopAttempt(
                    experiment_number=measured.current_experiment,
                    proposal_index=selected,
                    modification=state.proposed_modifications[selected].kind,
                    status=status, tool_call_id=None,
                    model_ref=context.outcome.candidate.model_ref
                    if context.outcome.candidate is not None else None,
                ))
            # The code is an allowlisted identifier (e.g. invalid_tool_result),
            # never provider text, so it is safe to record for diagnosis.
            safe = f"Experiment tool request or result failed ({tool_error.code}); no retry was made."
            measured = measured.with_updates(errors=[*measured.errors, safe])
            trace = [*state.execution_trace, ExecutionTrace(
                node="experiment", received_stage=state.stage,
                note="failed: experiment tool request or result was rejected.",
            )][-MAX_LOOP_TRACE_ENTRIES:]
            return {**_state_changes(state, measured), "execution_trace": trace}

        assert session is not None
        if runtime.on_message is not None:
            try:  # Display only; a callback failure cannot alter measurements.
                runtime.on_message(session.tool_message, session.state.current_experiment)
            except Exception:
                pass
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
                    parent_model_ref=state.best_model_ref if state.build_on_best else None,
                ),
            ])
            measured = measured.with_updates(**_best_fields(
                measured, runtime, session.outcome.assessment,
            ))
            if session.outcome.candidate is not None and measured.best_model_ref == session.outcome.candidate.model_ref:
                measured = measured.with_updates(
                    best_architecture_summary=session.outcome.candidate.architecture_summary,
                    best_learning_rate=session.outcome.candidate.compilation.learning_rate,
                    best_optimizer=session.outcome.candidate.compilation.optimizer,
                    best_optimizer_config=session.outcome.candidate.model.optimizer.get_config(),
                )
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
        note = ("completed: measured candidate recorded." if session.outcome is not None
                and session.outcome.candidate is not None else
                "failed: no completed candidate measurement.")
        if session.selection == "python_fallback":
            note = f"{note[:-1]}; python_fallback selection ({session.selection_error})."
        trace = [*state.execution_trace, ExecutionTrace(
            node="experiment", received_stage=state.stage, note=note,
        )][-MAX_LOOP_TRACE_ENTRIES:]
        changes = _state_changes(state, measured)
        changes["execution_trace"] = trace
        if session.request is not None:
            # A fallback has no model request, so no orphan ToolMessage is added.
            changes["messages"] = [session.request, session.tool_message]
            state.with_updates(**{**changes, "messages": [*state.messages, *changes["messages"]]})
        else:
            state.with_updates(**changes)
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
        if attempted.parent_model_ref is not None:
            change += f" Parent configuration: {attempted.parent_model_ref}; trained from scratch."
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
    convergence = convergence_assessment(state.training_history)
    if convergence is not None and convergence["status"] == "not_converged":
        epochs = (state.experiment_protocol.training_epochs
                  if state.experiment_protocol is not None else None)
        budget = f"{epochs}-epoch" if epochs is not None else "fixed epoch"
        drop = Decimal(str(convergence["training_loss_relative_drop_last_epoch"])) * 100
        lines.append(
            f"Recommendation: baseline training loss was still falling at the final epoch "
            f"({drop:.1f}% drop), so the model may be undertrained within the {budget} budget. "
            "Re-run with more epochs (up to 20) to check; every candidate uses the same budget."
        )
    lines.extend(_data_check_lines(state, metric))
    return "\n".join(lines)


def _data_check_lines(state: DoctorState, metric: str) -> list[str]:
    """Report lines from Python-measured data checks; empty when nothing stood out."""
    checks = state.data_checks
    if checks is None:
        return []
    lines: list[str] = []
    share = checks.validation_majority_class_share
    if checks.baseline_predicts_single_class:
        lines.append(
            "Data check: the baseline predicted the same class for every validation sample; "
            f"its accuracy equals the most common class's share ({share:.4f})."
        )
        if metric == "validation_accuracy" and state.experiment_history:
            at_share = sum(
                1 for item in state.experiment_history
                if item.validation_metrics.validation_accuracy is not None
                and abs(item.validation_metrics.validation_accuracy - share) < 1e-6
            )
            if at_share:
                lines.append(
                    f"{at_share} of {len(state.experiment_history)} completed candidate(s) scored exactly "
                    "that share, so they most likely also predict a single class."
                )
    if checks.features_look_unscaled:
        lines.append(
            f"Recommendation: input features look unscaled (largest absolute value {checks.feature_abs_max:.4g}). "
            "Standardize them before uploading (for example with scikit-learn's StandardScaler) and re-run; "
            "the agents cannot rescale data."
        )
    return lines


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
    on_event: Callable[[str], None] | None = None,
    checkpointer: InMemorySaver | None = None,
    thread_id: str | None = None,
    on_message: Callable[[ToolMessage, int], None] | None = None,
    deadline: float | None = None,
) -> ImprovementLoopResult:
    """Run at most three distinct authorized attempts through a real graph.

    With ``run_agents=True``, existing Diagnosis, Research, and Modification
    nodes generate proposals and revisit them after each continuing evaluation.
    Otherwise caller supplies existing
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
    if (checkpointer is None) != (thread_id is None) or (
        checkpointer is not None and not isinstance(checkpointer, InMemorySaver)
    ):
        raise ImprovementLoopError("Supply an in-memory checkpointer and thread ID together.")
    checkpoint_config = thread_config(thread_id) if thread_id is not None else None
    if checkpointer is not None and checkpointer.get_tuple(checkpoint_config) is not None:
        raise ImprovementLoopError("This thread already has a checkpoint; starting again could repeat work.")
    try:
        initial_state = DoctorState.model_validate_json(initial_state.model_dump_json(warnings="error"))
    except Exception:
        raise ImprovementLoopError("Initial experiment state failed validation.") from None
    def emit(event: str) -> None:
        if on_event is not None:
            try:
                on_event(event)
            except Exception:
                # Display callbacks cannot invalidate an already measured run.
                pass

    runtime = _Runtime(source_model, data, config, output_dir, experiment_client_factory, emit, on_message)
    history_fields = {
        "diagnosis": ("diagnosis_findings", "diagnosis_summary"),
        "research": ("research_evidence", "research_summary"),
        "modification": ("proposed_modifications", "modification_summary"),
        "evaluation": ("evaluation_findings", "evaluation_summary", "evaluation_decision"),
    }

    def observed(name: str, node: Callable) -> Callable:
        def run(state: DoctorState) -> dict[str, object]:
            if (deadline is not None and name in _TIME_LIMITED_NODES
                    and time.monotonic() >= deadline):
                # Cooperative stop between nodes: never interrupts training or
                # saving; blocking-error edges then route to finalize.
                emit(f"{name}: skipped; run time limit reached")
                if TIME_LIMIT_ERROR in state.errors:
                    return {}
                return {"errors": [*state.errors, TIME_LIMIT_ERROR]}
            emit(f"{name}: started; attempts used: {state.current_experiment}")
            result = node(state)
            if name in history_fields:
                record: dict[str, object] = {
                    "agent": name,
                    "iteration": state.current_experiment if name == "evaluation" else state.current_experiment + 1,
                    "status": result["execution_trace"][-1].note,
                }
                for field_name in history_fields[name]:
                    value = result.get(field_name)
                    record[field_name] = [
                        item.model_dump(mode="json") if hasattr(item, "model_dump") else item
                        for item in value
                    ] if isinstance(value, list) else value
                runtime.agent_history.append(record)
            emit(f"{name}: finished")
            return result
        return run

    builder = StateGraph(DoctorState)
    builder.add_node("route", observed("routing", _route_node(runtime)))
    builder.add_node("experiment", observed("experiment", _attempt_node(runtime)))
    builder.add_node("evaluation", observed("evaluation", traced_agent_node("evaluation", make_evaluation_node(evaluation_client_factory))))
    builder.add_node("finalize", lambda state: {
        "stage": "finished", "final_report": _final_report(state),
    })
    if run_agents:
        def baseline_node(state: DoctorState) -> dict[str, object]:
            try:
                baseline, prepared = train_baseline(
                    source_model, state=state.with_updates(build_on_best=True), data=data, config=config,
                    output_dir=output_dir, on_event=emit,
                )
                runtime.baseline_run = baseline
                try:  # Advisory facts: a failed check never blocks the investigation.
                    prepared = prepared.with_updates(data_checks=measure_data_checks(baseline.model, data))
                except Exception:
                    emit("data checks: unavailable")
                return _state_changes(state, prepared)
            except ModelTrainingError as error:
                return {"errors": [*state.errors, f"Baseline: {error.safe_reason}"],
                        "evaluation_metrics": None, "training_history": None}

        builder.add_node("baseline", observed("baseline", baseline_node))
        builder.add_node("diagnosis", observed("diagnosis", traced_agent_node("diagnosis", make_diagnosis_node(diagnosis_client_factory))))
        builder.add_node("research", observed("research", traced_agent_node("research", make_research_node(
            research_sources, research_client_factory,
            source_provider=None if research_tool_calling else research_retriever,
            tool_calling=research_tool_calling,
            tool_retriever=research_retriever if research_tool_calling else None,
            retrieval_fallback=research_tool_calling,
        ))))
        builder.add_node("modification", observed("modification", traced_agent_node("modification", make_modification_node(
            modification_client_factory,
        ))))
        builder.add_edge(START, "baseline")
        builder.add_conditional_edges("baseline", lambda state: "finalize" if blocking_errors(state) else "diagnosis", {
            "finalize": "finalize", "diagnosis": "diagnosis",
        })
        builder.add_edge("diagnosis", "research")
        builder.add_edge("research", "modification")
        builder.add_edge("modification", "route")
    else:
        builder.add_edge(START, "route")
    builder.add_conditional_edges("route", lambda state: state.routing_decision, {
        "continue": "experiment", "finish": "finalize",
    })
    builder.add_conditional_edges("experiment", lambda state: "route" if blocking_errors(state) else "evaluation", {
        "route": "route", "evaluation": "evaluation",
    })
    if run_agents:
        builder.add_conditional_edges("evaluation", lambda state: (
            "diagnosis" if state.evaluation_decision == "continue"
            and not blocking_errors(state)
            and state.current_experiment < min(state.max_experiments, MAX_LOOP_ATTEMPTS)
            else "route"
        ), {"diagnosis": "diagnosis", "route": "route"})
    else:
        builder.add_edge("evaluation", "route")
    builder.add_edge("finalize", END)
    graph = builder.compile(checkpointer=checkpointer)
    graph_config = {"recursion_limit": 32, **(checkpoint_config or {})}
    final = DoctorState.model_validate(graph.invoke(initial_state, config=graph_config))
    return ImprovementLoopResult(
        state=final, attempts=tuple(runtime.attempts),
        route_history=tuple(runtime.routes), baseline_run=runtime.baseline_run,
        agent_history=tuple(runtime.agent_history),
        checkpoint_graph=graph if checkpointer is not None else None, thread_id=thread_id,
    )
