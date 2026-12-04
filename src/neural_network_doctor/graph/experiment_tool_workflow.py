"""One opt-in Modification tool exchange backed by real Task 14 training.

This isolated, single-use workflow is intentionally outside the four-agent
graph. It neither routes experiments automatically nor asks Gemini to measure
results. The bound tool accepts only an index into trusted state proposals.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from neural_network_doctor.graph.state import DoctorState
from neural_network_doctor.tools.agent_tools import (
    AgentName, build_agent_tool_registry,
)
from neural_network_doctor.tools.experiment_tool import (
    EXPERIMENT_TOOL, BaselineReadyExperimentToolContext, ContinuedExperimentToolContext, ExperimentToolContext,
)
from neural_network_doctor.tools.model_training import (
    ContinuedTrainingOutcome, TrainingExperimentOutcome,
)
from neural_network_doctor.tools.tool_execution import (
    MAX_TOOL_RESULT_CHARS,
    ToolExecutionError, _validate_request_content,
)


TOOL_REQUEST_PROMPT = (
    "You are the Modification Agent. Choose one previously validated proposal "
    "by requesting run_verified_experiment exactly once. Supply only the integer "
    "proposal_index. Each candidate is trained from scratch, never using prior "
    "trained weights. When build_on_best is true, it starts from the best measured "
    "configuration and adds the selected operation; otherwise it starts from the "
    "original baseline configuration. Consider the parameters, previous results, and "
    "baseline learning rate when choosing. Python owns the dataset, model, training configuration, "
    "saved artifacts, measured metrics, and experiment budget. Do not supply "
    "paths, code, arrays, scores, or new proposals. Do not request other tools."
)


# Measured on gemini-3.5-flash-lite (default thinking): a selection used 18
# output tokens. 512 leaves headroom without inviting long free-text replies.
TOOL_REQUEST_MAX_OUTPUT_TOKENS = 512
FALLBACK_CALL_PREFIX = "python-fallback-"


@dataclass(frozen=True)
class ExperimentToolSessionResult:
    """One experiment exchange.

    ``selection`` is ``"model"`` when Gemini's tool call chose the proposal.
    ``"python_fallback"`` means the model's request failed *before* any training
    and Python ran the first validated proposal instead; then ``request`` is
    ``None`` (no AIMessage is fabricated) and ``selection_error`` holds the safe
    error code that caused the fallback.
    """

    state: DoctorState
    request: AIMessage | None
    tool_message: ToolMessage
    outcome: TrainingExperimentOutcome | ContinuedTrainingOutcome | None
    selection: str = "model"
    selection_error: str | None = None


def execute_experiment_tool_call(
    message: AIMessage, *, agent: AgentName,
    registry: Mapping[AgentName, Sequence[BaseTool]],
) -> ToolMessage:
    """Validate one whole AIMessage before its sole state-changing call."""
    if not isinstance(message, AIMessage) or message.invalid_tool_calls:
        raise ToolExecutionError("invalid_tool_calls", "Model returned malformed tool calls.")
    _validate_request_content(message)
    if len(message.tool_calls) != 1:
        raise ToolExecutionError("tool_limit", "Exactly one experiment tool call is required.")
    if agent not in registry:
        raise ToolExecutionError("unknown_agent", "The requesting agent has no tool permission policy.")
    if agent != "modification":
        raise ToolExecutionError("unauthorized_tool", "Only Modification may request an experiment.")
    call = message.tool_calls[0]
    name, args, identifier = call.get("name"), call.get("args"), call.get("id")
    if (
        not isinstance(identifier, str) or not identifier or len(identifier) > 128
        or any(ord(char) < 32 for char in identifier)
    ):
        raise ToolExecutionError("missing_call_id", "A tool call has a missing or invalid ID.")
    allowed = {item.name: item for item in registry[agent]}
    known = {item.name for group in registry.values() for item in group}
    if name != EXPERIMENT_TOOL or name not in allowed:
        code = "unauthorized_tool" if name in known else "unknown_tool"
        raise ToolExecutionError(code, "The requested tool is not allowed for this agent.")
    if not isinstance(args, dict):
        raise ToolExecutionError("invalid_arguments", "Tool arguments must be an object.")
    selected = allowed[name]
    try:
        validated = selected.args_schema.model_validate(args)
    except (ValidationError, TypeError, AttributeError):
        raise ToolExecutionError("invalid_arguments", "Tool arguments do not match the allowed schema.") from None
    try:
        result = selected.invoke({
            "name": name, "args": validated.model_dump(mode="python"),
            "id": identifier, "type": "tool_call",
        })
    except Exception:
        raise ToolExecutionError("tool_failed", "Approved experiment execution failed; no automatic retry was made.") from None
    if (
        not isinstance(result, ToolMessage) or result.tool_call_id != identifier
        or result.name != name or result.status != "success"
        or not isinstance(result.content, str)
        or len(result.content) > MAX_TOOL_RESULT_CHARS
    ):
        raise ToolExecutionError("invalid_tool_result", "Experiment tool returned an invalid or oversized result.")
    return result


def _check_selected_index(message: AIMessage, available: Sequence[int]) -> None:
    """Reject an unavailable index before the single-use tool is consumed."""
    calls = message.tool_calls if isinstance(message, AIMessage) else []
    if len(calls) == 1 and calls[0].get("name") == EXPERIMENT_TOOL:
        args = calls[0].get("args")
        index = args.get("proposal_index") if isinstance(args, dict) else None
        if type(index) is int and index not in available:
            raise ToolExecutionError(
                "unavailable_index", "The selected proposal index is not an approved, untried proposal.",
            )


def _validated_tool_result(result: object, identifier: str) -> ToolMessage:
    if (
        not isinstance(result, ToolMessage) or result.tool_call_id != identifier
        or result.name != EXPERIMENT_TOOL or result.status != "success"
        or not isinstance(result.content, str)
        or len(result.content) > MAX_TOOL_RESULT_CHARS
    ):
        raise ToolExecutionError("invalid_tool_result", "Experiment tool returned an invalid or oversized result.")
    return result


def _run_fallback(context: ExperimentToolContext, registry: Mapping[AgentName, Sequence[BaseTool]]) -> ToolMessage:
    """Python runs the first validated proposal; the model chose nothing."""
    index = context.available_indices[0]
    identifier = f"{FALLBACK_CALL_PREFIX}{context.state.current_experiment + 1}"
    selected = next(item for item in registry["modification"] if item.name == EXPERIMENT_TOOL)
    try:
        result = selected.invoke({
            "name": EXPERIMENT_TOOL, "args": {"proposal_index": index},
            "id": identifier, "type": "tool_call",
        })
    except Exception:
        raise ToolExecutionError("tool_failed", "Approved experiment execution failed; no automatic retry was made.") from None
    return _validated_tool_result(result, identifier)


def invoke_experiment_tool_session(
    context: ExperimentToolContext, *,
    client_factory: Callable[[], BaseChatModel], enabled: bool = False,
    fallback_on_selection_failure: bool = False,
) -> ExperimentToolSessionResult:
    """Perform one authorized Gemini tool-request turn with no model retry.

    `enabled=True` is the caller's explicit opt-in. A context can be invoked
    only once, even if the model request fails or the tool request is invalid.
    No second model invocation occurs here. With
    ``fallback_on_selection_failure=True``, a selection failure that happens
    before any training (API error, missing/malformed tool call, unavailable
    index) runs the first validated proposal instead, labelled as a Python
    fallback. Failures after training has started are never replaced.
    """
    if enabled is not True:
        raise ToolExecutionError("disabled", "Experiment tool execution is disabled by default.")
    if type(context) not in (
        ExperimentToolContext, ContinuedExperimentToolContext, BaselineReadyExperimentToolContext,
    ) or not callable(client_factory):
        raise ToolExecutionError("context", "A trusted experiment context and client factory are required.")
    try:
        context.claim_session()
    except ValueError:
        raise ToolExecutionError("session_used", "This experiment-tool session has already been used.") from None
    try:
        context.assert_ready()
    except ValueError:
        raise ToolExecutionError("not_ready", "The state cannot start a controlled experiment.") from None
    registry = build_agent_tool_registry(
        context.state, lambda _state: (), experiment_context=context,
    )
    options = [
        {"proposal_index": index, "kind": proposal.kind,
         "parameters": proposal.parameters, "rationale": proposal.rationale}
        for index in context.available_indices
        for proposal in (context.state.proposed_modifications[index],)
    ]
    try:
        baseline_learning_rate = float(context.source_model.optimizer.learning_rate.numpy())
    except (AttributeError, TypeError, ValueError):
        baseline_learning_rate = None
    messages = [
        SystemMessage(content=TOOL_REQUEST_PROMPT),
        HumanMessage(content=json.dumps({
            "available_proposals": options,
            "baseline_learning_rate": baseline_learning_rate,
            "build_on_best": context.state.build_on_best,
            "best_learning_rate": context.state.best_learning_rate,
            "best_architecture_summary": context.state.best_architecture_summary,
            "previous_attempts": [item.model_dump(mode="json") for item in context.state.attempted_modifications[-3:]],
            "measured_results": [
                {"experiment_number": item.experiment_number,
                 "validation_metrics": item.validation_metrics.model_dump(mode="json", exclude_none=True)}
                for item in context.state.experiment_history[-3:]
            ],
            "remaining_attempts": context.state.max_experiments - context.state.current_experiment,
        }, separators=(",", ":"), allow_nan=False)),
    ]
    request: AIMessage | None = None
    selection, selection_error = "model", None
    try:
        try:
            client = client_factory()
            request = client.bind_tools(registry["modification"]).invoke(
                messages, max_output_tokens=TOOL_REQUEST_MAX_OUTPUT_TOKENS,
            )
        except Exception:
            raise ToolExecutionError("model_request_failed", "Modification tool request failed; no training was started.") from None
        if not isinstance(request, AIMessage):
            raise ToolExecutionError("invalid_ai_message", "Tool request was not an AIMessage.")
        if not request.tool_calls and not request.invalid_tool_calls:
            raise ToolExecutionError("no_tool_call", "The model did not request the experiment tool.")
        _check_selected_index(request, context.available_indices)
        tool_message = execute_experiment_tool_call(
            request, agent="modification", registry=registry,
        )
    except ToolExecutionError as error:
        # Only a failure before the tool ran may be replaced; a started
        # experiment is never re-run or substituted.
        if not fallback_on_selection_failure or context.tool_used:
            raise
        selection, selection_error, request = "python_fallback", error.code, None
        if context.on_event is not None:
            context.on_event(
                f"experiment: model selection rejected ({error.code}); "
                f"Python fallback runs proposal {context.available_indices[0]}"
            )
        tool_message = _run_fallback(context, registry)
    state = context.outcome.state if context.outcome is not None else context.state
    try:
        if request is not None:
            state = state.with_updates(messages=[*state.messages, request, tool_message])
        else:
            state = state.with_updates(warnings=[*state.warnings, (
                f"Experiment selection fell back to Python ({selection_error}): the first "
                f"validated proposal (index {context.available_indices[0]}) was run instead "
                "of a model-chosen one."
            )])
    except Exception:
        raise ToolExecutionError("state", "Experiment trace could not be recorded in validated state.") from None
    return ExperimentToolSessionResult(
        state=state, request=request, tool_message=tool_message,
        outcome=context.outcome, selection=selection, selection_error=selection_error,
    )
