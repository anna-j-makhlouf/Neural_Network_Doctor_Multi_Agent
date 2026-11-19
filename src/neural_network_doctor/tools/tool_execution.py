"""Bounded execution of actual LangChain AIMessage tool calls."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from neural_network_doctor.tools.agent_tools import AgentName


MAX_TOOL_CALLS = 2
MAX_TOOL_RESULT_CHARS = 14_000
MAX_TOOL_REQUEST_CONTENT_CHARS = 2_000


class ToolExecutionError(ValueError):
    """A safe, stable reason for declining a model-requested tool call."""

    def __init__(self, code: str, safe_reason: str) -> None:
        self.code = code
        self.safe_reason = safe_reason
        super().__init__(safe_reason)


def execute_tool_calls(
    message: AIMessage,
    *,
    agent: AgentName,
    registry: Mapping[AgentName, Sequence[BaseTool]],
) -> tuple[ToolMessage, ...]:
    """Validate the whole request before executing any allowed tool."""
    if not isinstance(message, AIMessage) or message.invalid_tool_calls:
        raise ToolExecutionError("invalid_tool_calls", "Model returned malformed tool calls.")
    if not isinstance(message.content, str) or len(message.content) > MAX_TOOL_REQUEST_CONTENT_CHARS:
        raise ToolExecutionError("invalid_tool_content", "Tool request content is unsupported or oversized.")
    calls = message.tool_calls
    if not calls:
        raise ToolExecutionError("no_tool_call", "Model did not request a tool.")
    if len(calls) > MAX_TOOL_CALLS:
        raise ToolExecutionError("tool_limit", "Model requested too many tools in one round.")
    if agent not in registry:
        raise ToolExecutionError("unknown_agent", "The requesting agent has no tool permission policy.")
    allowed = {item.name: item for item in registry[agent]}
    known = {item.name for group in registry.values() for item in group}
    prepared: list[tuple[BaseTool, dict[str, object], str]] = []
    seen_ids: set[str] = set()
    seen_names: set[str] = set()
    for call in calls:
        name, args, identifier = call.get("name"), call.get("args"), call.get("id")
        if not isinstance(identifier, str) or not identifier or len(identifier) > 128 or any(ord(c) < 32 for c in identifier):
            raise ToolExecutionError("missing_call_id", "A tool call has a missing or invalid ID.")
        if identifier in seen_ids:
            raise ToolExecutionError("duplicate_call_id", "Tool-call IDs must be unique.")
        if not isinstance(name, str) or name not in allowed:
            code = "unauthorized_tool" if name in known else "unknown_tool"
            raise ToolExecutionError(code, "The requested tool is not allowed for this agent.")
        if name in seen_names:
            raise ToolExecutionError("duplicate_tool", "Each tool can be requested once per round.")
        if not isinstance(args, dict):
            raise ToolExecutionError("invalid_arguments", "Tool arguments must be an object.")
        tool = allowed[name]
        try:
            validated = tool.args_schema.model_validate(args)
        except (ValidationError, TypeError, AttributeError):
            raise ToolExecutionError("invalid_arguments", "Tool arguments do not match the allowed schema.") from None
        prepared.append((tool, validated.model_dump(mode="python"), identifier))
        seen_ids.add(identifier)
        seen_names.add(name)

    results: list[ToolMessage] = []
    for tool, args, identifier in prepared:
        try:
            result = tool.invoke({
                "name": tool.name, "args": args, "id": identifier, "type": "tool_call",
            })
        except Exception:
            raise ToolExecutionError("tool_failed", "An approved read-only tool failed.") from None
        if (
            not isinstance(result, ToolMessage)
            or result.tool_call_id != identifier
            or result.name != tool.name
            or result.status != "success"
            or not isinstance(result.content, str)
            or len(result.content) > MAX_TOOL_RESULT_CHARS
        ):
            raise ToolExecutionError("invalid_tool_result", "The tool returned an invalid or oversized result.")
        results.append(result)
    return tuple(results)
