"""Bounded, read-only views of checkpointed LangChain messages and traces."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.graph.state import CompiledStateGraph

from neural_network_doctor.graph.memory import restore_thread_state


MessageKind = Literal["human", "ai", "tool", "system"]
_KINDS = frozenset(("human", "ai", "tool", "system"))
_CREDENTIALS = (
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"\bsk-[0-9A-Za-z_-]{16,}"),
    re.compile(r"\bBearer\s+[^\s,;]+", re.IGNORECASE),
    re.compile(r"\b(?:api[_-]?key|access[_-]?token|password)\"?\s*[:=]\s*\"?[^\"\s,;}]+", re.IGNORECASE),
)


@dataclass(frozen=True)
class ToolCallView:
    name: str
    call_id: str | None
    arguments_preview: str
    arguments_truncated: bool
    response_message_id: str | None


@dataclass(frozen=True)
class MessageView:
    position: int  # One-based position in the complete thread history.
    kind: str
    message_id: str | None
    content_preview: str
    content_chars: int
    content_truncated: bool
    tool_calls: tuple[ToolCallView, ...] = ()
    tool_call_id: str | None = None
    request_message_id: str | None = None
    tool_status: str | None = None
    invalid_tool_call_count: int = 0


@dataclass(frozen=True)
class TraceView:
    node: str
    received_stage: str
    note_preview: str
    note_truncated: bool


@dataclass(frozen=True)
class ConversationView:
    thread_id: str
    total_messages: int
    messages: tuple[MessageView, ...]
    traces: tuple[TraceView, ...] = ()


def _preview(value: object, limit: int) -> tuple[str, int, bool]:
    if isinstance(value, str):
        rendered = value
    else:
        try:
            rendered = json.dumps(value, ensure_ascii=False, sort_keys=True)
        except (TypeError, ValueError):
            rendered = "[structured content unavailable]"
    for pattern in _CREDENTIALS:
        rendered = pattern.sub("[REDACTED]", rendered)
    rendered = rendered.replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")
    return rendered[:limit], len(rendered), len(rendered) > limit


def inspect_messages(
    graph: CompiledStateGraph,
    thread_id: str,
    *,
    message_type: MessageKind | None = None,
    latest: int | None = None,
    max_content_chars: int = 200,
    include_trace: bool = False,
) -> ConversationView:
    """Read one LangGraph checkpoint, preserving original positions and IDs.

    Filters apply before the latest-N limit. Tool links are resolved against
    the entire thread, so a filtered view still identifies matching messages.
    Neither this function nor the formatter invokes graph nodes or updates.
    """
    if message_type is not None and (
        type(message_type) is not str or message_type not in _KINDS
    ):
        raise ValueError("message_type must be human, ai, tool, or system.")
    if latest is not None and (type(latest) is not int or not 1 <= latest <= 128):
        raise ValueError("latest must be an integer from 1 to 128.")
    if type(max_content_chars) is not int or not 20 <= max_content_chars <= 1000:
        raise ValueError("max_content_chars must be between 20 and 1000.")
    if type(include_trace) is not bool:
        raise ValueError("include_trace must be a boolean.")

    state = restore_thread_state(graph, thread_id)
    indexed = list(enumerate(state.messages, start=1))
    response_ids: dict[str, str | None] = {}
    request_ids: dict[str, str | None] = {}
    for message in state.messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                call_id = call.get("id")
                if isinstance(call_id, str) and call_id:
                    request_ids[call_id] = (
                        message.id if call_id not in request_ids else None
                    )
        elif isinstance(message, ToolMessage):
            call_id = message.tool_call_id
            response_ids[call_id] = (
                message.id if call_id not in response_ids else None
            )

    if message_type is not None:
        indexed = [(index, item) for index, item in indexed if item.type == message_type]
    if latest is not None:
        indexed = indexed[-latest:]

    views: list[MessageView] = []
    for position, message in indexed:
        content, chars, truncated = _preview(message.content, max_content_chars)
        calls: tuple[ToolCallView, ...] = ()
        if isinstance(message, AIMessage):
            call_views: list[ToolCallView] = []
            for call in message.tool_calls:
                call_id = call.get("id")
                args, _, args_truncated = _preview(call.get("args", {}), max_content_chars)
                call_views.append(ToolCallView(
                    name=str(call.get("name", "")),
                    call_id=call_id if isinstance(call_id, str) else None,
                    arguments_preview=args, arguments_truncated=args_truncated,
                    response_message_id=response_ids.get(call_id),
                ))
            calls = tuple(call_views)
        views.append(MessageView(
            position=position, kind=message.type, message_id=message.id,
            content_preview=content, content_chars=chars, content_truncated=truncated,
            tool_calls=calls,
            tool_call_id=message.tool_call_id if isinstance(message, ToolMessage) else None,
            request_message_id=request_ids.get(message.tool_call_id)
            if isinstance(message, ToolMessage) else None,
            tool_status=message.status if isinstance(message, ToolMessage) else None,
            invalid_tool_call_count=len(message.invalid_tool_calls)
            if isinstance(message, AIMessage) else 0,
        ))

    traces: tuple[TraceView, ...] = ()
    if include_trace:
        trace_views = []
        for entry in state.execution_trace[-10:]:
            note, _, truncated = _preview(entry.note, max_content_chars)
            trace_views.append(TraceView(
                node=entry.node, received_stage=entry.received_stage,
                note_preview=note, note_truncated=truncated,
            ))
        traces = tuple(trace_views)
    return ConversationView(
        thread_id=thread_id, total_messages=len(state.messages),
        messages=tuple(views), traces=traces,
    )


def format_conversation(view: ConversationView) -> str:
    """Render one already inspected thread as compact, single-line entries."""
    lines = [
        f"Thread {view.thread_id}: showing {len(view.messages)} of {view.total_messages} messages"
    ]
    if not view.messages:
        lines.append("(no messages)")
    for item in view.messages:
        suffix = " [truncated]" if item.content_truncated else ""
        lines.append(
            f"[{item.position}] {item.kind.upper()} id={item.message_id or '(missing)'}: "
            f"{item.content_preview}{suffix}"
        )
        for call in item.tool_calls:
            args_suffix = " [truncated]" if call.arguments_truncated else ""
            lines.append(
                f"    call {call.name} id={call.call_id or '(missing)'} "
                f"args={call.arguments_preview}{args_suffix} "
                f"response={call.response_message_id or '(none)'}"
            )
        if item.tool_call_id is not None:
            lines.append(
                f"    response to call={item.tool_call_id} "
                f"request={item.request_message_id or '(none)'} status={item.tool_status}"
            )
        if item.invalid_tool_call_count:
            lines.append(f"    invalid tool calls: {item.invalid_tool_call_count}")
    if view.traces:
        lines.append("Execution trace (latest 10):")
        for entry in view.traces:
            suffix = " [truncated]" if entry.note_truncated else ""
            lines.append(
                f"    {entry.node} from {entry.received_stage}: {entry.note_preview}{suffix}"
            )
    return "\n".join(lines)
