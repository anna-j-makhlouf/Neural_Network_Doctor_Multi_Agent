"""Read-only checkpoint restoration and bounded message updates for DoctorState.

This uses a dedicated read-only graph with the existing routing safety policy.
It never invokes agents, experiment tools, or Keras when reading or updating a
completed checkpoint.
The caller owns and reuses the InMemorySaver for as long as the session lives.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import islice

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from neural_network_doctor.graph.conditional_routing import routing_choice
from neural_network_doctor.graph.state import DoctorState


MAX_THREAD_ID_CHARS = 128
MAX_STATE_BYTES = 1_000_000
MAX_MESSAGES = 128
MAX_CHECKPOINTS = 64
_THREAD_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]*\Z")


class MemoryError(ValueError):
    """Invalid thread, checkpoint, or safe state update."""


@dataclass(frozen=True)
class CheckpointInfo:
    thread_id: str
    stage: str
    experiment_count: int
    best_model_ref: str | None
    message_count: int
    checkpoint_ids: tuple[str, ...]


def _state_model_types() -> list[tuple[str, str]]:
    """Every Pydantic model that can appear inside a checkpointed DoctorState."""
    import inspect

    from pydantic import BaseModel

    from neural_network_doctor.graph import state as state_module
    from neural_network_doctor.utils import metrics as metrics_module

    allowed: list[tuple[str, str]] = []
    for module in (state_module, metrics_module):
        for name, value in vars(module).items():
            if (inspect.isclass(value) and issubclass(value, BaseModel)
                    and value.__module__ == module.__name__):
                allowed.append((module.__name__, name))
    return sorted(allowed)


def make_checkpointer() -> InMemorySaver:
    """MemorySaver whose serializer explicitly allows the project's state models.

    LangGraph warns that deserializing unregistered types from checkpoints will
    be blocked in a future version; listing them keeps restoration working and
    blocks any other custom type.
    """
    from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

    return InMemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=_state_model_types()))


def thread_config(thread_id: str) -> dict[str, dict[str, str]]:
    """Build a LangGraph config from a trusted application session ID."""
    if (
        type(thread_id) is not str or not 1 <= len(thread_id) <= MAX_THREAD_ID_CHARS
        or _THREAD_ID.fullmatch(thread_id) is None
    ):
        raise MemoryError("A nonempty, bounded application thread ID is required.")
    return {"configurable": {"thread_id": thread_id}}


def build_memory_graph(checkpointer: InMemorySaver) -> CompiledStateGraph:
    """Compile a read-only state boundary with the existing routing policy."""
    if not isinstance(checkpointer, InMemorySaver):
        raise MemoryError("An application-owned InMemorySaver is required.")
    builder = StateGraph(DoctorState)

    def checkpoint(state: DoctorState) -> dict[str, object]:
        _validated_state(state)
        routing_choice(state)  # Verify existing safety policy without changing recorded facts.
        return {}

    builder.add_node("checkpoint", checkpoint)
    builder.add_edge(START, "checkpoint")
    builder.add_edge("checkpoint", END)
    return builder.compile(checkpointer=checkpointer, name="doctor_memory")


def _checked_graph(graph: CompiledStateGraph) -> CompiledStateGraph:
    if (
        not isinstance(graph, CompiledStateGraph)
        or not isinstance(graph.checkpointer, InMemorySaver)
        or graph.name != "doctor_memory"
        or set(graph.nodes) != {"__start__", "checkpoint"}
    ):
        raise MemoryError("A compiled memory-enabled DoctorState graph is required.")
    return graph


def _validated_state(values: object) -> DoctorState:
    try:
        state = DoctorState.model_validate(values)
        serialized = state.model_dump_json(warnings="error")
        if len(serialized.encode("utf-8")) > MAX_STATE_BYTES or len(state.messages) > MAX_MESSAGES:
            raise ValueError("checkpoint is oversized")
        return DoctorState.model_validate_json(serialized)
    except Exception:
        raise MemoryError("Checkpoint does not contain a valid bounded DoctorState.") from None


def restore_thread_state(graph: CompiledStateGraph, thread_id: str) -> DoctorState:
    """Read a saved snapshot; this never invokes a graph node."""
    config = thread_config(thread_id)
    snapshot = _checked_graph(graph).get_state(config)
    if not snapshot.values:
        raise MemoryError("No checkpoint exists for this thread.")
    return _validated_state(snapshot.values)


def start_memory_thread(
    graph: CompiledStateGraph, thread_id: str, initial_state: DoctorState,
) -> DoctorState:
    """Create one thread via the real routing graph; refuse accidental replay."""
    config = thread_config(thread_id)
    _checked_graph(graph)
    if graph.get_state(config).values:
        raise MemoryError("This thread already has a checkpoint; use restoration instead.")
    if type(initial_state) is not DoctorState:
        raise MemoryError("A validated DoctorState is required.")
    state = _validated_state(initial_state)
    result = graph.invoke(state.model_dump(mode="json"), config=config)
    _validated_state(result)
    return restore_thread_state(graph, thread_id)


def append_thread_messages(
    graph: CompiledStateGraph, thread_id: str, messages: tuple[BaseMessage, ...],
) -> DoctorState:
    """Append only new message IDs with LangGraph's add_messages reducer."""
    config = thread_config(thread_id)
    state = restore_thread_state(graph, thread_id)
    if type(messages) is not tuple or not messages or any(
        not isinstance(message, BaseMessage) for message in messages
    ):
        raise MemoryError("A nonempty tuple of LangChain messages is required.")
    ids = [message.id for message in (*state.messages, *messages)]
    if any(not isinstance(identifier, str) or not identifier for identifier in ids):
        raise MemoryError("Every checkpointed message must have an explicit ID.")
    if len(ids) != len(set(ids)) or len(ids) > MAX_MESSAGES:
        raise MemoryError("Message IDs must be unique and within the session limit.")
    call_ids = [
        call.get("id") for message in (*state.messages, *messages)
        if isinstance(message, AIMessage) for call in message.tool_calls
    ]
    if any(
        isinstance(message, ToolMessage) and message.tool_call_id not in call_ids
        for message in messages
    ):
        raise MemoryError("A ToolMessage must match a recorded AIMessage tool call.")
    _validated_state(state.with_updates(messages=[*state.messages, *messages]))
    if len(tuple(islice(graph.get_state_history(config), MAX_CHECKPOINTS))) >= MAX_CHECKPOINTS:
        raise MemoryError("The in-memory checkpoint limit for this thread is reached.")
    graph.update_state(config, {"messages": list(messages)})
    return restore_thread_state(graph, thread_id)


def inspect_thread(graph: CompiledStateGraph, thread_id: str, *, limit: int = 10) -> CheckpointInfo:
    """Return bounded metadata from actual LangGraph checkpoint APIs."""
    if type(limit) is not int or not 1 <= limit <= 20:
        raise MemoryError("Checkpoint history limit must be between 1 and 20.")
    state = restore_thread_state(graph, thread_id)
    config = thread_config(thread_id)
    ids = tuple(
        str(snapshot.config["configurable"]["checkpoint_id"])
        for snapshot in islice(graph.get_state_history(config), limit)
    )
    return CheckpointInfo(
        thread_id=thread_id, stage=state.stage,
        experiment_count=state.current_experiment,
        best_model_ref=state.best_model_ref,
        message_count=len(state.messages), checkpoint_ids=ids,
    )
