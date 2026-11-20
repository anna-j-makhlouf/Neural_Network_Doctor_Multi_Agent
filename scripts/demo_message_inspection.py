"""Inspect synthetic Task 17 checkpoints without Gemini or training."""

from __future__ import annotations

import argparse

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from neural_network_doctor.graph.memory import (
    build_memory_graph, inspect_thread, start_memory_thread,
)
from neural_network_doctor.graph.message_inspection import (
    format_conversation, inspect_messages,
)
from neural_network_doctor.graph.state import DoctorState, ExecutionTrace


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--thread", choices=("session-A", "session-B"), default="session-A")
    parser.add_argument("--type", choices=("human", "ai", "tool", "system"))
    parser.add_argument("--latest", type=int, default=20)
    parser.add_argument("--all", action="store_true", help="Show all messages after type filtering.")
    parser.add_argument("--trace", action="store_true", help="Show recent execution traces.")
    args = parser.parse_args(argv)

    graph = build_memory_graph(InMemorySaver())
    start_memory_thread(graph, "session-A", DoctorState(
        stage="finished",
        messages=[
            HumanMessage(content="What might explain the validation gap?", id="a-human-1"),
            AIMessage(content="I will retrieve a source.", id="a-ai-1", tool_calls=[{
                "name": "retrieve_neural_network_research",
                "args": {"query": "overfitting dropout"},
                "id": "a-call-1", "type": "tool_call",
            }]),
            ToolMessage(content="Synthetic source excerpt about dropout.", id="a-tool-1",
                        name="retrieve_neural_network_research", tool_call_id="a-call-1"),
            AIMessage(content="A controlled dropout test is a hypothesis, not a guarantee.",
                      id="a-ai-2"),
        ],
        execution_trace=[ExecutionTrace(
            node="research", received_stage="diagnosis",
            note="Synthetic research tool exchange recorded.",
        )],
    ))
    start_memory_thread(graph, "session-B", DoctorState(
        stage="finished", messages=[HumanMessage(content="Separate local session", id="b-human-1")],
    ))
    before = inspect_thread(graph, args.thread).checkpoint_ids
    view = inspect_messages(
        graph, args.thread, message_type=args.type,
        latest=None if args.all else args.latest, include_trace=args.trace,
    )
    after = inspect_thread(graph, args.thread).checkpoint_ids
    if before != after:
        raise AssertionError("Message inspection changed checkpoint history")
    print("TASK 18 — MESSAGE INSPECTION (synthetic offline messages)")
    print(format_conversation(view))
    print("Checkpoint unchanged: yes; training calls: 0; experiment calls: 0; Gemini calls: 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
