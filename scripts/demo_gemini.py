"""Make one explicitly requested live Gemini call through the demo graph."""

from __future__ import annotations

import sys

from langchain_core.messages import AIMessage, HumanMessage

from neural_network_doctor.graph.gemini_workflow import (
    DEMO_PROMPT,
    invoke_gemini_demo_graph,
)
from neural_network_doctor.graph.state import DoctorState
from neural_network_doctor.utils.gemini import (
    GeminiConfigurationError,
    create_gemini_client,
    load_gemini_config,
)


def main() -> int:
    try:
        config = load_gemini_config()
    except GeminiConfigurationError as exc:
        print(f"Gemini demo failed: {exc}", file=sys.stderr)
        return 2

    print(f"Calling Gemini model {config.model}...")
    initial_state = DoctorState(messages=[HumanMessage(content=DEMO_PROMPT)])
    try:
        result = invoke_gemini_demo_graph(
            initial_state,
            client_factory=lambda: create_gemini_client(config),
        )
    except Exception:
        print("Gemini demo failed: graph execution error.", file=sys.stderr)
        return 1

    if result.errors:
        print(f"Gemini demo failed: {result.errors[-1]}", file=sys.stderr)
        return 1
    answer = result.messages[-1] if result.messages else None
    if not isinstance(answer, AIMessage) or not answer.text.strip():
        print("Gemini demo failed: no valid response was returned.", file=sys.stderr)
        return 1
    print("Gemini response:")
    print(answer.text)
    print("Gemini demo succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
