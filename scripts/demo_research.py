"""Explicit live research demo using synthetic diagnosis and supplied excerpts."""

from __future__ import annotations

import argparse
import sys

from neural_network_doctor.agents.research import ResearchSource
from neural_network_doctor.graph.research_workflow import invoke_research_graph
from neural_network_doctor.graph.state import DiagnosisFinding, DoctorState
from neural_network_doctor.utils.gemini import (
    GeminiConfigurationError, create_gemini_client, load_gemini_config,
)


# Manually written paraphrases of the linked Keras API documentation. These are
# supplied fixtures, not output from retrieval or a vector database.
DEMO_SOURCES = (
    ResearchSource(
        source_id="keras_dropout",
        title="Keras Dropout layer documentation",
        source_reference="https://keras.io/api/layers/regularization_layers/dropout/",
        excerpt=(
            "The Keras Dropout layer randomly sets input units to zero during "
            "training and does not drop them during inference. The documentation "
            "describes dropout as a technique that can help prevent overfitting."
        ),
    ),
    ResearchSource(
        source_id="keras_early_stopping",
        title="Keras EarlyStopping documentation",
        source_reference="https://keras.io/api/callbacks/early_stopping/",
        excerpt=(
            "Keras EarlyStopping stops training when a monitored metric has "
            "stopped improving. It can monitor validation loss and optionally "
            "restore weights from the best observed epoch."
        ),
    ),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--debug-api", action="store_true",
        help="Show allowlisted provider error metadata if the API request fails.",
    )
    args = parser.parse_args([] if argv is None else argv)
    print("Synthetic diagnosis only; source excerpts are manually supplied Keras documentation paraphrases.")
    state = DoctorState(
        diagnosis_findings=[DiagnosisFinding(
            issue="Possible overfitting",
            evidence="Synthetic training accuracy is 0.97; validation accuracy is 0.71.",
            certainty="suspected",
        )],
        diagnosis_summary="The synthetic training and validation accuracy gap suggests a generalization concern.",
        stage="diagnosis",
    )
    try:
        config = load_gemini_config()
    except GeminiConfigurationError as exc:
        print(f"Research demo failed: {exc}", file=sys.stderr)
        return 2
    print(f"Calling Gemini model {config.model} with {len(DEMO_SOURCES)} supplied excerpts...")
    try:
        result = invoke_research_graph(
            state, DEMO_SOURCES,
            client_factory=lambda: create_gemini_client(config),
            debug_api=args.debug_api,
        )
    except Exception:
        print("Research demo failed: graph execution error.", file=sys.stderr)
        return 1
    if result.errors:
        print(f"Research demo failed: {result.errors[-1]}", file=sys.stderr)
        return 1
    print(f"Research summary: {result.research_summary}")
    if not result.research_evidence:
        print("No source-supported recommendation was returned.")
    for item in result.research_evidence:
        print(f"- {item.recommendation}")
        print(f"  Supplied source: {item.source}")
    print("Research demo succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
