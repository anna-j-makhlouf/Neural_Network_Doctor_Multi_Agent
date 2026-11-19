"""Explicit live Gemini modification demo with synthetic, supplied context."""

from __future__ import annotations

import argparse
import sys

from neural_network_doctor.graph.modification_workflow import invoke_modification_graph
from neural_network_doctor.graph.state import DiagnosisFinding, DoctorState, ResearchEvidence
from neural_network_doctor.utils.gemini import (
    GeminiConfigurationError, create_gemini_client, load_gemini_config,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--debug-api", action="store_true",
        help="Show allowlisted provider error metadata if the API request fails.",
    )
    args = parser.parse_args([] if argv is None else argv)
    print("Synthetic diagnosis and manually supplied research guidance; no model is modified or trained.")
    state = DoctorState(
        diagnosis_findings=[DiagnosisFinding(
            issue="Possible overfitting",
            evidence="Synthetic training accuracy is 0.97; validation accuracy is 0.71.",
            certainty="suspected",
        )],
        diagnosis_summary="The synthetic accuracy gap suggests a generalization concern.",
        research_evidence=[
            ResearchEvidence(
                source=(
                    "keras_dropout | Keras Dropout documentation | "
                    "https://keras.io/api/layers/regularization_layers/dropout/"
                ),
                recommendation=(
                    "For Possible overfitting: Consider testing dropout as regularization. "
                    "Supporting excerpt: Dropout randomly sets input units to zero during training. "
                    "Rationale: It is a general strategy to investigate, not a measured result."
                ),
            ),
            ResearchEvidence(
                source=(
                    "keras_early_stopping | Keras EarlyStopping documentation | "
                    "https://keras.io/api/callbacks/early_stopping/"
                ),
                recommendation=(
                    "For Possible overfitting: Consider testing early stopping on validation loss. "
                    "Supporting excerpt: EarlyStopping stops training when a monitored metric stops improving. "
                    "Rationale: This is a possible controlled experiment."
                ),
            ),
        ],
        research_summary="Manually supplied documentation examples suggest cautious experiments.",
        stage="research",
    )
    try:
        config = load_gemini_config()
    except GeminiConfigurationError as exc:
        print(f"Modification demo failed: {exc}", file=sys.stderr)
        return 2
    print(f"Calling Gemini model {config.model} with {len(state.research_evidence)} supplied recommendations...")
    try:
        result = invoke_modification_graph(
            state, client_factory=lambda: create_gemini_client(config),
            debug_api=args.debug_api,
        )
    except Exception:
        print("Modification demo failed: graph execution error.", file=sys.stderr)
        return 1
    if result.errors:
        print(f"Modification demo failed: {result.errors[-1]}", file=sys.stderr)
        return 1
    print(f"Modification summary: {result.modification_summary}")
    if not result.proposed_modifications:
        print("No responsible modification was proposed.")
    for proposal in result.proposed_modifications:
        print(f"- {proposal.kind}: {proposal.parameters}")
        print(f"  Rationale: {proposal.rationale}")
        if proposal.research_evidence_index is not None:
            support = state.research_evidence[proposal.research_evidence_index]
            print(f"  Supported by supplied recommendation {proposal.research_evidence_index}: {support.recommendation}")
            print(f"  Supplied source: {support.source}")
    print("No neural network was modified or trained.")
    print("Modification demo succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
