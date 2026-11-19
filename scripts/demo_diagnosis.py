"""Explicit live Gemini diagnosis of clearly synthetic example measurements."""

from __future__ import annotations

import argparse
import sys

from neural_network_doctor.graph.diagnosis_workflow import invoke_diagnosis_graph
from neural_network_doctor.graph.state import DoctorState
from neural_network_doctor.utils.gemini import GeminiConfigurationError, create_gemini_client, load_gemini_config
from neural_network_doctor.utils.metrics import StandardMetrics


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--debug-validation", action="store_true",
        help="Show safe schema or claim-rejection reasons if validation fails.",
    )
    parser.add_argument(
        "--debug-api", action="store_true",
        help="Show allowlisted provider error metadata if the API request fails.",
    )
    args = parser.parse_args(argv)
    print("Synthetic example only; these metrics were not measured from a trained model.")
    state = DoctorState(
        architecture_summary="Fictional dense classification model with two hidden layers.",
        dataset_summary="Fictional binary classification dataset; class balance unknown.",
        evaluation_metrics=StandardMetrics(
            training_accuracy=0.97, validation_accuracy=0.71,
            training_loss=0.10, validation_loss=0.88,
        ),
    )
    try:
        config = load_gemini_config()
    except GeminiConfigurationError as exc:
        print(f"Diagnosis demo failed: {exc}", file=sys.stderr)
        return 2
    print(f"Calling Gemini model {config.model} for structured diagnosis...")
    try:
        result = invoke_diagnosis_graph(
            state,
            client_factory=lambda: create_gemini_client(config),
            debug_validation=args.debug_validation,
            debug_api=args.debug_api,
        )
    except Exception:
        print("Diagnosis demo failed: graph execution error.", file=sys.stderr)
        return 1
    if result.errors:
        print(f"Diagnosis demo failed: {result.errors[-1]}", file=sys.stderr)
        return 1
    print(f"Diagnosis summary: {result.diagnosis_summary}")
    if not result.diagnosis_findings:
        print("No supported findings were returned; evidence may be insufficient.")
    for finding in result.diagnosis_findings:
        print(f"- {finding.issue} [{finding.certainty}]")
        print(f"  Evidence: {finding.evidence}")
    print("Diagnosis demo succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
