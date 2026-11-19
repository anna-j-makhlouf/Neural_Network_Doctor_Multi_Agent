"""Explicit live Gemini evaluation demo using synthetic experiment metrics."""

from __future__ import annotations

import argparse
import sys

from neural_network_doctor.agents.evaluation import assess_evaluation
from neural_network_doctor.graph.evaluation_workflow import invoke_evaluation_graph
from neural_network_doctor.graph.state import (
    DoctorState, ExperimentProtocol, ExperimentResult, OptimizationObjective,
)
from neural_network_doctor.utils.gemini import (
    GeminiConfigurationError, create_gemini_client, load_gemini_config,
)


def synthetic_state() -> DoctorState:
    """Build a compatible example; no model file or training run is involved."""
    objective = OptimizationObjective(metric_name="validation_accuracy", direction="maximize")
    protocol = ExperimentProtocol(
        dataset_ref="synthetic-classification-data",
        validation_split_ref="synthetic-fixed-validation-split",
        optimization_objective=objective,
        training_epochs=10,
        random_seed=42,
        initialization="from_scratch",
    )
    return DoctorState(
        model_ref="synthetic-baseline.keras",
        dataset_ref=protocol.dataset_ref,
        optimization_objective=objective,
        baseline_metrics={"validation_accuracy": 0.72},
        baseline_protocol=protocol,
        experiment_protocol=protocol,
        current_experiment=2,
        max_experiments=3,
        experiment_history=[
            ExperimentResult(
                experiment_number=1,
                validation_metrics={"validation_accuracy": 0.79},
                model_ref="synthetic-experiment-1.keras",
                protocol=protocol,
            ),
            ExperimentResult(
                experiment_number=2,
                validation_metrics={"validation_accuracy": 0.76},
                model_ref="synthetic-experiment-2.keras",
                protocol=protocol,
            ),
        ],
        stage="training",
    )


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
    parser.add_argument(
        "--retry-invalid-response", action="store_true",
        help="Allow one correction attempt after a structured response fails validation.",
    )
    args = parser.parse_args(argv)
    print("All performance numbers are synthetic; no Keras model was loaded, modified, or trained.")
    state = synthetic_state()
    assessment = assess_evaluation(state)
    print(f"Objective: {assessment.objective.direction} {assessment.objective.metric_name}")
    print(f"Baseline score: {assessment.baseline_score}")
    for item in assessment.comparisons:
        print(
            f"Experiment {item.experiment_number}: {item.score}; "
            f"difference from baseline {item.difference_from_baseline:+}; {item.outcome}"
        )
    print(
        f"Best measured candidate: {assessment.best_measured.label} "
        f"({assessment.best_measured.score})"
    )
    print(f"Remaining attempt budget: {assessment.remaining_attempts}")
    try:
        config = load_gemini_config()
    except GeminiConfigurationError as exc:
        print(f"Evaluation demo failed: {exc}", file=sys.stderr)
        return 2
    print(f"Calling Gemini model {config.model} for qualitative interpretation...")
    try:
        result = invoke_evaluation_graph(
            state, client_factory=lambda: create_gemini_client(config),
            debug_validation=args.debug_validation,
            debug_api=args.debug_api,
            retry_invalid_response=args.retry_invalid_response,
        )
    except Exception:
        print("Evaluation demo failed: graph execution error.", file=sys.stderr)
        return 1
    if result.errors:
        print(f"Evaluation demo failed: {result.errors[-1]}", file=sys.stderr)
        return 1
    print(f"Evaluation summary: {result.evaluation_summary}")
    for finding in result.evaluation_findings:
        print(f"- {finding}")
    print(f"Decision: {result.evaluation_decision}")
    print("No neural network was loaded, modified, or trained.")
    print("Evaluation demo succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
