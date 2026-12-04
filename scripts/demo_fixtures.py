"""Synthetic state and scripted agent responses shared by offline demos and tests."""

from __future__ import annotations

from unittest.mock import MagicMock

from neural_network_doctor.agents.research import ResearchSource
from neural_network_doctor.graph.state import (
    DoctorState,
    ExperimentProtocol,
    ExperimentResult,
    OptimizationObjective,
)


# This excerpt is a manually supplied example, not a RAG retrieval result.
DEMO_SOURCES = (
    ResearchSource(
        source_id="keras_dropout",
        title="Keras Dropout documentation",
        source_reference="https://keras.io/api/layers/regularization_layers/dropout/",
        excerpt=(
            "Dropout randomly sets input units to zero during training and "
            "can help prevent overfitting."
        ),
    ),
)


def synthetic_state(*, with_history: bool) -> DoctorState:
    """Supply fictional observations; history predates this graph invocation."""
    objective = OptimizationObjective(metric_name="validation_accuracy", direction="maximize")
    protocol = ExperimentProtocol(
        dataset_ref="synthetic-classification-data",
        validation_split_ref="synthetic-fixed-validation-split",
        optimization_objective=objective,
        training_epochs=10,
        random_seed=42,
        initialization="from_scratch",
    )
    history = [
        ExperimentResult(
            experiment_number=1,
            validation_metrics={"validation_accuracy": 0.79},
            model_ref="synthetic-existing-experiment.keras",
            protocol=protocol,
        )
    ] if with_history else []
    return DoctorState(
        model_ref="synthetic-baseline.keras",
        architecture_summary="Fictional dense classification model with two hidden layers.",
        dataset_ref=protocol.dataset_ref,
        dataset_summary="Fictional binary classification dataset; class balance unknown.",
        # This synthetic diagnostic observation is separate from the records
        # used for the comparable baseline/experiment evaluation below.
        evaluation_metrics={
            "training_accuracy": 0.97,
            "validation_accuracy": 0.71,
            "training_loss": 0.10,
            "validation_loss": 0.88,
        },
        optimization_objective=objective,
        baseline_metrics={"validation_accuracy": 0.72},
        baseline_protocol=protocol,
        experiment_protocol=protocol,
        experiment_history=history,
        current_experiment=len(history),
        max_experiments=3,
    )


def mocked_clients() -> tuple[MagicMock, MagicMock, MagicMock, MagicMock]:
    """Provide one independent structured response per eligible agent."""
    responses: tuple[dict[str, object], ...] = (
        {
            "findings": [{
                "issue": "Possible overfitting",
                "evidence": (
                    "Latest evaluation training accuracy is 0.97 and "
                    "latest evaluation validation accuracy is 0.71."
                ),
                "certainty": "suspected",
            }],
            "summary": "The paired accuracy values suggest a possible generalization concern.",
        },
        {
            "recommendations": [{
                "source_id": "keras_dropout",
                "related_issue": "Possible overfitting",
                "recommendation": "Consider testing dropout as a regularization option.",
                "supporting_quote": "can help prevent overfitting",
                "supporting_rationale": (
                    "The excerpt discusses dropout for overfitting; "
                    "the model-specific effect is unknown."
                ),
            }],
            "summary": "The supplied source describes a possible experiment.",
        },
        {
            "proposals": [{
                "kind": "dropout",
                "parameters": {"rate": 0.25},
                "rationale": "Test this supported change for a suspected issue.",
                "research_evidence_index": 0,
            }],
            "summary": "A controlled experiment is proposed; improvement is unmeasured.",
        },
        {
            "interpretation": "improvement_observed",
            "findings": ["A single measured run needs confirmation."],
            "summary": "The evidence warrants cautious interpretation.",
            "recommended_decision": "continue",
            "rationale": "Another controlled attempt may help assess repeatability.",
        },
    )
    clients = tuple(MagicMock(name=f"offline_{name}_client") for name in (
        "diagnosis", "research", "modification", "evaluation"
    ))
    for client, response in zip(clients, responses):
        client.with_structured_output.return_value.invoke.return_value = response
    return clients  # type: ignore[return-value]
