"""Explicit internal metrics and normalization of Keras evaluation dictionaries."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, model_validator


Accuracy = Annotated[FiniteFloat, Field(ge=0.0, le=1.0)]
ACCURACY_ALIASES = frozenset(
    {"accuracy", "binary_accuracy", "categorical_accuracy", "sparse_categorical_accuracy"}
)
SUPPORTED_KERAS_METRICS = ACCURACY_ALIASES | {"loss"}


class _MetricRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class StandardMetrics(_MetricRecord):
    """Measured classification metrics for one validation evaluation.

    At least one validation metric is required. Training values are optional;
    unavailable measurements remain ``None`` rather than being estimated.
    """

    validation_accuracy: Accuracy | None = None
    validation_loss: FiniteFloat | None = None
    training_accuracy: Accuracy | None = None
    training_loss: FiniteFloat | None = None

    @model_validator(mode="after")
    def require_validation_metric(self) -> StandardMetrics:
        if self.validation_accuracy is None and self.validation_loss is None:
            raise ValueError("at least one validation metric is required")
        return self


class MetricHistory(_MetricRecord):
    """Optional per-epoch series using the same explicit metric names."""

    validation_accuracy: list[Accuracy] | None = None
    validation_loss: list[FiniteFloat] | None = None
    training_accuracy: list[Accuracy] | None = None
    training_loss: list[FiniteFloat] | None = None


def normalize_keras_evaluation(evaluation: Mapping[str, object]) -> StandardMetrics:
    """Map supported ``model.evaluate(return_dict=True)`` keys to internal names.

    A single accuracy alias and/or ``loss`` may be present. Multiple accuracy
    aliases are ambiguous even if their measured values happen to match.
    Unknown metrics require an explicit future mapping and are rejected here.
    """
    if not isinstance(evaluation, Mapping):
        raise TypeError("Keras evaluation results must be a dictionary")
    if not all(isinstance(name, str) for name in evaluation):
        raise ValueError("Keras metric names must be strings")

    unsupported = set(evaluation) - SUPPORTED_KERAS_METRICS
    if unsupported:
        raise ValueError(f"Unsupported Keras metric(s): {', '.join(sorted(unsupported))}")

    accuracy_names = ACCURACY_ALIASES.intersection(evaluation)
    if len(accuracy_names) > 1:
        raise ValueError(
            f"Ambiguous accuracy metrics: {', '.join(sorted(accuracy_names))}"
        )

    if not evaluation:
        raise ValueError("No supported validation metrics were provided")
    for name, value in evaluation.items():
        if value is None:
            raise ValueError(f"Keras metric {name} has no numeric value")

    standardized: dict[str, object] = {}
    if "loss" in evaluation:
        standardized["validation_loss"] = evaluation["loss"]
    if accuracy_names:
        accuracy_name = next(iter(accuracy_names))
        standardized["validation_accuracy"] = evaluation[accuracy_name]
    return StandardMetrics.model_validate(standardized)
