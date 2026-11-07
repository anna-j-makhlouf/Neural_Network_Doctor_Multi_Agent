"""Explicit internal metrics and normalization of Keras metric dictionaries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated

from pydantic import (
    BaseModel, ConfigDict, Field, FiniteFloat, StrictStr, StringConstraints,
    model_validator,
)


Accuracy = Annotated[FiniteFloat, Field(ge=0.0, le=1.0)]
ACCURACY_ALIASES = frozenset(
    {"accuracy", "binary_accuracy", "categorical_accuracy", "sparse_categorical_accuracy"}
)
SUPPORTED_KERAS_METRICS = ACCURACY_ALIASES | {"loss"}
KERAS_HISTORY_STANDARD_NAMES = SUPPORTED_KERAS_METRICS | {"val_loss"} | {
    f"val_{alias}" for alias in ACCURACY_ALIASES
}
RESERVED_METRIC_NAMES = SUPPORTED_KERAS_METRICS | {
    "validation_accuracy", "validation_loss", "training_accuracy", "training_loss"
}
RESERVED_HISTORY_NAMES = KERAS_HISTORY_STANDARD_NAMES | RESERVED_METRIC_NAMES
MetricName = Annotated[StrictStr, StringConstraints(min_length=1)]


def _check_additional_names(
    names: Mapping[str, object], reserved: set[str] | frozenset[str]
) -> None:
    for name in names:
        if not name.strip() or name != name.strip():
            raise ValueError(
                "Additional metric names must be nonempty and have no surrounding whitespace"
            )
    collisions = reserved.intersection(names)
    if collisions:
        raise ValueError(f"Additional metric name is reserved: {', '.join(sorted(collisions))}")


class _MetricRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class StandardMetrics(_MetricRecord):
    """Measured classification metrics for one validation evaluation.

    At least one measured metric is required. Additional names carry no
    optimization semantics; unavailable measurements remain ``None``.
    """

    validation_accuracy: Accuracy | None = None
    validation_loss: FiniteFloat | None = None
    training_accuracy: Accuracy | None = None
    training_loss: FiniteFloat | None = None
    additional_metrics: dict[MetricName, FiniteFloat] = Field(default_factory=dict)

    @model_validator(mode="after")
    def require_measured_metric(self) -> StandardMetrics:
        if (
            self.validation_accuracy is None
            and self.validation_loss is None
            and not self.additional_metrics
        ):
            raise ValueError("at least one measured metric is required")
        _check_additional_names(self.additional_metrics, RESERVED_METRIC_NAMES)
        return self


class MetricHistory(_MetricRecord):
    """Optional per-epoch series using the same explicit metric names."""

    validation_accuracy: list[Accuracy] | None = None
    validation_loss: list[FiniteFloat] | None = None
    training_accuracy: list[Accuracy] | None = None
    training_loss: list[FiniteFloat] | None = None
    additional_metrics: dict[MetricName, list[FiniteFloat]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_series(self) -> MetricHistory:
        series = [
            value
            for value in (
                self.validation_accuracy,
                self.validation_loss,
                self.training_accuracy,
                self.training_loss,
            )
            if value is not None
        ] + list(self.additional_metrics.values())
        if not series:
            raise ValueError("at least one history series is required")
        if any(len(value) == 0 for value in series):
            raise ValueError("history series cannot be empty")
        if len({len(value) for value in series}) != 1:
            raise ValueError("history series must have consistent epoch counts")
        _check_additional_names(self.additional_metrics, RESERVED_HISTORY_NAMES)
        return self


def normalize_keras_evaluation(evaluation: Mapping[str, object]) -> StandardMetrics:
    """Map supported ``model.evaluate(return_dict=True)`` keys to internal names.

    A single accuracy alias and/or ``loss`` may be present. Multiple accuracy
    aliases are ambiguous even if their measured values happen to match.
    Unknown named metrics are retained separately and cannot be objectives.
    """
    if not isinstance(evaluation, Mapping):
        raise TypeError("Keras evaluation results must be a dictionary")
    if not all(isinstance(name, str) for name in evaluation):
        raise ValueError("Keras metric names must be strings")

    accuracy_names = ACCURACY_ALIASES.intersection(evaluation)
    if len(accuracy_names) > 1:
        raise ValueError(
            f"Ambiguous accuracy metrics: {', '.join(sorted(accuracy_names))}"
        )

    if not evaluation:
        raise ValueError("No evaluation metrics were provided")
    for name, value in evaluation.items():
        if not name.strip() or name != name.strip():
            raise ValueError(
                "Keras metric names must be nonempty and have no surrounding whitespace"
            )
        if value is None:
            raise ValueError(f"Keras metric {name} has no numeric value")

    standardized: dict[str, object] = {}
    if "loss" in evaluation:
        standardized["validation_loss"] = evaluation["loss"]
    if accuracy_names:
        accuracy_name = next(iter(accuracy_names))
        standardized["validation_accuracy"] = evaluation[accuracy_name]
    standardized["additional_metrics"] = {
        name: value for name, value in evaluation.items()
        if name not in SUPPORTED_KERAS_METRICS
    }
    return StandardMetrics.model_validate(standardized)


def normalize_keras_history(history: object) -> MetricHistory:
    """Normalize measured Keras History.history series without fitting a model."""
    source = getattr(history, "history", history)
    if not isinstance(source, Mapping):
        raise TypeError("Keras history must be a mapping or have a .history mapping")
    if not source:
        raise ValueError("Keras history is empty")
    if not all(
        isinstance(name, str) and name.strip() and name == name.strip()
        for name in source
    ):
        raise ValueError(
            "Keras history metric names must be nonempty strings without surrounding whitespace"
        )
    for prefix in ("", "val_"):
        aliases = {f"{prefix}{alias}" for alias in ACCURACY_ALIASES}.intersection(source)
        if len(aliases) > 1:
            raise ValueError(
                f"Ambiguous {prefix or 'training '}accuracy metrics: "
                f"{', '.join(sorted(aliases))}"
            )
    normalized: dict[str, object] = {}
    additional: dict[str, object] = {}
    for name, values in source.items():
        if isinstance(values, (str, bytes, Mapping)) or not isinstance(values, Sequence):
            raise ValueError(f"Keras history {name} must be a nonempty numeric series")
        if not values:
            raise ValueError(f"Keras history {name} cannot be empty")
        if name not in KERAS_HISTORY_STANDARD_NAMES:
            additional[name] = values
            continue
        if name == "loss":
            field = "training_loss"
        elif name == "val_loss":
            field = "validation_loss"
        elif name.startswith("val_"):
            field = "validation_accuracy"
        else:
            field = "training_accuracy"
        normalized[field] = values
    normalized["additional_metrics"] = additional
    return MetricHistory.model_validate(normalized)
