"""Validated, serializable data shared by future workflow stages.

Task 2B must choose LangGraph reducers for ``messages`` and
``experiment_history`` before nodes return append-only partial updates.
Without reducers, a graph update replaces the entire value of either field.
"""

from __future__ import annotations

from typing import Annotated, Literal

from langchain_core.messages import AnyMessage
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictBool,
    StrictInt,
    StrictStr,
    StringConstraints,
    field_validator,
    model_validator,
)


NonEmptyStr = Annotated[StrictStr, StringConstraints(strip_whitespace=True, min_length=1)]
NonNegativeInt = Annotated[StrictInt, Field(ge=0)]
PositiveInt = Annotated[StrictInt, Field(gt=0)]
MetricValues = dict[NonEmptyStr, FiniteFloat]


def _is_unit_interval_metric(name: str) -> bool:
    """Recognize common classification scores reported on a 0–1 scale."""
    normalized = name.lower()
    for prefix in ("train_", "val_", "validation_", "test_"):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix) :]
            break
    unit_interval_names = {"acc", "accuracy", "precision", "recall", "f1", "f1_score", "auc"}
    unit_interval_suffixes = (
        "_accuracy", "_precision", "_recall", "_f1", "_f1_score", "_auc"
    )
    return normalized in unit_interval_names or normalized.endswith(unit_interval_suffixes)


def _validate_metric_values(values: MetricValues) -> MetricValues:
    for name, value in values.items():
        if _is_unit_interval_metric(name) and not 0 <= value <= 1:
            raise ValueError(f"{name} must be on a 0–1 scale")
    return values


class _StateRecord(BaseModel):
    """Prevent field reassignment; use validated copies for state changes."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class OptimizationObjective(_StateRecord):
    """Metric to optimize and its explicit direction."""

    metric_name: NonEmptyStr
    direction: Literal["minimize", "maximize"]
    description: NonEmptyStr | None = None

    @model_validator(mode="after")
    def check_direction(self) -> OptimizationObjective:
        metric = self.metric_name.lower()
        if _is_unit_interval_metric(metric) and self.direction != "maximize":
            raise ValueError(f"{self.metric_name} must be maximized")
        if (metric == "loss" or metric.endswith("_loss")) and self.direction != "minimize":
            raise ValueError(f"{self.metric_name} must be minimized")
        return self


class DiagnosisFinding(_StateRecord):
    """A suspected or confirmed issue with supporting evidence."""

    issue: NonEmptyStr
    evidence: NonEmptyStr
    certainty: Literal["suspected", "confirmed"] = "suspected"


class ResearchEvidence(_StateRecord):
    """A recommendation with an attributable source identifier or URL."""

    source: NonEmptyStr
    recommendation: NonEmptyStr


class ModificationProposal(_StateRecord):
    """A supported change; parameter-specific rules belong to Task 6."""

    kind: Literal["learning_rate", "dropout", "l2", "layer_width", "early_stopping"]
    parameters: dict[NonEmptyStr, StrictBool | StrictInt | FiniteFloat | StrictStr] = Field(
        default_factory=dict
    )
    rationale: NonEmptyStr


class ExperimentResult(_StateRecord):
    """Small validation result for one completed experiment."""

    experiment_number: PositiveInt
    validation_metrics: MetricValues = Field(min_length=1)
    model_ref: NonEmptyStr | None = None

    @field_validator("validation_metrics")
    @classmethod
    def check_metrics(cls, values: MetricValues) -> MetricValues:
        return _validate_metric_values(values)


class DoctorState(_StateRecord):
    """Shared metadata and small results for the neural network doctor.

    ``current_experiment`` counts attempts started, including unsuccessful ones;
    zero means no improvement experiment has started. History contains completed
    results only. Keras objects, datasets, and tensors must stay outside state.
    """

    model_ref: NonEmptyStr | None = None
    architecture_summary: NonEmptyStr | None = None
    training_history: dict[NonEmptyStr, list[FiniteFloat]] = Field(default_factory=dict)
    evaluation_metrics: MetricValues = Field(default_factory=dict)
    dataset_ref: NonEmptyStr | None = None
    dataset_summary: NonEmptyStr | None = None
    optimization_objective: OptimizationObjective | None = None

    diagnosis_findings: list[DiagnosisFinding] = Field(default_factory=list)
    research_evidence: list[ResearchEvidence] = Field(default_factory=list)
    proposed_modifications: list[ModificationProposal] = Field(default_factory=list)
    evaluation_findings: list[NonEmptyStr] = Field(default_factory=list)
    evaluation_decision: Literal["continue", "stop"] | None = None

    baseline_metrics: MetricValues = Field(default_factory=dict)
    experiment_history: list[ExperimentResult] = Field(default_factory=list)
    current_experiment: NonNegativeInt = 0
    max_experiments: PositiveInt = 3
    best_model_ref: NonEmptyStr | None = None
    best_validation_score: FiniteFloat | None = None

    stage: Literal[
        "input",
        "inspection",
        "diagnosis",
        "research",
        "modification",
        "training",
        "evaluation",
        "finished",
    ] = "input"
    errors: list[NonEmptyStr] = Field(default_factory=list)
    warnings: list[NonEmptyStr] = Field(default_factory=list)
    final_report: NonEmptyStr | None = None
    messages: list[AnyMessage] = Field(default_factory=list)

    @field_validator("evaluation_metrics", "baseline_metrics")
    @classmethod
    def check_metrics(cls, values: MetricValues) -> MetricValues:
        return _validate_metric_values(values)

    @field_validator("training_history")
    @classmethod
    def check_training_history(
        cls, values: dict[str, list[float]]
    ) -> dict[str, list[float]]:
        for name, observations in values.items():
            if _is_unit_interval_metric(name):
                for value in observations:
                    if not 0 <= value <= 1:
                        raise ValueError(f"{name} must be on a 0–1 scale")
        return values

    @model_validator(mode="after")
    def check_experiments(self) -> DoctorState:
        if self.current_experiment > self.max_experiments:
            raise ValueError("current_experiment cannot exceed max_experiments")
        if len(self.experiment_history) > self.current_experiment:
            raise ValueError("experiment_history cannot exceed current_experiment")
        previous_number = 0
        for result in self.experiment_history:
            number = result.experiment_number
            if number <= previous_number or number > self.current_experiment:
                raise ValueError(
                    "experiment_history numbers must increase and not exceed current_experiment"
                )
            previous_number = number
        if self.best_validation_score is not None and self.optimization_objective:
            _validate_metric_values(
                {self.optimization_objective.metric_name: self.best_validation_score}
            )
        return self

    def with_updates(self, **changes: object) -> DoctorState:
        """Return a fully validated copy, preserving fields not in ``changes``.

        Pydantic's ``model_copy(update=...)`` does not validate the supplied
        updates, so rebuild from serialized field values instead.
        """
        values = self.model_dump(mode="python")
        values.update(changes)
        return type(self).model_validate(values)
