"""Validated, serializable data shared by future workflow stages.

LangGraph merges ``messages`` by ID with ``add_messages``. Experiment history
uses explicit complete-list replacement; callers must validate the updated
counter and list together before returning that graph update.
"""

from __future__ import annotations

from typing import Annotated, Literal

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    FiniteFloat,
    StrictBool,
    StrictInt,
    StrictStr,
    StringConstraints,
    model_validator,
)

from neural_network_doctor.utils.metrics import MetricHistory, StandardMetrics


NonEmptyStr = Annotated[StrictStr, StringConstraints(strip_whitespace=True, min_length=1)]
NonNegativeInt = Annotated[StrictInt, Field(ge=0)]
PositiveInt = Annotated[StrictInt, Field(gt=0)]
class _StateRecord(BaseModel):
    """Prevent field reassignment; use validated copies for state changes."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class OptimizationObjective(_StateRecord):
    """Metric to optimize and its explicit direction."""

    metric_name: Literal["validation_accuracy", "validation_loss"]
    direction: Literal["minimize", "maximize"]
    description: NonEmptyStr | None = None

    @model_validator(mode="after")
    def check_direction(self) -> OptimizationObjective:
        if self.metric_name == "validation_accuracy" and self.direction != "maximize":
            raise ValueError("validation_accuracy must be maximized")
        if self.metric_name == "validation_loss" and self.direction != "minimize":
            raise ValueError("validation_loss must be minimized")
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
    validation_metrics: StandardMetrics
    model_ref: NonEmptyStr | None = None


class DoctorState(_StateRecord):
    """Shared metadata and small results for the neural network doctor.

    ``current_experiment`` counts attempts started, including unsuccessful ones;
    zero means no improvement experiment has started. History contains completed
    results only. Metric summaries use ``StandardMetrics`` and per-epoch series
    use ``MetricHistory``. Keras objects, datasets, and tensors stay outside state.
    """

    model_ref: NonEmptyStr | None = None
    architecture_summary: NonEmptyStr | None = None
    training_history: MetricHistory | None = None
    evaluation_metrics: StandardMetrics | None = None
    dataset_ref: NonEmptyStr | None = None
    dataset_summary: NonEmptyStr | None = None
    optimization_objective: OptimizationObjective | None = None

    diagnosis_findings: list[DiagnosisFinding] = Field(default_factory=list)
    research_evidence: list[ResearchEvidence] = Field(default_factory=list)
    proposed_modifications: list[ModificationProposal] = Field(default_factory=list)
    evaluation_findings: list[NonEmptyStr] = Field(default_factory=list)
    evaluation_decision: Literal["continue", "stop"] | None = None

    baseline_metrics: StandardMetrics | None = None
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
    messages: Annotated[list[AnyMessage], add_messages] = Field(default_factory=list)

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
        if self.optimization_objective is not None:
            selected_metric = self.optimization_objective.metric_name
            for result in self.experiment_history:
                if getattr(result.validation_metrics, selected_metric) is None:
                    raise ValueError(
                        f"experiment {result.experiment_number} must include {selected_metric}"
                    )
            if (
                selected_metric == "validation_accuracy"
                and self.best_validation_score is not None
                and not 0 <= self.best_validation_score <= 1
            ):
                raise ValueError("best_validation_score must be on a 0–1 scale")
        elif self.best_validation_score is not None:
            raise ValueError("best_validation_score requires optimization_objective")
        return self

    def with_updates(self, **changes: object) -> DoctorState:
        """Return a fully validated copy, preserving fields not in ``changes``.

        Pydantic's ``model_copy(update=...)`` does not validate the supplied
        updates, so rebuild from serialized field values instead.
        """
        values = self.model_dump(mode="python")
        values.update(changes)
        return type(self).model_validate(values)
