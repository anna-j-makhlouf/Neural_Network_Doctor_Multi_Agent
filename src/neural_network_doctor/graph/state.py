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
    """A supported experimental change; Task 6 validates kind-specific parameters."""

    kind: Literal["learning_rate", "dropout", "l2", "layer_width", "early_stopping", "activation", "initializer", "l1", "optimizer", "gradient_clipping", "momentum", "adam_beta"]
    parameters: dict[NonEmptyStr, StrictBool | StrictInt | FiniteFloat | StrictStr] = Field(
        default_factory=dict
    )
    rationale: NonEmptyStr
    research_evidence_index: NonNegativeInt | None = None


class AttemptedModification(_StateRecord):
    """One resolved loop attempt, retaining the exact validated proposal."""

    experiment_number: PositiveInt
    proposal: ModificationProposal
    status: Literal["completed", "failed"]
    parent_model_ref: NonEmptyStr | None = None


class ExperimentProtocol(_StateRecord):
    """Settings that must match for direct experiment comparisons."""

    dataset_ref: NonEmptyStr
    validation_split_ref: NonEmptyStr
    optimization_objective: OptimizationObjective
    training_epochs: PositiveInt
    random_seed: NonNegativeInt | None = None
    initialization: Literal["from_scratch", "continue_weights"]
    # Task 14 sets these explicitly. Defaults preserve earlier recorded
    # protocol shapes while equality still detects mismatched controlled runs.
    batch_size: PositiveInt | None = None
    shuffle: StrictBool | None = None
    deterministic_execution: StrictBool | None = None
    data_fingerprint: NonEmptyStr | None = None

    def assert_compatible(self, other: ExperimentProtocol) -> None:
        if self != other:
            raise ValueError("Experiment protocols are not compatible")


class ExperimentResult(_StateRecord):
    """Small validation result for one completed experiment."""

    experiment_number: PositiveInt
    validation_metrics: StandardMetrics
    model_ref: NonEmptyStr | None = None
    protocol: ExperimentProtocol | None = None
    # Training facts that tell agents whether the change actually took effect.
    epochs_completed: PositiveInt | None = None
    # None when no EarlyStopping callback was active. False means it neither
    # stopped training nor restored an earlier epoch: no effect on the model.
    early_stopping_had_effect: StrictBool | None = None


class DataChecks(_StateRecord):
    """Python-measured facts about the data and the baseline's predictions."""

    validation_size: PositiveInt
    class_count: PositiveInt
    # Share of validation samples in the most common class: the accuracy a
    # model reaches by always predicting that class.
    validation_majority_class_share: Annotated[FiniteFloat, Field(ge=0, le=1)]
    # Distinct classes the trained baseline predicted on the validation split.
    baseline_predicted_class_count: PositiveInt
    baseline_predicts_single_class: StrictBool
    feature_abs_max: Annotated[FiniteFloat, Field(ge=0)]
    # Largest / smallest nonzero per-feature standard deviation (training split).
    feature_std_ratio: Annotated[FiniteFloat, Field(ge=1)] | None = None
    features_look_unscaled: StrictBool


class FailedExperiment(_StateRecord):
    """An attempted experiment that finished without measured results."""

    experiment_number: PositiveInt
    error: NonEmptyStr


class ExecutionTrace(_StateRecord):
    """One workflow node outcome; the list is replaced on each update."""

    node: Literal["inspection", "diagnosis", "research", "modification", "experiment", "evaluation", "routing"]
    received_stage: NonEmptyStr
    note: NonEmptyStr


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
    data_checks: DataChecks | None = None
    evaluation_metrics: StandardMetrics | None = None
    dataset_ref: NonEmptyStr | None = None
    dataset_summary: NonEmptyStr | None = None
    optimization_objective: OptimizationObjective | None = None

    diagnosis_findings: list[DiagnosisFinding] = Field(default_factory=list)
    diagnosis_summary: NonEmptyStr | None = None
    research_evidence: list[ResearchEvidence] = Field(default_factory=list)
    research_summary: NonEmptyStr | None = None
    proposed_modifications: list[ModificationProposal] = Field(default_factory=list)
    attempted_modifications: list[AttemptedModification] = Field(default_factory=list)
    modification_summary: NonEmptyStr | None = None
    evaluation_findings: list[NonEmptyStr] = Field(default_factory=list)
    evaluation_decision: Literal["continue", "stop"] | None = None
    evaluation_summary: NonEmptyStr | None = None
    routing_decision: Literal["continue", "finish"] | None = None
    routing_reason: NonEmptyStr | None = None

    baseline_metrics: StandardMetrics | None = None
    baseline_learning_rate: Annotated[FiniteFloat, Field(gt=0)] | None = None
    baseline_optimizer: NonEmptyStr | None = None
    baseline_optimizer_config: dict[str, StrictBool | StrictInt | FiniteFloat | StrictStr | None] | None = None
    build_on_best: StrictBool = False
    best_architecture_summary: NonEmptyStr | None = None
    best_learning_rate: Annotated[FiniteFloat, Field(gt=0)] | None = None
    best_optimizer: NonEmptyStr | None = None
    best_optimizer_config: dict[str, StrictBool | StrictInt | FiniteFloat | StrictStr | None] | None = None
    # Caller assertion: baseline training followed this protocol. Task 7
    # requires it for comparison but cannot independently verify the claim.
    baseline_protocol: ExperimentProtocol | None = None
    experiment_history: list[ExperimentResult] = Field(default_factory=list)
    failed_experiments: list[FailedExperiment] = Field(default_factory=list)
    current_experiment: NonNegativeInt = 0
    max_experiments: PositiveInt = 3
    experiment_protocol: ExperimentProtocol | None = None
    # Best retained candidate with a supplied model reference; an unreferenced
    # measured winner is described separately by the Evaluation Agent.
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
    execution_trace: list[ExecutionTrace] = Field(default_factory=list)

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
        failed_numbers = [failure.experiment_number for failure in self.failed_experiments]
        if failed_numbers != sorted(set(failed_numbers)) or any(
            number > self.current_experiment for number in failed_numbers
        ):
            raise ValueError("failed_experiments numbers must be unique, increasing, and started")
        if set(failed_numbers).intersection(
            result.experiment_number for result in self.experiment_history
        ):
            raise ValueError("An experiment cannot be both failed and completed")
        completed_numbers = {result.experiment_number for result in self.experiment_history}
        attempted_numbers = [item.experiment_number for item in self.attempted_modifications]
        if attempted_numbers != sorted(set(attempted_numbers)):
            raise ValueError("attempted_modifications must have unique increasing attempt numbers")
        signatures: set[tuple[object, ...]] = set()
        for item in self.attempted_modifications:
            if item.experiment_number > self.current_experiment or (
                item.status == "completed" and item.experiment_number not in completed_numbers
            ) or (
                item.status == "failed" and item.experiment_number not in failed_numbers
            ):
                raise ValueError("Attempted modification must match a resolved experiment")
            signature = (item.proposal.kind, tuple(sorted(item.proposal.parameters.items())))
            if signature in signatures:
                raise ValueError("The same modification may not be attempted twice")
            signatures.add(signature)
        if self.experiment_protocol is not None:
            if self.optimization_objective != self.experiment_protocol.optimization_objective:
                raise ValueError("experiment_protocol objective must match optimization_objective")
            if self.dataset_ref is not None and self.dataset_ref != self.experiment_protocol.dataset_ref:
                raise ValueError("experiment_protocol dataset_ref must match state dataset_ref")
            for result in self.experiment_history:
                if result.protocol != self.experiment_protocol:
                    raise ValueError("Completed experiment protocol must match experiment_protocol")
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
