
"""One authorized LangChain tool for a measured, bounded Keras experiment.

Only a proposal index crosses the model/tool boundary. The model, verified
data, training settings, output root, and validated state belong to the caller.
The context is single use even if training fails.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from threading import Lock

import tensorflow as tf
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from neural_network_doctor.graph.state import DoctorState, ModificationProposal
from neural_network_doctor.graph.experiments import blocking_errors
from neural_network_doctor.tools.model_training import (
    ContinuedTrainingOutcome, ModelTrainingError, TrainingConfig,
    TrainingExperimentOutcome, run_continued_experiment, run_controlled_experiment,
)
from neural_network_doctor.tools.training_data import PreparedTrainingData


EXPERIMENT_TOOL = "run_verified_experiment"
MAX_EXPERIMENT_RESULT_CHARS = 2_000


class ExperimentToolArguments(BaseModel):
    """The model selects only a previously validated proposal position."""

    model_config = ConfigDict(extra="forbid", strict=True)
    proposal_index: StrictInt = Field(ge=0, le=2)


class ExperimentToolContext:
    """Trusted, one-use application inputs and the measured execution result."""

    def __init__(
        self, *, state: DoctorState, source_model: tf.keras.Model,
        data: PreparedTrainingData, config: TrainingConfig, output_dir: Path,
        allowed_indices: tuple[int, ...] | None = None,
        on_event: Callable[[str], None] | None = None,
    ) -> None:
        if (
            type(state) is not DoctorState or not isinstance(source_model, tf.keras.Model)
            or type(data) is not PreparedTrainingData or type(config) is not TrainingConfig
            or not isinstance(output_dir, Path)
        ):
            raise ValueError("A validated state, Keras model, data, config, and output directory are required.")
        try:
            self.state = DoctorState.model_validate_json(state.model_dump_json(warnings="error"))
        except Exception:
            raise ValueError("Experiment tool state failed validation.") from None
        self.source_model = source_model
        self.data = data
        self.config = config
        self.output_dir = output_dir
        self.on_event = on_event
        if allowed_indices is not None and (
            type(allowed_indices) is not tuple or not allowed_indices
            or len(set(allowed_indices)) != len(allowed_indices)
            or any(type(index) is not int or not 0 <= index <= 2
                   or index >= len(self.state.proposed_modifications)
                   for index in allowed_indices)
        ):
            raise ValueError("Approved proposal indices must be distinct existing entries.")
        self._initial_allowed_indices = allowed_indices
        self._lock = Lock()
        self._session_claimed = False
        self._tool_used = False
        self._selected_index: int | None = None
        self._outcome: TrainingExperimentOutcome | ContinuedTrainingOutcome | None = None

    @property
    def outcome(self) -> TrainingExperimentOutcome | ContinuedTrainingOutcome | None:
        return self._outcome

    @property
    def available_indices(self) -> tuple[int, ...]:
        return self._initial_allowed_indices or tuple(range(min(3, len(self.state.proposed_modifications))))

    def _run(self, proposal: ModificationProposal) -> TrainingExperimentOutcome | ContinuedTrainingOutcome:
        return run_controlled_experiment(
            self.source_model, proposal, state=self.state, data=self.data,
            config=self.config, output_dir=self.output_dir, on_event=self.on_event,
        )

    @property
    def tool_used(self) -> bool:
        return self._tool_used

    @property
    def selected_index(self) -> int | None:
        return self._selected_index

    def claim_session(self) -> None:
        """Prevent replay, including after an invalid model response or API error."""
        with self._lock:
            if self._session_claimed:
                raise ValueError("This experiment-tool session has already been used.")
            self._session_claimed = True

    def assert_ready(self) -> None:
        """Reject states that cannot host exactly one new Task 14 attempt."""
        state = self.state
        if not state.proposed_modifications:
            raise ValueError("No validated modification proposal is available.")
        if (
            state.current_experiment or state.experiment_history or state.failed_experiments
            or state.baseline_metrics is not None or state.baseline_protocol is not None
            or state.best_model_ref is not None or state.best_validation_score is not None
        ):
            raise ValueError("This session requires a fresh, unexecuted experiment state.")
        if state.current_experiment >= state.max_experiments:
            raise ValueError("The experiment attempt budget is exhausted.")

    def execute(self, proposal_index: int) -> str:
        """Run Task 14 exactly once and return bounded measured JSON."""
        with self._lock:
            if self._tool_used:
                raise ValueError("This experiment tool has already been executed.")
            self._tool_used = True
        if (
            type(proposal_index) is not int or not 0 <= proposal_index <= 2
            or proposal_index not in self.available_indices
        ):
            raise ValueError("The selected proposal index is unavailable.")
        self._selected_index = proposal_index
        proposal = self.state.proposed_modifications[proposal_index]
        try:
            outcome = self._run(proposal)
        except ModelTrainingError as error:
            # A baseline failure precedes any candidate attempt. This reason is
            # intentionally sanitized by the Task 14 engine.
            prior_baseline = self.state.baseline_metrics
            payload: dict[str, object] = {
                "status": "failed", "modification": proposal.kind,
                "experiment_number": None,
                "baseline_validation_accuracy": prior_baseline.validation_accuracy if prior_baseline else None,
                "baseline_validation_loss": prior_baseline.validation_loss if prior_baseline else None,
                "candidate_validation_accuracy": None,
                "candidate_validation_loss": None,
                "outcome": None,
                "attempts_remaining": self.state.max_experiments - self.state.current_experiment,
                "error": error.safe_reason,
            }
        else:
            self._outcome = outcome
            baseline = (
                outcome.baseline.metrics if isinstance(outcome, TrainingExperimentOutcome)
                else outcome.state.baseline_metrics
            )
            if baseline is None:
                raise ValueError("Measured baseline metrics are unavailable.")
            candidate = outcome.candidate.metrics if outcome.candidate is not None else None
            comparison = (
                next((item for item in outcome.assessment.comparisons
                      if item.experiment_number == outcome.state.current_experiment), None)
                if outcome.assessment is not None else None
            )
            completed = candidate is not None and comparison is not None and outcome.error is None
            payload = {
                "status": "completed" if completed else "failed",
                "modification": proposal.kind,
                "experiment_number": outcome.state.current_experiment,
                "baseline_validation_accuracy": baseline.validation_accuracy,
                "baseline_validation_loss": baseline.validation_loss,
                "candidate_validation_accuracy": candidate.validation_accuracy if completed else None,
                "candidate_validation_loss": candidate.validation_loss if completed else None,
                "outcome": comparison.outcome if completed else None,
                "attempts_remaining": outcome.state.max_experiments - outcome.state.current_experiment,
            }
            if completed:
                payload["epochs_completed"] = outcome.candidate.epochs_completed
                payload["max_epochs"] = outcome.candidate.max_epochs
                if outcome.candidate.early_stopping is not None:
                    payload["early_stopping"] = {
                        key: outcome.candidate.early_stopping[key]
                        for key in ("triggered", "best_epoch", "restored_earlier_weights", "had_effect")
                    }
            if not completed:
                payload["error"] = outcome.error or "Candidate result could not be verified."
        result = json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"))
        if len(result) > MAX_EXPERIMENT_RESULT_CHARS:
            raise ValueError("Experiment result exceeds the tool-message limit.")
        return result


class ContinuedExperimentToolContext(ExperimentToolContext):
    """Fresh authorization for one later attempt against a verified baseline."""

    def __init__(self, *, allowed_indices: tuple[int, ...], **trusted: object) -> None:
        super().__init__(**trusted)
        if (
            type(allowed_indices) is not tuple or not allowed_indices
            or any(type(index) is not int or not 0 <= index <= 2 for index in allowed_indices)
            or len(set(allowed_indices)) != len(allowed_indices)
        ):
            raise ValueError("Continuation needs distinct approved proposal indices.")
        self._allowed_indices = allowed_indices

    @property
    def available_indices(self) -> tuple[int, ...]:
        return self._allowed_indices

    def assert_ready(self) -> None:
        state = self.state
        if (
            state.current_experiment < 1 or state.current_experiment >= state.max_experiments
            or state.baseline_metrics is None or state.baseline_protocol is None
            or state.experiment_protocol is None
            or not (state.experiment_history or state.failed_experiments)
            or blocking_errors(state) or state.evaluation_decision != "continue"
        ):
            raise ValueError("Continuation requires a resolved, evaluated experiment and remaining budget.")
        resolved = {item.experiment_number for item in state.experiment_history} | {
            item.experiment_number for item in state.failed_experiments
        }
        if any(number not in resolved for number in range(1, state.current_experiment + 1)):
            raise ValueError("A previous attempt is unresolved.")
        seen = {
            (item.proposal.kind, tuple(sorted(item.proposal.parameters.items())))
            for item in state.attempted_modifications
            if not state.build_on_best or item.parent_model_ref is None
            or item.parent_model_ref == state.best_model_ref
        }
        for index in self._allowed_indices:
            if index >= len(state.proposed_modifications):
                raise ValueError("Approved proposal index is unavailable.")
            proposal = state.proposed_modifications[index]
            signature = (proposal.kind, tuple(sorted(proposal.parameters.items())))
            if signature in seen:
                raise ValueError("An approved proposal was already attempted.")

    def _run(self, proposal: ModificationProposal) -> ContinuedTrainingOutcome:
        return run_continued_experiment(
            self.source_model, proposal, state=self.state, data=self.data,
            config=self.config, output_dir=self.output_dir, on_event=self.on_event,
        )


class BaselineReadyExperimentToolContext(ContinuedExperimentToolContext):
    """One first candidate against a baseline already trained by this workflow."""

    def assert_ready(self) -> None:
        state = self.state
        if (
            state.current_experiment != 0 or state.experiment_history or state.failed_experiments
            or state.baseline_metrics is None or state.baseline_protocol is None
            or state.experiment_protocol is None or state.model_ref is None
            or state.evaluation_decision is not None or blocking_errors(state)
            or state.current_experiment >= state.max_experiments
        ):
            raise ValueError("A fresh, measured baseline and an unstarted candidate are required.")

    def _run(self, proposal: ModificationProposal) -> ContinuedTrainingOutcome:
        return run_continued_experiment(
            self.source_model, proposal, state=self.state, data=self.data,
            config=self.config, output_dir=self.output_dir, on_event=self.on_event,
            allow_first_attempt=True,
        )


def make_experiment_tool(context: ExperimentToolContext) -> BaseTool:
    """Create the genuine LangChain tool for this one trusted context."""
    if type(context) not in (ExperimentToolContext, ContinuedExperimentToolContext, BaselineReadyExperimentToolContext):
        raise ValueError("A trusted experiment-tool context is required.")

    @tool(EXPERIMENT_TOOL, args_schema=ExperimentToolArguments)
    def run_verified_experiment(proposal_index: int) -> str:
        """Run one approved Keras experiment for an existing proposal index."""
        return context.execute(proposal_index)

    return run_verified_experiment
