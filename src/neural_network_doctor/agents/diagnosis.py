"""Diagnosis agent: prepare verified observations and interpret them with an LLM.

This module deliberately does NOT load models, call Gemini, use tools, or train.
The graph calls ``diagnosis_messages`` and validates the returned ``DiagnosisReport``.
It preserves the existing Task 18 DoctorState / Research Agent interfaces.
"""

from __future__ import annotations

import json
import math
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field, field_validator

from neural_network_doctor.graph.state import DiagnosisFinding, DoctorState, NonEmptyStr


# These belong to the Diagnosis Agent, not to agents.research.
MAX_DIAGNOSIS_FINDINGS = 5
MAX_DIAGNOSIS_ISSUE_CHARS = 300
MAX_DIAGNOSIS_EVIDENCE_CHARS = 1200
MAX_DIAGNOSIS_SUMMARY_CHARS = 1500
MAX_HISTORY_VALUES = 24
MAX_SUMMARY_CHARS = 1500
MAX_OBJECTIVE_DESCRIPTION_CHARS = 500


DIAGNOSIS_SYSTEM_PROMPT = """You are the Diagnosis Agent of an AI Neural Network Doctor.

MISSION
Understand the observed behavior of a classification neural network and
produce a useful, evidence-grounded differential diagnosis for a Research Agent.
Do not simply label a network as 'overfitting' or 'underfitting'. Explain what
was observed, which explanations are plausible, and what information could
confirm or reject those explanations.

DIAGNOSTIC METHOD
1. Understand the supplied architecture, dataset description, training
   configuration (if provided), and optimization objective.
2. Examine training and validation measurements, trends, and generalization
   gaps. Identify strengths as well as weaknesses; a healthy model may have
   no significant diagnosis.
3. Consider relevant hypotheses: generalization problems, optimization
   difficulties, unstable or stalled learning, data/split problems, and
   architecture/training mismatch. Do not force a diagnosis if evidence is weak.
4. Distinguish DIRECT OBSERVATIONS from POSSIBLE EXPLANATIONS. Label measured
   observations 'confirmed' and unverified hypotheses 'suspected'. Never claim
   that a particular hyperparameter, layer, or dataset defect is proven by
   accuracy/loss curves alone.
5. Explain which supplied observations support each finding and, when useful,
   mention alternative explanations and what should be checked next. Rank the
   most important findings first for the Research Agent.
6. If experiment feedback is supplied, consider the measured outcomes and
   failures when revising the diagnosis; distinguish them from the baseline.

EVIDENCE RULES
- Use only supplied data as observed facts. You may suggest hypotheses and
  additional checks, but don't present them as measurements already made.
- 'latest_evaluation', 'baseline_evaluation' and 'training_history' might be
  from different runs or checkpoints. Don't compare their values unless the
  supplied evidence explicitly establishes comparability. Paired training and
  validation metrics within one record or epoch may be compared.
- Treat missing architecture or dataset details as UNKNOWN, not absent.
- When giving numerical observations, name their source and metric; modest
  rounding is fine. Use provided computed observations when available.
- Do not invent experimental results, claim that a change has improved the
  model, or propose executable modifications. Your task is diagnosis, not
  model editing or evaluation.

OUTPUT
Return a DiagnosisReport with 'findings' and 'summary'. Each finding has:
'issue' (the observation or hypothesis), 'evidence' (the relevant supplied
observations plus concise reasoning or useful next checks), and 'certainty'
('confirmed' for directly observed facts, 'suspected' for explanations).
Return at most 5 distinct, prioritized findings. Keep each issue <= 300
characters, each evidence <= 1200 characters, and summary <= 1500 characters.
If evidence is insufficient, explain the missing information and return an
empty findings list rather than fabricating a diagnosis.
"""


class DiagnosisReport(BaseModel):
    """Structured LLM output, compatible with the existing LangGraph node."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    findings: list[DiagnosisFinding] = Field(max_length=MAX_DIAGNOSIS_FINDINGS)
    summary: NonEmptyStr = Field(max_length=MAX_DIAGNOSIS_SUMMARY_CHARS)

    @field_validator("findings")
    @classmethod
    def check_finding_limits(cls, findings: list[DiagnosisFinding]) -> list[DiagnosisFinding]:
        for finding in findings:
            if len(finding.issue) > MAX_DIAGNOSIS_ISSUE_CHARS:
                raise ValueError("Diagnosis issue exceeds downstream limit")
            if len(finding.evidence) > MAX_DIAGNOSIS_EVIDENCE_CHARS:
                raise ValueError("Diagnosis evidence exceeds downstream limit")
        return findings


def _finite_difference(left: float, right: float) -> float | None:
    difference = left - right
    return difference if math.isfinite(difference) else None


def _series_evidence(history: Any) -> dict[str, object]:
    """Summarize one validated, aligned training history without inventing data."""
    series = {
        name: values
        for name in ("training_accuracy", "validation_accuracy", "training_loss", "validation_loss")
        if (values := getattr(history, name, None)) is not None
    }
    if not series:  # Defensive; build_diagnosis_evidence normally guards this.
        return {"epoch_count": 0, "series_epoch_numbers": [], "series": {}, "observations": {}}

    epoch_count = len(next(iter(series.values())))
    if epoch_count > MAX_HISTORY_VALUES:
        indices = [*range(4), *range(epoch_count - (MAX_HISTORY_VALUES - 4), epoch_count)]
    else:
        indices = list(range(epoch_count))

    result: dict[str, object] = {
        "epoch_count": epoch_count,
        "series_epoch_numbers": [i + 1 for i in indices],
        "series": {name: [values[i] for i in indices] for name, values in series.items()},
    }
    if len(indices) != epoch_count:
        result["series_excerpt_only"] = True

    observations: dict[str, object] = {}
    for name, values in series.items():
        if values:
            observations[f"{name}_initial"] = values[0]
            observations[f"{name}_final"] = values[-1]

    for metric in ("accuracy", "loss"):
        train, val = series.get(f"training_{metric}"), series.get(f"validation_{metric}")
        if train and val:
            gap = _finite_difference(train[-1], val[-1]) if metric == "accuracy" else _finite_difference(val[-1], train[-1])
            if gap is not None:
                label = "training_minus_validation_accuracy" if metric == "accuracy" else "validation_minus_training_loss"
                observations[f"final_{label}"] = gap

    loss = series.get("validation_loss")
    if loss:
        change = _finite_difference(loss[-1], loss[0])
        if change is not None:
            observations["validation_loss_change_first_to_last"] = change
        best = min(loss)
        observations["best_validation_loss"] = {"value": best, "epoch": loss.index(best) + 1}
        if len(loss) >= 3:
            observations["validation_loss_rose_last_three_epochs"] = loss[-3] < loss[-2] < loss[-1]

    accuracy = series.get("validation_accuracy")
    if accuracy:
        best = max(accuracy)
        observations["best_validation_accuracy"] = {"value": best, "epoch": accuracy.index(best) + 1}

    result["observations"] = observations
    return result


def _bounded_summary(value: str, limit: int) -> tuple[str, bool]:
    return value[:limit], len(value) > limit


def build_diagnosis_evidence(state: DoctorState) -> dict[str, object]:
    """Create source-labelled facts from existing DoctorState fields.

    Pairing within a StandardMetrics record is assumed to have been verified
    by its producer; this function cannot establish split/run provenance.
    """
    evidence: dict[str, object] = {}
    if state.baseline_learning_rate is not None:
        evidence["baseline_learning_rate"] = state.baseline_learning_rate
    if state.build_on_best:
        evidence["current_best_configuration"] = {
            "learning_rate": state.best_learning_rate,
            "architecture_summary": state.best_architecture_summary,
            "candidate_training": "fresh initialization; previous trained weights are not reused",
        }
    for name in ("architecture_summary", "dataset_summary"):
        value = getattr(state, name)
        if value is not None:
            evidence[name], truncated = _bounded_summary(value, MAX_SUMMARY_CHARS)
            if truncated:
                evidence[f"{name}_truncated"] = True

    if state.optimization_objective is not None:
        objective = state.optimization_objective.model_dump(mode="json")
        description = objective.get("description")
        if description is not None:
            objective["description"], truncated = _bounded_summary(description, MAX_OBJECTIVE_DESCRIPTION_CHARS)
            if truncated:
                objective["description_truncated"] = True
        evidence["optimization_objective"] = objective

    for field, label in (("evaluation_metrics", "latest_evaluation"), ("baseline_metrics", "baseline_evaluation")):
        metrics = getattr(state, field)
        if metrics is None:
            continue
        record = {
            name: getattr(metrics, name)
            for name in ("training_accuracy", "validation_accuracy", "training_loss", "validation_loss")
            if getattr(metrics, name) is not None
        }
        if not record:
            continue
        observations: dict[str, float] = {}
        if "training_accuracy" in record and "validation_accuracy" in record:
            gap = _finite_difference(record["training_accuracy"], record["validation_accuracy"])
            if gap is not None:
                observations["training_minus_validation_accuracy"] = gap
        if "training_loss" in record and "validation_loss" in record:
            gap = _finite_difference(record["validation_loss"], record["training_loss"])
            if gap is not None:
                observations["validation_minus_training_loss"] = gap
        evidence[label] = {"metrics": record, "observations": observations}

    history = state.training_history
    if history is not None and any(
        getattr(history, name) is not None
        for name in ("training_accuracy", "validation_accuracy", "training_loss", "validation_loss")
    ):
        evidence["training_history"] = _series_evidence(history)
    if state.attempted_modifications:
        evidence["experiment_feedback"] = {
            "attempts": [item.model_dump(mode="json") for item in state.attempted_modifications[-3:]],
            "measurements": [
                {"experiment_number": item.experiment_number,
                 "validation_metrics": item.validation_metrics.model_dump(mode="json", exclude_none=True)}
                for item in state.experiment_history[-3:]
            ],
            "failed": [item.model_dump(mode="json") for item in state.failed_experiments[-3:]],
            "evaluation_summary": state.evaluation_summary,
        }
    return evidence


def has_diagnostic_measurements(evidence: dict[str, object]) -> bool:
    return any(key in evidence for key in ("latest_evaluation", "baseline_evaluation", "training_history"))


def validate_diagnosis_report(
    report: DiagnosisReport | dict[str, object], evidence: dict[str, object]
) -> DiagnosisReport:
    """Validate structure only; experiments judge the agent's hypotheses.

    Evidence is calculated by trusted Python and remains available to callers,
    but this boundary deliberately does not use wording rules or tolerances to
    decide whether an LLM interpretation is scientifically acceptable.
    """
    if not isinstance(evidence, dict):
        raise TypeError("Diagnosis evidence must be a dictionary")
    return DiagnosisReport.model_validate(
        report.model_dump(mode="python") if isinstance(report, DiagnosisReport) else report
    )


def diagnosis_messages(evidence: dict[str, object]) -> list[SystemMessage | HumanMessage]:
    return [
        SystemMessage(content=DIAGNOSIS_SYSTEM_PROMPT),
        HumanMessage(content=json.dumps(evidence, sort_keys=True, allow_nan=False)),
    ]
