"""Evidence-grounded diagnosis of supplied classification training measurements.

This module does not inspect, train, or modify a model. Numeric observations are
computed before Gemini sees them; interpretation is a separate, validated step.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from neural_network_doctor.graph.state import DiagnosisFinding, DoctorState, NonEmptyStr


DIAGNOSIS_SYSTEM_PROMPT = """You are a neural-network training diagnostic assistant.
Analyze classification-model evidence only from the supplied JSON. Measurements in
latest_evaluation, baseline_evaluation, and training_history may come from different
runs or checkpoints; never combine them into one comparison. Paired training and
validation series at the same epoch are comparable. A paired latest evaluation is
comparable only within that one record. If multiple sources supply a metric, name
the source when quoting it. History series align with series_epoch_numbers; omitted
epochs are not shown. Treat computed gaps and trends as observed
numbers, not proven causes. Consider possible overfitting, underfitting, instability,
stagnation, and missing evidence, but do not force any category. Low accuracy alone
does not establish overfitting or underfitting; chance level, class balance, and task
difficulty may be unknown. Distinguish observable symptoms from possible causes.
Mark an issue confirmed only when it directly describes a supplied or computed fact;
mark causal interpretations suspected. Never invent measurements, architecture
details, hyperparameter causes, experiments, or improvements. Acknowledge
contradictory or insufficient evidence. Do not propose arbitrary modifications.
Return a concise DiagnosisReport with findings, each with issue, evidence, certainty,
and a summary. Every finding must cite specific supplied evidence. An empty findings
list is acceptable when evidence does not support a diagnosis."""


class DiagnosisReport(BaseModel):
    """The only structured result accepted from the diagnosis model."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    findings: list[DiagnosisFinding] = Field(default_factory=list)
    summary: NonEmptyStr


class DiagnosisValidationError(ValueError):
    """A structurally valid response made an obviously unsupported claim."""


MAX_HISTORY_VALUES = 24
MAX_SUMMARY_CHARS = 1500
MAX_OBJECTIVE_DESCRIPTION_CHARS = 500


def _finite_difference(left: float, right: float) -> float | None:
    difference = left - right
    return difference if math.isfinite(difference) else None


def _series_evidence(history: Any) -> dict[str, object]:
    full_series = {
        name: values
        for name in ("training_accuracy", "validation_accuracy", "training_loss", "validation_loss")
        if (values := getattr(history, name)) is not None
    }
    epoch_count = len(next(iter(full_series.values())))
    if epoch_count > MAX_HISTORY_VALUES:
        indices = [*range(4), *range(epoch_count - (MAX_HISTORY_VALUES - 4), epoch_count)]
    else:
        indices = list(range(epoch_count))
    result: dict[str, object] = {
        "epoch_count": epoch_count,
        "series_epoch_numbers": [index + 1 for index in indices],
        "series": {
            name: [values[index] for index in indices]
            for name, values in full_series.items()
        },
    }
    if len(indices) < epoch_count:
        result["series_excerpt_only"] = True
    observations: dict[str, object] = {}
    for name, values in full_series.items():
        observations[f"{name}_initial"] = values[0]
        observations[f"{name}_final"] = values[-1]
    for metric in ("accuracy", "loss"):
        train = full_series.get(f"training_{metric}")
        validation = full_series.get(f"validation_{metric}")
        if train is not None and validation is not None:
            gap_name = (
                "training_minus_validation_accuracy"
                if metric == "accuracy" else "validation_minus_training_loss"
            )
            gap = _finite_difference(
                train[-1], validation[-1]
            ) if metric == "accuracy" else _finite_difference(validation[-1], train[-1])
            if gap is not None:
                observations[f"final_{gap_name}"] = gap
    if (loss := full_series.get("validation_loss")) is not None:
        change = _finite_difference(loss[-1], loss[0])
        if change is not None:
            observations["validation_loss_change_first_to_last"] = change
        best_loss = min(loss)
        observations["best_validation_loss"] = {
            "value": best_loss, "epoch": loss.index(best_loss) + 1
        }
        if len(loss) >= 3:
            # Last three epochs, including two consecutive increases; descriptive only.
            observations["validation_loss_rose_last_three_epochs"] = loss[-3] < loss[-2] < loss[-1]
    if (accuracy := full_series.get("validation_accuracy")) is not None:
        observations["best_validation_accuracy"] = {
            "value": max(accuracy), "epoch": accuracy.index(max(accuracy)) + 1
        }
    result["observations"] = observations
    return result


def _bounded_summary(value: str, limit: int) -> tuple[str, bool]:
    """Bound user-supplied prose in the prompt without implying it is complete."""
    return (value[:limit], len(value) > limit)


def build_diagnosis_evidence(state: DoctorState) -> dict[str, object]:
    """Keep each metric source separate and calculate only within-source facts.

    StandardMetrics training and validation fields are treated as a paired record
    when supplied together. Callers must ensure those fields describe comparable
    measurements; this utility cannot infer dataset/run provenance.
    """
    evidence: dict[str, object] = {}
    for name in ("architecture_summary", "dataset_summary"):
        if (value := getattr(state, name)) is not None:
            evidence[name], truncated = _bounded_summary(value, MAX_SUMMARY_CHARS)
            if truncated:
                evidence[f"{name}_truncated"] = True
    if state.optimization_objective is not None:
        objective = state.optimization_objective.model_dump(mode="json")
        if (description := objective.get("description")) is not None:
            objective["description"], truncated = _bounded_summary(
                description, MAX_OBJECTIVE_DESCRIPTION_CHARS
            )
            if truncated:
                objective["description_truncated"] = True
        evidence["optimization_objective"] = objective
    for field, label in (
        ("evaluation_metrics", "latest_evaluation"),
        ("baseline_metrics", "baseline_evaluation"),
    ):
        metrics = getattr(state, field)
        if metrics is None:
            continue
        record = {
            name: getattr(metrics, name)
            for name in ("training_accuracy", "validation_accuracy", "training_loss", "validation_loss")
            if getattr(metrics, name) is not None
        }
        if not record:
            continue  # Additional metrics have no configured diagnostic semantics.
        observations: dict[str, float] = {}
        if "training_accuracy" in record and "validation_accuracy" in record:
            observations["training_minus_validation_accuracy"] = (
                record["training_accuracy"] - record["validation_accuracy"]
            )
        if "training_loss" in record and "validation_loss" in record:
            gap = _finite_difference(record["validation_loss"], record["training_loss"])
            if gap is not None:
                observations["validation_minus_training_loss"] = gap
        evidence[label] = {"metrics": record, "observations": observations}
    if state.training_history is not None and any(
        getattr(state.training_history, name) is not None
        for name in ("training_accuracy", "validation_accuracy", "training_loss", "validation_loss")
    ):
        evidence["training_history"] = _series_evidence(state.training_history)
    return evidence


def has_diagnostic_measurements(evidence: dict[str, object]) -> bool:
    """Architecture/objective text alone cannot establish training performance."""
    return any(
        key in evidence
        for key in ("latest_evaluation", "baseline_evaluation", "training_history")
    )


_NUMBERS = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?%?(?!\w|\.\d)")
_ARCHITECTURE_TERMS = {
    "convolutional": ("convolutional", "conv", "conv1d", "conv2d", "cnn"),
    "dense": ("dense", "fully connected"),
    "dropout": ("dropout",),
    "lstm": ("lstm",),
    "transformer": ("transformer",),
    "batch normalization": ("batch normalization", "batchnorm"),
    "resnet": ("resnet",),
    "embedding": ("embedding",),
}
_CAUSAL = re.compile(
    r"\b(?:caused by|due to|because of|results? from|too many neurons|too few neurons|"
    r"learning rate|dropout|regularization|optimizer|overfitting|underfitting|"
    r"unstable training|stagnant learning)\b", re.IGNORECASE
)
_METRIC_CLAIM = re.compile(
    r"\b(training|validation)\s+(accuracy|loss)\s+(?:is|was|of|at|reached|=|:)\s*"
    r"(-?\d+(?:\.\d+)?%?)", re.IGNORECASE
)


def _numbers_in(value: object) -> list[float]:
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, str):
        return [
            float(token.rstrip("%")) / (100 if token.endswith("%") else 1)
            for token in _NUMBERS.findall(value)
        ]
    if isinstance(value, dict):
        return [number for item in value.values() for number in _numbers_in(item)]
    if isinstance(value, list):
        return [number for item in value for number in _numbers_in(item)]
    return []


def validate_diagnosis_report(
    report: DiagnosisReport | dict[str, object], evidence: dict[str, object]
) -> DiagnosisReport:
    """Reject obvious unsupported claims; this is deliberately not an NLP fact checker."""
    validated = DiagnosisReport.model_validate(
        report.model_dump(mode="python") if isinstance(report, DiagnosisReport) else report
    )
    allowed = _numbers_in(evidence)
    architecture = str(evidence.get("architecture_summary", "")).lower()
    metric_values: dict[str, list[float]] = {}
    for source in ("latest_evaluation", "baseline_evaluation"):
        record = evidence.get(source)
        if isinstance(record, dict):
            for name, value in record["metrics"].items():
                if name in ("training_accuracy", "validation_accuracy", "training_loss", "validation_loss"):
                    metric_values.setdefault(name, []).append(float(value))
    history = evidence.get("training_history")
    if isinstance(history, dict):
        for name, values in history["series"].items():
            metric_values.setdefault(name, []).extend(float(value) for value in values)
    for finding in validated.findings:
        if finding.certainty == "confirmed" and _CAUSAL.search(finding.issue):
            raise DiagnosisValidationError("Confirmed causal or interpretive diagnosis lacks direct proof.")
    contents = [validated.summary]
    contents.extend(part for finding in validated.findings for part in (finding.issue, finding.evidence))
    for content in contents:
        for match in _METRIC_CLAIM.finditer(content):
            name = f"{match.group(1).lower()}_{match.group(2).lower()}"
            raw = match.group(3)
            value = float(raw.rstrip("%")) / (100 if raw.endswith("%") else 1)
            if not any(math.isclose(value, known, rel_tol=0, abs_tol=0.0005) for known in metric_values.get(name, [])):
                raise DiagnosisValidationError(f"Diagnosis misstates or invents {name}.")
        for token in _NUMBERS.findall(content):
            number = float(token.rstrip("%")) / (100 if token.endswith("%") else 1)
            if not any(math.isclose(number, value, rel_tol=0, abs_tol=0.0005) for value in allowed):
                raise DiagnosisValidationError("Diagnosis contains a numerical claim absent from the supplied evidence.")
        lower = content.lower()
        for term, synonyms in _ARCHITECTURE_TERMS.items():
            if any(re.search(rf"\b{re.escape(alias)}\b", lower) for alias in synonyms) and not any(
                re.search(rf"\b{re.escape(alias)}\b", architecture) for alias in synonyms
            ):
                raise DiagnosisValidationError(f"Diagnosis references unsupported architecture detail: {term}.")
    return validated


def diagnosis_messages(evidence: dict[str, object]) -> list[SystemMessage | HumanMessage]:
    """Supply a source-labeled JSON payload without persisting credentials."""
    return [
        SystemMessage(content=DIAGNOSIS_SYSTEM_PROMPT),
        HumanMessage(content=json.dumps(evidence, sort_keys=True, allow_nan=False)),
    ]
