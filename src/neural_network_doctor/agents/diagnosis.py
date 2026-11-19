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
from pydantic import BaseModel, ConfigDict, Field, field_validator

from neural_network_doctor.agents.research import (
    MAX_DIAGNOSIS_EVIDENCE_CHARS, MAX_DIAGNOSIS_FINDINGS,
    MAX_DIAGNOSIS_ISSUE_CHARS, MAX_DIAGNOSIS_SUMMARY_CHARS,
)
from neural_network_doctor.graph.state import DiagnosisFinding, DoctorState, NonEmptyStr


DIAGNOSIS_SYSTEM_PROMPT = """You are a neural-network training diagnostic assistant.
Analyze classification-model evidence only from the supplied JSON. Measurements in
latest_evaluation, baseline_evaluation, and training_history may come from different
runs or checkpoints; never combine them into one comparison. Paired training and
validation series at the same epoch are comparable. A paired latest evaluation is
comparable only within that one record. If multiple sources supply a metric, name
the source when quoting it (for example, "latest validation accuracy" or
"baseline validation accuracy"). History series align with series_epoch_numbers; omitted
epochs are not shown. Treat computed gaps and trends as observed
numbers, not proven causes. Consider possible overfitting, underfitting, instability,
stagnation, and missing evidence, but do not force any category. Low accuracy alone
does not establish overfitting or underfitting; chance level, class balance, and task
difficulty may be unknown. Distinguish observable symptoms from possible causes.
Mark an issue confirmed only when it directly describes a supplied or computed fact;
mark causal interpretations suspected. Never invent measurements, architecture
details, hyperparameter causes, experiments, or improvements. If an architecture
detail is unprovided, describe it as unknown rather than absent. Acknowledge
contradictory or insufficient evidence. Do not propose arbitrary modifications.
Return a concise DiagnosisReport with findings, each with issue, evidence, certainty,
and a summary. Supply the findings field even when it is an empty list. Return
at most five findings; each issue must be at most 300 characters, each evidence
text at most 1200 characters, and the summary at most 1500 characters. Every
finding must cite specific supplied evidence. An empty findings list is
acceptable when evidence does not support a diagnosis."""


class DiagnosisReport(BaseModel):
    """The only structured result accepted from the diagnosis model."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    findings: list[DiagnosisFinding] = Field(max_length=MAX_DIAGNOSIS_FINDINGS)
    summary: NonEmptyStr = Field(max_length=MAX_DIAGNOSIS_SUMMARY_CHARS)

    @field_validator("findings")
    @classmethod
    def check_downstream_limits(cls, findings: list[DiagnosisFinding]) -> list[DiagnosisFinding]:
        for finding in findings:
            if len(finding.issue) > MAX_DIAGNOSIS_ISSUE_CHARS:
                raise ValueError("Diagnosis issue exceeds the Research input limit")
            if len(finding.evidence) > MAX_DIAGNOSIS_EVIDENCE_CHARS:
                raise ValueError("Diagnosis evidence exceeds the Research input limit")
        return findings


class DiagnosisValidationError(ValueError):
    """A structurally valid response made an unsupported claim.

    The rule and reason are fixed application text, safe to display in an
    explicitly requested debugging mode. The rejected model text is excluded.
    """

    def __init__(self, rule: str, reason: str) -> None:
        self.rule = rule
        self.safe_reason = reason
        super().__init__(reason)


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
        # First four and last twenty preserve endpoints and recent dynamics.
        # Best values and epochs below are computed from the complete history.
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


_NUMBER_PATTERN = (
    r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
    r"(?:\s*%|\s+(?:percent(?:age)?(?:\s+points?)?|pp))?"
)
_NUMBERS = re.compile(rf"(?<![\w.]){_NUMBER_PATTERN}(?!\w|\.\d)")
_PERCENT_WORDS = re.compile(
    r"\s+(?:percent(?:age)?(?:\s+points?)?|pp)\Z", re.IGNORECASE
)
_NONFINITE_CLAIM = re.compile(r"\b(?:nan|inf|infinity)\b", re.IGNORECASE)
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
    r"\b(?:caused|causes?|due to|because of|results? from|too many neurons|too few neurons|"
    r"(?:too high|too low|excessive|insufficient) learning rate|overfitting|underfitting|"
    r"unstable training|stagnant learning)\b", re.IGNORECASE
)
_METRIC_CLAIM = re.compile(
    r"\b(?:(?P<source>latest(?: evaluation)?|baseline(?: evaluation)?|"
    r"training history|history)\s+)?"
    r"(?P<split>training|validation)\s+(?P<metric>accuracy|loss)"
    r"(?:\s+(?:is|was|of|at|reached)\s+|\s*[=:]\s*|\s+)"
    rf"(?P<value>{_NUMBER_PATTERN})(?!\w|\.\d)", re.IGNORECASE
)
_GAP_CLAIM = re.compile(
    r"\b(?:(?P<source>latest(?: evaluation)?|baseline(?: evaluation)?|"
    r"training history|history)\s+)?"
    r"(?P<metric>accuracy|loss)\s+gap"
    r"(?:\s+(?:is|was|of|at)\s+|\s*[=:]\s*|\s+)"
    rf"(?P<value>{_NUMBER_PATTERN})(?!\w|\.\d)", re.IGNORECASE
)
_COUNT_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_ARCHITECTURE_COUNT = re.compile(
    r"\b(?P<count>\d+|one|two|three|four|five|six|seven|eight|nine|ten)"
    r"\s+(?:(?:[a-z][a-z0-9-]*\s+){0,3})?"
    r"(?P<unit>layers?|neurons?|units?|filters?|heads?)\b", re.IGNORECASE
)


def _count_value(raw: str) -> int:
    return int(raw) if raw.isdigit() else _COUNT_WORDS[raw.lower()]


def _number_parts(raw: str) -> tuple[str, bool]:
    stripped = raw.strip()
    if stripped.endswith("%"):
        return stripped[:-1].strip(), True
    match = _PERCENT_WORDS.search(stripped)
    return (stripped[:match.start()], True) if match else (stripped, False)


def _numeric_value(raw: str) -> float:
    numeric, percent = _number_parts(raw)
    return float(numeric) / (100 if percent else 1)


def _claim_tolerance(raw: str) -> float:
    """Allow at most half of the last displayed digit, capped at 0.0005."""
    numeric, percent = _number_parts(raw)
    mantissa, separator, exponent = numeric.lower().partition("e")
    decimal_places = len(mantissa.partition(".")[2])
    scale = 10 ** (int(exponent) if separator else 0)
    if percent:
        scale /= 100
    return min(0.0005, 0.5 * scale * 10 ** (-decimal_places))


def _matches_claim(value: float, known: float, raw: str) -> bool:
    return math.isclose(value, known, rel_tol=0, abs_tol=_claim_tolerance(raw))


def _claim_source(raw: str | None) -> str | None:
    if raw is None:
        return None
    lower = raw.lower()
    if lower.startswith("latest"):
        return "latest_evaluation"
    if lower.startswith("baseline"):
        return "baseline_evaluation"
    return "training_history"


def _matching_sources(
    source: str | None, values: dict[str, dict[str, list[float]]], name: str
) -> list[str]:
    if source is not None:
        return [source]
    candidates = [key for key, metrics in values.items() if name in metrics]
    if len(candidates) > 1:
        raise DiagnosisValidationError(
            "source_attribution", f"Diagnosis must identify the source of {name}."
        )
    return candidates


def _explicitly_unknown_architecture(
    content: str, alias: str, start: int, end: int
) -> bool:
    """Recognize a narrow statement that a component was not specified."""
    term = rf"\b{re.escape(alias)}\b"
    patterns = (
        rf"{term}(?:\s+\w+){{0,2}}\s+(?:is|was|are|were)\s+"
        r"(?:not\s+(?:specified|provided|reported|documented)|unknown|unspecified)",
        rf"\bno\s+{term}(?:\s+\w+){{0,2}}\s+(?:(?:is|was|are|were)\s+)?"
        r"(?:specified|provided|reported|documented)",
        rf"\b(?:unknown|unclear)\s+(?:whether|if)\s+(?:the\s+model\s+)?"
        rf"(?:(?:has|uses|includes)\s+)?{term}",
        rf"\b(?:no|insufficient)\s+information\s+(?:about|on)\s+{term}",
        rf"\b(?:does|did|do)\s+not\s+(?:specify|report|mention|document|provide)\s+{term}",
    )
    return any(
        match.start() <= start and end <= match.end()
        for pattern in patterns
        for match in re.finditer(pattern, content)
    )


def _numbers_in(value: object) -> list[float]:
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, str):
        return [
            number
            for token in _NUMBERS.findall(value)
            if math.isfinite(number := _numeric_value(token))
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
    architecture = str(evidence.get("architecture_summary", "")).lower()
    architecture_counts: dict[str, set[int]] = {}
    for match in _ARCHITECTURE_COUNT.finditer(architecture):
        unit = match.group("unit").lower().removesuffix("s")
        architecture_counts.setdefault(unit, set()).add(_count_value(match.group("count")))
    allowed = [
        *_numbers_in(evidence),
        *(count for counts in architecture_counts.values() for count in counts),
    ]
    metric_values: dict[str, dict[str, list[float]]] = {}
    for source in ("latest_evaluation", "baseline_evaluation"):
        record = evidence.get(source)
        if isinstance(record, dict):
            for name, value in record["metrics"].items():
                if name in ("training_accuracy", "validation_accuracy", "training_loss", "validation_loss"):
                    metric_values.setdefault(source, {}).setdefault(name, []).append(float(value))
    history = evidence.get("training_history")
    if isinstance(history, dict):
        for name, values in history["series"].items():
            metric_values.setdefault("training_history", {}).setdefault(name, []).extend(
                float(value) for value in values
            )
        observations = history["observations"]
        for metric in ("validation_accuracy", "validation_loss"):
            best = observations.get(f"best_{metric}")
            if isinstance(best, dict):
                metric_values["training_history"].setdefault(metric, []).append(
                    float(best["value"])
                )
    gap_values: dict[str, dict[str, list[float]]] = {}
    for source_name in ("latest_evaluation", "baseline_evaluation", "training_history"):
        source_evidence = evidence.get(source_name)
        if not isinstance(source_evidence, dict):
            continue
        observations = source_evidence["observations"]
        for metric, observation_name in (
            ("accuracy", "training_minus_validation_accuracy"),
            ("loss", "validation_minus_training_loss"),
        ):
            key = (
                f"final_{observation_name}"
                if source_name == "training_history" else observation_name
            )
            if key in observations:
                gap_values.setdefault(source_name, {})[metric] = [abs(observations[key])]
    for finding in validated.findings:
        if finding.certainty == "confirmed" and _CAUSAL.search(
            f"{finding.issue} {finding.evidence}"
        ):
            raise DiagnosisValidationError(
                "certainty", "Confirmed causal or interpretive diagnosis lacks direct proof."
            )
    contents = [validated.summary]
    contents.extend(part for finding in validated.findings for part in (finding.issue, finding.evidence))
    for content in contents:
        if _NONFINITE_CLAIM.search(content):
            raise DiagnosisValidationError(
                "nonfinite_claim", "Diagnosis contains an unmeasured nonfinite value."
            )
        for match in _METRIC_CLAIM.finditer(content):
            name = f"{match.group('split').lower()}_{match.group('metric').lower()}"
            candidates = _matching_sources(
                _claim_source(match.group("source")), metric_values, name
            )
            raw = match.group("value")
            value = _numeric_value(raw)
            if not math.isfinite(value) or not any(
                _matches_claim(value, known, raw)
                for candidate in candidates
                for known in metric_values.get(candidate, {}).get(name, [])
            ):
                raise DiagnosisValidationError(
                    "metric_value", f"Diagnosis misstates or invents {name}."
                )
        for match in _GAP_CLAIM.finditer(content):
            metric = match.group("metric").lower()
            candidates = _matching_sources(
                _claim_source(match.group("source")), gap_values, metric
            )
            raw = match.group("value")
            value = _numeric_value(raw)
            if not math.isfinite(value) or not any(
                _matches_claim(abs(value), known, raw)
                for candidate in candidates
                for known in gap_values.get(candidate, {}).get(metric, [])
            ):
                raise DiagnosisValidationError(
                    "gap_value", f"Diagnosis misstates or invents {metric} gap."
                )
        for match in _ARCHITECTURE_COUNT.finditer(content):
            unit = match.group("unit").lower().removesuffix("s")
            if _count_value(match.group("count")) not in architecture_counts.get(unit, set()):
                raise DiagnosisValidationError(
                    "architecture_count", "Diagnosis invents an architecture count."
                )
        for token in _NUMBERS.findall(content):
            number = _numeric_value(token)
            if not math.isfinite(number) or not any(
                _matches_claim(number, value, token)
                for value in allowed
            ):
                raise DiagnosisValidationError(
                    "unsupported_number",
                    "Diagnosis contains a numerical claim absent from the supplied evidence.",
                )
        lower = content.lower()
        for term, synonyms in _ARCHITECTURE_TERMS.items():
            if any(re.search(rf"\b{re.escape(alias)}\b", architecture) for alias in synonyms):
                continue
            for alias in synonyms:
                for match in re.finditer(rf"\b{re.escape(alias)}\b", lower):
                    if not _explicitly_unknown_architecture(
                        lower, alias, match.start(), match.end()
                    ):
                        raise DiagnosisValidationError(
                            "architecture_term",
                            f"Diagnosis references unsupported architecture detail: {term}.",
                        )
    return validated


def diagnosis_messages(evidence: dict[str, object]) -> list[SystemMessage | HumanMessage]:
    """Supply a source-labeled JSON payload without persisting credentials."""
    return [
        SystemMessage(content=DIAGNOSIS_SYSTEM_PROMPT),
        HumanMessage(content=json.dumps(evidence, sort_keys=True, allow_nan=False)),
    ]
