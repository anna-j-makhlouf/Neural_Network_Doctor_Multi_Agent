"""Descriptive observations from one supplied, aligned Keras training history."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict

from neural_network_doctor.utils.metrics import MetricHistory, normalize_keras_history


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class BestEpoch(_Record):
    value: float
    epoch: int  # one-based Keras epoch number


class HistoryAnalysis(_Record):
    history: MetricHistory
    epoch_count: int
    available_metrics: tuple[str, ...]
    initial_training_loss: float | None
    final_training_loss: float | None
    initial_validation_loss: float | None
    final_validation_loss: float | None
    initial_training_accuracy: float | None
    final_training_accuracy: float | None
    initial_validation_accuracy: float | None
    final_validation_accuracy: float | None
    best_validation_accuracy: BestEpoch | None
    lowest_validation_loss: BestEpoch | None
    final_training_minus_validation_accuracy: float | None
    final_validation_minus_training_loss: float | None


def _difference(left: float | None, right: float | None) -> float | None:
    if left is None or right is None:
        return None
    result = left - right
    return result if math.isfinite(result) else None


def analyze_history(history: object) -> HistoryAnalysis:
    """Normalize a single supplied history; never infer missing measurements."""
    normalized = normalize_keras_history(history)
    names = [
        name for name in (
            "training_loss", "validation_loss", "training_accuracy", "validation_accuracy"
        ) if getattr(normalized, name) is not None
    ]
    names.extend(sorted(normalized.additional_metrics))
    first = getattr(normalized, names[0], None)
    if first is None:
        first = normalized.additional_metrics[names[0]]
    count = len(first)

    def initial(name: str) -> float | None:
        series = getattr(normalized, name)
        return float(series[0]) if series is not None else None

    def final(name: str) -> float | None:
        series = getattr(normalized, name)
        return float(series[-1]) if series is not None else None

    validation_accuracy = normalized.validation_accuracy
    validation_loss = normalized.validation_loss
    best_accuracy = (
        BestEpoch(value=float(max(validation_accuracy)), epoch=validation_accuracy.index(max(validation_accuracy)) + 1)
        if validation_accuracy is not None else None
    )
    best_loss = (
        BestEpoch(value=float(min(validation_loss)), epoch=validation_loss.index(min(validation_loss)) + 1)
        if validation_loss is not None else None
    )
    return HistoryAnalysis(
        history=normalized, epoch_count=count, available_metrics=tuple(names),
        initial_training_loss=initial("training_loss"), final_training_loss=final("training_loss"),
        initial_validation_loss=initial("validation_loss"), final_validation_loss=final("validation_loss"),
        initial_training_accuracy=initial("training_accuracy"), final_training_accuracy=final("training_accuracy"),
        initial_validation_accuracy=initial("validation_accuracy"), final_validation_accuracy=final("validation_accuracy"),
        best_validation_accuracy=best_accuracy, lowest_validation_loss=best_loss,
        final_training_minus_validation_accuracy=_difference(final("training_accuracy"), final("validation_accuracy")),
        final_validation_minus_training_loss=_difference(final("validation_loss"), final("training_loss")),
    )
