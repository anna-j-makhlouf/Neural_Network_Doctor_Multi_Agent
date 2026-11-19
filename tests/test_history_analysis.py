"""One-based, aligned descriptive history observations from supplied values."""

from __future__ import annotations

from types import SimpleNamespace
import math

from pydantic import ValidationError
import pytest

from neural_network_doctor.tools.history_analysis import analyze_history


def test_history_dictionary_observations_and_first_best_epoch() -> None:
    report = analyze_history({
        "loss": [0.9, 0.6, 0.4], "val_loss": [0.8, 0.5, 0.5],
        "accuracy": [0.5, 0.7, 0.9], "val_accuracy": [0.4, 0.8, 0.8],
    })
    assert report.epoch_count == 3
    assert report.initial_training_loss == 0.9 and report.final_training_loss == 0.4
    assert report.initial_validation_loss == 0.8 and report.final_validation_loss == 0.5
    assert report.final_training_accuracy == 0.9 and report.final_validation_accuracy == 0.8
    assert report.best_validation_accuracy.value == 0.8
    assert report.best_validation_accuracy.epoch == 2
    assert report.lowest_validation_loss.value == 0.5
    assert report.lowest_validation_loss.epoch == 2
    assert report.final_training_minus_validation_accuracy == pytest.approx(0.1)
    assert report.final_validation_minus_training_loss == pytest.approx(0.1)


def test_history_object_and_loss_only_do_not_invent_accuracy() -> None:
    report = analyze_history(SimpleNamespace(history={"loss": [1.0, 0.7], "val_loss": [1.1, 0.8]}))
    assert report.epoch_count == 2
    assert report.best_validation_accuracy is None
    assert report.final_validation_accuracy is None
    assert report.final_training_minus_validation_accuracy is None
    assert report.lowest_validation_loss.epoch == 2


def test_accuracy_only_and_missing_training_accuracy() -> None:
    report = analyze_history({"val_binary_accuracy": [0.4, 0.65]})
    assert report.available_metrics == ("validation_accuracy",)
    assert report.best_validation_accuracy.epoch == 2
    assert report.final_training_accuracy is None
    assert report.final_training_minus_validation_accuracy is None
    assert report.final_validation_minus_training_loss is None


def test_additional_only_history_retains_count_without_interpreting_metric() -> None:
    report = analyze_history({"auc": [0.5, 0.6]})
    assert report.epoch_count == 2
    assert report.available_metrics == ("auc",)
    assert report.best_validation_accuracy is None


@pytest.mark.parametrize("history", [
    {}, {"loss": []}, {"loss": [0.5, 0.4], "val_loss": [0.7]},
    {"accuracy": [0.7], "binary_accuracy": [0.7]},
])
def test_empty_or_ambiguous_or_misaligned_history_fails(history: object) -> None:
    with pytest.raises((ValueError, ValidationError)):
        analyze_history(history)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_nonfinite_history_is_rejected(bad: float) -> None:
    with pytest.raises(ValidationError):
        analyze_history({"val_loss": [0.8, bad]})
