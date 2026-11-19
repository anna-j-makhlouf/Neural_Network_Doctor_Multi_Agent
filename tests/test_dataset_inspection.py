"""Bounded, anonymous dataset summaries from explicitly supplied arrays."""

from __future__ import annotations

import numpy as np
import pytest

from neural_network_doctor.tools.dataset_inspection import DatasetInspectionError, inspect_dataset
from neural_network_doctor.tools.inspection import inspect_model_to_state


def test_numeric_features_and_balanced_labels() -> None:
    x = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]])
    y = np.array([0, 1, 0, 1])
    result = inspect_dataset(x, y, split="training", task="classification")
    assert result.sample_count == 4 and result.feature_dimensions == (2,)
    assert result.data_shape == (4, 2) and result.data_type == "float64"
    assert result.finite_minimum == 0.0 and result.finite_maximum == 7.0
    assert result.class_distribution == {"class_0": 2, "class_1": 2}
    assert result.imbalance_ratio == 1.0
    assert "training split" in result.dataset_summary


def test_imbalanced_string_labels_are_anonymous() -> None:
    y = np.array(["private-diagnosis"] * 9 + ["other-secret"])
    result = inspect_dataset(np.ones((10, 3)), y, split="validation", task="classification")
    assert sorted(result.class_distribution.values()) == [1, 9]
    assert result.imbalance_ratio == 9.0
    assert "private-diagnosis" not in result.dataset_summary
    assert "other-secret" not in result.dataset_summary
    assert result.split == "validation"


def test_labels_without_declared_classification_do_not_imply_imbalance() -> None:
    result = inspect_dataset(np.ones((3, 2)), np.array([0.1, 0.2, 0.3]))
    assert result.distinct_label_count == 3
    assert result.class_distribution is None and result.imbalance_ratio is None
    assert "Classification task was not declared" in result.dataset_summary


def test_missing_labels_and_nonfinite_features_are_reported_without_fabricated_classes() -> None:
    x = np.array([[np.nan, 1.0], [np.inf, -2.0], [-np.inf, 4.0]])
    result = inspect_dataset(x, split="test")
    assert result.missing_count == 1 and result.nonfinite_count == 3
    assert result.finite_minimum == -2.0 and result.finite_maximum == 4.0
    assert result.label_count is None and result.class_distribution is None
    assert result.imbalance_ratio is None
    assert "class balance is unavailable" in result.dataset_summary


def test_all_nonfinite_features_have_no_finite_range() -> None:
    result = inspect_dataset(np.array([[np.nan], [np.inf]]))
    assert result.finite_minimum is None and result.finite_maximum is None
    assert result.nonfinite_count == 2


@pytest.mark.parametrize("features,labels", [
    (np.empty((0, 2)), None),
    (np.ones((2,)), None),
    (np.ones((2, 0)), None),
    (np.ones((2, 2)), np.array([0])),
    (np.ones((2, 2)), np.array([[0], [1]])),
    (np.ones((2, 2)), np.array([0.0, np.nan])),
    (np.array([["a"], ["b"]]), None),
])
def test_invalid_shapes_or_types_fail(features: object, labels: object) -> None:
    with pytest.raises(DatasetInspectionError):
        inspect_dataset(features, labels)


def test_large_inputs_are_rejected_before_full_scan() -> None:
    huge = np.broadcast_to(np.array(1.0), (100_001, 21))
    with pytest.raises(DatasetInspectionError, match="limit"):
        inspect_dataset(huge)
    with pytest.raises(DatasetInspectionError, match="limit"):
        inspect_dataset([[0.0] * 2_000_001])
    with pytest.raises(DatasetInspectionError, match="limit"):
        inspect_dataset(np.zeros((4_000_001, 1), dtype=np.uint8))


def test_label_only_adapter_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="labels require"):
        inspect_model_to_state(object(), dataset_labels=[0, 1])
