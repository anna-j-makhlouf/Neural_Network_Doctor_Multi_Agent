"""Offline checks for bounded, reproducible classification data preparation."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from sklearn.datasets import load_digits

from neural_network_doctor.tools.training_data import (
    MAX_CLASSES, MAX_DATA_BYTES, MAX_FEATURES, MAX_SAMPLES,
    TrainingDataError, prepare_training_data, verify_prepared_training_data,
)


def _dataset() -> tuple[np.ndarray, np.ndarray]:
    features = np.arange(120, dtype=np.float64).reshape(30, 4) / 16.0
    labels = np.tile(np.arange(3, dtype=np.int32), 10)
    return features, labels


def test_split_is_deterministic_disjoint_and_bound_to_actual_data() -> None:
    features, labels = _dataset()
    first = prepare_training_data(features, labels, seed=42, dataset_ref="small-classes")
    again = prepare_training_data(features, labels, seed=42, dataset_ref="small-classes")
    other_seed = prepare_training_data(features, labels, seed=43, dataset_ref="small-classes")

    assert first.x_train.dtype == np.float32
    assert first.x_val.dtype == np.float32
    assert first.y_train.dtype == np.int64
    assert first.y_val.dtype == np.int64
    assert first.class_count == 3
    assert (len(first.train_indices), len(first.val_indices)) == (24, 6)
    assert first.data_fingerprint.startswith("sha256:")
    assert len(first.data_fingerprint) == 71
    assert first.validation_split_ref.startswith("sha256:")
    assert np.array_equal(first.train_indices, again.train_indices)
    assert np.array_equal(first.val_indices, again.val_indices)
    assert first.data_fingerprint == again.data_fingerprint == other_seed.data_fingerprint
    assert first.validation_split_ref == again.validation_split_ref
    assert first.validation_split_ref != other_seed.validation_split_ref
    assert not set(first.train_indices).intersection(first.val_indices)
    assert sorted([*first.train_indices, *first.val_indices]) == list(range(len(features)))
    assert np.array_equal(first.x_train, features[first.train_indices].astype(np.float32))
    assert np.array_equal(first.y_val, labels[first.val_indices])
    assert all(not array.flags.writeable for array in (
        first.x_train, first.y_train, first.x_val, first.y_val,
        first.train_indices, first.val_indices,
    ))
    verify_prepared_training_data(first)


def test_identical_dataset_label_is_not_accepted_as_data_identity() -> None:
    features, labels = _dataset()
    first = prepare_training_data(features, labels, seed=7, dataset_ref="same-name")
    changed = features.copy()
    changed[0, 0] += 1.0
    second = prepare_training_data(changed, labels, seed=7, dataset_ref="same-name")
    assert first.dataset_ref == second.dataset_ref
    assert first.data_fingerprint != second.data_fingerprint
    assert first.validation_split_ref != second.validation_split_ref


def test_caller_mutation_cannot_change_prepared_arrays() -> None:
    features, labels = _dataset()
    prepared = prepare_training_data(features, labels, seed=11, dataset_ref="detached")
    before = prepared.data_fingerprint
    features[:] = 999
    labels[:] = 0
    verify_prepared_training_data(prepared)
    assert prepared.data_fingerprint == before
    assert not np.all(prepared.x_train == 999)
    assert len(np.unique(prepared.y_train)) > 1


def test_exact_cross_split_feature_duplicates_are_rejected() -> None:
    features = np.zeros((10, 2), dtype=np.float32)
    labels = np.tile(np.array([0, 1]), 5)
    with pytest.raises(TrainingDataError, match="Identical feature rows"):
        prepare_training_data(features, labels, seed=2, dataset_ref="duplicate-rows")


def test_duplicate_rows_within_training_only_remain_valid() -> None:
    features, labels = _dataset()
    seed = 9
    validation_count = 6
    training_indices = np.random.default_rng(seed).permutation(len(features))[validation_count:]
    features[training_indices[1]] = features[training_indices[0]]
    prepared = prepare_training_data(features, labels, seed=seed, dataset_ref="same-split-duplicates")
    assert np.array_equal(prepared.x_train[0], prepared.x_train[1])
    verify_prepared_training_data(prepared)


def test_digits_dataset_has_no_cross_split_exact_duplicates() -> None:
    features, labels = load_digits(return_X_y=True)
    prepared = prepare_training_data(
        features / 16.0, labels, seed=42, dataset_ref="sklearn-digits-scaled-16"
    )
    assert len(prepared.x_train) + len(prepared.x_val) == 1_797
    verify_prepared_training_data(prepared)


def test_verifier_rejects_changed_features_labels_and_indices() -> None:
    features, labels = _dataset()
    prepared = prepare_training_data(features, labels, seed=2, dataset_ref="checked")
    changed_features = prepared.x_train.copy()
    changed_features[0, 0] += 1
    changed_features.setflags(write=False)
    with pytest.raises(TrainingDataError, match="fingerprint"):
        verify_prepared_training_data(replace(prepared, x_train=changed_features))

    changed_labels = prepared.y_train.copy()
    changed_labels[0] = (changed_labels[0] + 1) % prepared.class_count
    changed_labels.setflags(write=False)
    with pytest.raises(TrainingDataError, match="fingerprint"):
        verify_prepared_training_data(replace(prepared, y_train=changed_labels))

    duplicate_indices = prepared.val_indices.copy()
    duplicate_indices[0] = prepared.train_indices[0]
    duplicate_indices.setflags(write=False)
    with pytest.raises(TrainingDataError, match="disjoint"):
        verify_prepared_training_data(replace(prepared, val_indices=duplicate_indices))

    with pytest.raises(TrainingDataError, match="seed"):
        verify_prepared_training_data(replace(prepared, seed=3))

    duplicate_val = prepared.x_val.copy()
    duplicate_val[0] = prepared.x_train[0]
    duplicate_val.setflags(write=False)
    with pytest.raises(TrainingDataError, match="Identical feature rows"):
        verify_prepared_training_data(replace(prepared, x_val=duplicate_val))


@pytest.mark.parametrize("features, labels, message", [
    (np.zeros((3, 4, 2)), np.array([0, 1, 0]), "two-dimensional"),
    (np.zeros((3, 0)), np.array([0, 1, 0]), "two-dimensional"),
    (np.array([[0, 1], [2, 3]], dtype=object), np.array([0, 1]), "numeric"),
    (np.array([[0.0], [np.nan]]), np.array([0, 1]), "nonfinite"),
    (np.array([[0.0], [np.inf]]), np.array([0, 1]), "nonfinite"),
    (np.array([[1e40], [0.0]]), np.array([0, 1]), "float32"),
    (np.zeros((3, 2)), np.array([0, 1]), "aligned"),
    (np.zeros((3, 2)), np.array([[0], [1], [0]]), "one-dimensional"),
    (np.zeros((3, 2)), np.array([0.0, 1.0, 0.0]), "integer"),
    (np.zeros((3, 2)), np.array([0, 2, 0]), "contiguous"),
    (np.zeros((3, 2)), np.array([-1, 0, 1]), "nonnegative"),
    (np.zeros((3, 2)), np.array([0, 0, 0]), "contiguous"),
    (np.zeros((3, 2)), np.array([False, True, False]), "integer"),
])
def test_invalid_data_is_rejected(
    features: np.ndarray, labels: np.ndarray, message: str,
) -> None:
    with pytest.raises(TrainingDataError, match=message):
        prepare_training_data(features, labels, seed=1, dataset_ref="invalid")


def test_shape_and_memory_preflight_rejects_oversize_without_copying() -> None:
    for features, labels, message in (
        (np.zeros((MAX_SAMPLES + 1, 1)), np.tile([0, 1], 2501)[:MAX_SAMPLES + 1], "bounded"),
        (np.zeros((2, MAX_FEATURES + 1)), np.array([0, 1]), "bounded"),
        (
            np.broadcast_to(np.array([1], dtype=np.float32), (4_000, MAX_FEATURES)),
            np.tile([0, 1], 2_000), "memory",
        ),
        (np.zeros((MAX_CLASSES + 1, 1)), np.arange(MAX_CLASSES + 1), "nonnegative"),
    ):
        with pytest.raises(TrainingDataError, match=message):
            prepare_training_data(features, labels, seed=1, dataset_ref="oversize")
    assert 4_000 * MAX_FEATURES * 4 > MAX_DATA_BYTES


@pytest.mark.parametrize("changes, message", [
    ({"seed": -1}, "seed"),
    ({"seed": True}, "seed"),
    ({"validation_fraction": 0}, "validation_fraction"),
    ({"validation_fraction": 1}, "validation_fraction"),
    ({"validation_fraction": float("nan")}, "validation_fraction"),
    ({"dataset_ref": "   "}, "dataset_ref"),
    ({"dataset_ref": "bad\nref"}, "dataset_ref"),
])
def test_invalid_split_configuration_is_rejected(changes: dict[str, object], message: str) -> None:
    features, labels = _dataset()
    options = {"seed": 1, "validation_fraction": 0.2, "dataset_ref": "valid"}
    options.update(changes)
    with pytest.raises(TrainingDataError, match=message):
        prepare_training_data(features, labels, **options)


def test_inputs_must_be_numpy_arrays_and_split_must_leave_training_samples() -> None:
    features, labels = _dataset()
    with pytest.raises(TrainingDataError, match="NumPy"):
        prepare_training_data(features.tolist(), labels, seed=1, dataset_ref="array-only")
    with pytest.raises(TrainingDataError, match="NumPy"):
        prepare_training_data(features, labels.tolist(), seed=1, dataset_ref="array-only")
    with pytest.raises(TrainingDataError, match="no training"):
        prepare_training_data(features[:2], labels[:2], seed=1, validation_fraction=0.9,
                              dataset_ref="too-small")


def test_duplicate_row_error_counts_rows_and_explains_the_fix() -> None:
    features = np.arange(40, dtype=np.float32).reshape(20, 2)
    labels = np.tile(np.array([0, 1]), 10)
    prepared = prepare_training_data(features, labels, seed=2, dataset_ref="fixture")
    duplicate_val = prepared.x_val.copy()
    duplicate_val[:2] = prepared.x_train[:2]
    duplicate_val.setflags(write=False)
    with pytest.raises(TrainingDataError) as error:
        verify_prepared_training_data(replace(prepared, x_val=duplicate_val))
    message = str(error.value)
    assert "(2 validation row(s) also appear in training)" in message
    assert "numpy.unique(x, axis=0, return_index=True)" in message


def test_duplicate_rows_across_development_and_test_are_counted() -> None:
    from neural_network_doctor.tools.training_data import verify_disjoint_feature_rows

    left = np.arange(12, dtype=np.float32).reshape(6, 2)
    with pytest.raises(TrainingDataError, match=r"\(3 test row\(s\) also appear in the development data\)"):
        verify_disjoint_feature_rows(left, left[:3].copy())
    verify_disjoint_feature_rows(left, left[:3] + 100)
