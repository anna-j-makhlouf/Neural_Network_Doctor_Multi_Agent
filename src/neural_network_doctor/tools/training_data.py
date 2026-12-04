"""Prepare one bounded classification dataset with a reproducible held-out split.

The caller supplies one trusted full NumPy dataset. No scaling or statistics are
learned here. Arrays remain outside DoctorState; only references and SHA256
fingerprints should be recorded in serializable experiment metadata.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
import struct

import numpy as np


MAX_SAMPLES = 5_000
MAX_FEATURES = 4_096
MAX_CLASSES = 100
MAX_DATA_BYTES = 64_000_000
MAX_DATASET_REF_CHARS = 256
MAX_SEED = 2**32 - 1
_FLOAT_DTYPE = np.dtype("<f4")
_INT_DTYPE = np.dtype("<i8")
_DATA_DOMAIN = b"neural-network-doctor/training-data/v1\0"
_SPLIT_DOMAIN = b"neural-network-doctor/validation-split/v1\0"


class TrainingDataError(ValueError):
    """The supplied dataset or stored split violates the bounded data contract."""


@dataclass(frozen=True, eq=False, slots=True)
class PreparedTrainingData:
    """Detached arrays and identifiers for the exact samples used by both runs.

    ``data_fingerprint`` identifies canonical full float32 features and int64
    labels in original row order. ``validation_split_ref`` additionally binds
    the ordered train and validation indices to that data fingerprint.
    """

    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    dataset_ref: str
    validation_split_ref: str
    data_fingerprint: str
    train_indices: np.ndarray
    val_indices: np.ndarray
    seed: int
    class_count: int


def _validate_dataset_ref(value: str) -> None:
    if (
        type(value) is not str or not value.strip()
        or len(value) > MAX_DATASET_REF_CHARS
        or any(ord(char) < 32 or ord(char) == 127 for char in value)
    ):
        raise TrainingDataError("dataset_ref must be a bounded, nonempty text identifier")


def _validate_seed(value: int) -> None:
    if type(value) is not int or not 0 <= value <= MAX_SEED:
        raise TrainingDataError(f"seed must be an integer between 0 and {MAX_SEED}")


def _validate_labels(labels: np.ndarray, sample_count: int) -> int:
    if labels.ndim != 1 or labels.shape[0] != sample_count:
        raise TrainingDataError("labels must be a one-dimensional array aligned with features")
    if labels.dtype.kind not in "iu":
        raise TrainingDataError("labels must be sparse integer class indices")
    if labels.size == 0 or labels.min() < 0 or labels.max() >= MAX_CLASSES:
        raise TrainingDataError("labels must be bounded nonnegative class indices")
    classes = np.unique(labels)
    if len(classes) < 2 or not np.array_equal(classes, np.arange(len(classes))):
        raise TrainingDataError("labels must contain contiguous classes from zero")
    return len(classes)


def _locked_copy(value: np.ndarray, dtype: np.dtype) -> np.ndarray:
    copied = np.array(value, dtype=dtype, order="C", copy=True)
    copied.setflags(write=False)
    return copied


def _row_digest(row: np.ndarray) -> bytes:
    # IEEE signed zero has two byte patterns but represents the same feature.
    normalized = np.where(row == 0, np.float32(0), row)
    return sha256(normalized.tobytes(order="C")).digest()


DUPLICATE_FIX_HINT = (
    "Remove duplicate rows before uploading, for example: "
    "_, keep = numpy.unique(x, axis=0, return_index=True); keep.sort(); x, y = x[keep], y[keep]."
)


def _count_cross_split_duplicates(x_train: np.ndarray, x_val: np.ndarray) -> int:
    """Count rows of ``x_val`` value-equal to a row of ``x_train``, in O(samples × features)."""
    training_rows: dict[bytes, list[int]] = {}
    for index, row in enumerate(x_train):
        training_rows.setdefault(_row_digest(row), []).append(index)
    # Confirm equality so a digest collision cannot reject valid data.
    return sum(
        1 for row in x_val
        if any(np.array_equal(row, x_train[index]) for index in training_rows.get(_row_digest(row), ()))
    )


def _reject_cross_split_duplicates(x_train: np.ndarray, x_val: np.ndarray) -> None:
    count = _count_cross_split_duplicates(x_train, x_val)
    if count:
        raise TrainingDataError(
            "Identical feature rows occur in training and validation splits "
            f"({count} validation row(s) also appear in training). {DUPLICATE_FIX_HINT}"
        )


def verify_disjoint_feature_rows(left: np.ndarray, right: np.ndarray) -> None:
    """Reject identical examples across a development/held-out split."""
    if (not isinstance(left, np.ndarray) or not isinstance(right, np.ndarray)
            or left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]):
        raise TrainingDataError("Split feature arrays are incompatible")
    count = _count_cross_split_duplicates(left, right)
    if count:
        raise TrainingDataError(
            "Identical feature rows occur in development and held-out test splits "
            f"({count} test row(s) also appear in the development data). {DUPLICATE_FIX_HINT}"
        )


def _data_digest(data: PreparedTrainingData) -> str:
    """Hash original row order without keeping an extra full dataset copy."""
    train_count = len(data.train_indices)
    indices = np.concatenate((data.train_indices, data.val_indices))
    original_order = np.argsort(indices)
    digest = sha256()
    digest.update(_DATA_DOMAIN)
    digest.update(struct.pack("<QQ", len(indices), data.x_train.shape[1]))
    for position in original_order:
        row = (
            data.x_train[position] if position < train_count
            else data.x_val[position - train_count]
        )
        digest.update(row.tobytes(order="C"))
    for position in original_order:
        label = (
            data.y_train[position] if position < train_count
            else data.y_val[position - train_count]
        )
        digest.update(struct.pack("<q", int(label)))
    return digest.hexdigest()


def _split_digest(data_digest: str, train_indices: np.ndarray, val_indices: np.ndarray) -> str:
    digest = sha256()
    digest.update(_SPLIT_DOMAIN)
    digest.update(bytes.fromhex(data_digest))
    digest.update(struct.pack("<QQ", len(train_indices), len(val_indices)))
    digest.update(train_indices.tobytes(order="C"))
    digest.update(val_indices.tobytes(order="C"))
    return digest.hexdigest()


def verify_prepared_training_data(data: PreparedTrainingData) -> None:
    """Reject changed arrays, indices, or references before either model.fit call."""
    if type(data) is not PreparedTrainingData:
        raise TrainingDataError("A PreparedTrainingData instance is required")
    _validate_dataset_ref(data.dataset_ref)
    _validate_seed(data.seed)
    arrays = (data.x_train, data.x_val, data.y_train, data.y_val)
    if any(type(array) is not np.ndarray for array in arrays):
        raise TrainingDataError("Prepared data must contain NumPy arrays")
    if (
        data.x_train.ndim != 2 or data.x_val.ndim != 2
        or data.x_train.shape[1] != data.x_val.shape[1]
        or data.x_train.dtype != _FLOAT_DTYPE or data.x_val.dtype != _FLOAT_DTYPE
        or data.y_train.dtype != _INT_DTYPE or data.y_val.dtype != _INT_DTYPE
        or any(not array.flags.c_contiguous for array in arrays)
        or any(array.flags.writeable for array in arrays)
    ):
        raise TrainingDataError("Prepared feature or label arrays have changed shape or dtype")
    train_count, val_count = len(data.x_train), len(data.x_val)
    sample_count = train_count + val_count
    feature_count = data.x_train.shape[1]
    if (
        train_count < 1 or val_count < 1 or sample_count > MAX_SAMPLES
        or not 1 <= feature_count <= MAX_FEATURES
        or data.y_train.ndim != 1 or len(data.y_train) != train_count
        or data.y_val.ndim != 1 or len(data.y_val) != val_count
        or sum(array.nbytes for array in arrays) > MAX_DATA_BYTES
    ):
        raise TrainingDataError("Prepared data exceeds shape or memory limits")
    if not np.isfinite(data.x_train).all() or not np.isfinite(data.x_val).all():
        raise TrainingDataError("Prepared features contain nonfinite values")
    labels = np.concatenate((data.y_train, data.y_val))
    if type(data.class_count) is not int or _validate_labels(labels, sample_count) != data.class_count:
        raise TrainingDataError("Prepared class count does not match labels")
    if (
        type(data.train_indices) is not np.ndarray
        or type(data.val_indices) is not np.ndarray
        or data.train_indices.ndim != 1 or data.val_indices.ndim != 1
        or data.train_indices.dtype != _INT_DTYPE or data.val_indices.dtype != _INT_DTYPE
        or len(data.train_indices) != train_count or len(data.val_indices) != val_count
        or not data.train_indices.flags.c_contiguous
        or not data.val_indices.flags.c_contiguous
        or data.train_indices.flags.writeable or data.val_indices.flags.writeable
    ):
        raise TrainingDataError("Prepared split indices have changed shape or dtype")
    indices = np.concatenate((data.train_indices, data.val_indices))
    if not np.array_equal(np.sort(indices), np.arange(sample_count, dtype=_INT_DTYPE)):
        raise TrainingDataError("Prepared split indices do not cover disjoint samples")
    expected = np.random.default_rng(data.seed).permutation(sample_count)
    if (
        not np.array_equal(data.val_indices, expected[:val_count])
        or not np.array_equal(data.train_indices, expected[val_count:])
    ):
        raise TrainingDataError("Prepared split indices do not match the recorded seed")
    _reject_cross_split_duplicates(data.x_train, data.x_val)
    actual_data_fingerprint = f"sha256:{_data_digest(data)}"
    if data.data_fingerprint != actual_data_fingerprint:
        raise TrainingDataError("Prepared data fingerprint does not match arrays")
    actual_split_ref = f"sha256:{_split_digest(actual_data_fingerprint[7:], data.train_indices, data.val_indices)}"
    if data.validation_split_ref != actual_split_ref:
        raise TrainingDataError("Prepared validation split reference does not match indices")


def prepare_training_data(
    features: np.ndarray, labels: np.ndarray, *, seed: int,
    validation_fraction: float = 0.2, dataset_ref: str,
) -> PreparedTrainingData:
    """Validate a full dataset and create one deterministic holdout partition.

    Features are cast to float32 only after finite and byte-limit checks. Labels
    must already be sparse integer class indices. No fitted preprocessing runs.
    """
    _validate_dataset_ref(dataset_ref)
    _validate_seed(seed)
    if (
        type(validation_fraction) not in (int, float)
        or not math.isfinite(validation_fraction)
        or not 0 < validation_fraction < 1
    ):
        raise TrainingDataError("validation_fraction must be a finite number between zero and one")
    if type(features) is not np.ndarray or type(labels) is not np.ndarray:
        raise TrainingDataError("features and labels must be NumPy arrays")
    if (
        features.ndim != 2 or not 2 <= features.shape[0] <= MAX_SAMPLES
        or not 1 <= features.shape[1] <= MAX_FEATURES
        or features.dtype.kind not in "iuf"
    ):
        raise TrainingDataError("features must be a bounded two-dimensional numeric array")
    if features.nbytes + labels.nbytes > MAX_DATA_BYTES:
        raise TrainingDataError("Dataset exceeds the memory limit")
    class_count = _validate_labels(labels, features.shape[0])
    prepared_bytes = features.size * _FLOAT_DTYPE.itemsize + labels.size * _INT_DTYPE.itemsize
    if prepared_bytes > MAX_DATA_BYTES:
        raise TrainingDataError("Prepared dataset exceeds the memory limit")
    if not np.isfinite(features).all():
        raise TrainingDataError("features contain nonfinite values")
    with np.errstate(over="ignore", invalid="ignore"):
        canonical_features = np.array(features, dtype=_FLOAT_DTYPE, order="C", copy=True)
    if not np.isfinite(canonical_features).all():
        raise TrainingDataError("features cannot be represented as finite float32 values")
    canonical_labels = np.array(labels, dtype=_INT_DTYPE, order="C", copy=True)
    sample_count = len(canonical_features)
    validation_count = math.ceil(sample_count * validation_fraction)
    if validation_count >= sample_count:
        raise TrainingDataError("validation_fraction leaves no training samples")
    shuffled = np.random.default_rng(seed).permutation(sample_count)
    val_indices = _locked_copy(shuffled[:validation_count], _INT_DTYPE)
    train_indices = _locked_copy(shuffled[validation_count:], _INT_DTYPE)
    partial = PreparedTrainingData(
        x_train=_locked_copy(canonical_features[train_indices], _FLOAT_DTYPE),
        y_train=_locked_copy(canonical_labels[train_indices], _INT_DTYPE),
        x_val=_locked_copy(canonical_features[val_indices], _FLOAT_DTYPE),
        y_val=_locked_copy(canonical_labels[val_indices], _INT_DTYPE),
        dataset_ref=dataset_ref,
        validation_split_ref="", data_fingerprint="",
        train_indices=train_indices, val_indices=val_indices,
        seed=seed, class_count=class_count,
    )
    _reject_cross_split_duplicates(partial.x_train, partial.x_val)
    fingerprint = _data_digest(partial)
    prepared = PreparedTrainingData(
        x_train=partial.x_train, y_train=partial.y_train,
        x_val=partial.x_val, y_val=partial.y_val,
        dataset_ref=dataset_ref,
        validation_split_ref=f"sha256:{_split_digest(fingerprint, train_indices, val_indices)}",
        data_fingerprint=f"sha256:{fingerprint}",
        train_indices=train_indices, val_indices=val_indices,
        seed=seed, class_count=class_count,
    )
    verify_prepared_training_data(prepared)
    return prepared
