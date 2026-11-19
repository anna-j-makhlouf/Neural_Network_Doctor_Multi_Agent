"""Bounded metadata inspection of explicitly supplied in-memory arrays."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict


MAX_ELEMENTS = 2_000_000
MAX_SAMPLES = 100_000
MAX_CLASSES = 100
MAX_BYTES = 32_000_000
Split = Literal["training", "validation", "test", "unspecified"]
Task = Literal["classification", "unspecified"]


class DatasetInspectionError(ValueError):
    """Input data is unsupported or exceeds the bounded inspection cost."""


class DatasetInspection(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    split: Split
    task: Task
    sample_count: int
    data_shape: tuple[int, ...]
    feature_dimensions: tuple[int, ...]
    data_type: str
    finite_minimum: float | None
    finite_maximum: float | None
    missing_count: int
    nonfinite_count: int
    label_count: int | None
    distinct_label_count: int | None
    class_distribution: dict[str, int] | None
    imbalance_ratio: float | None
    dataset_summary: str


def _bounded_array(value: object, *, name: str) -> np.ndarray:
    if isinstance(value, np.ndarray):
        if value.size > MAX_ELEMENTS or value.nbytes > MAX_BYTES:
            raise DatasetInspectionError(f"{name} exceeds inspection size limit")
        return value
    if not isinstance(value, (list, tuple)) or len(value) > MAX_SAMPLES:
        raise DatasetInspectionError(f"{name} must be a bounded NumPy array or list")

    def preflight(item: object, depth: int = 0) -> int:
        if depth > 5:
            raise DatasetInspectionError(f"{name} has too many dimensions")
        if isinstance(item, np.ndarray):
            if item.size > MAX_ELEMENTS or item.nbytes > MAX_BYTES:
                raise DatasetInspectionError(f"{name} exceeds inspection size limit")
            return int(item.size)
        if isinstance(item, (list, tuple)):
            if len(item) > MAX_ELEMENTS:
                raise DatasetInspectionError(f"{name} exceeds inspection size limit")
            total = 0
            for child in item:
                total += preflight(child, depth + 1)
                if total > MAX_ELEMENTS:
                    raise DatasetInspectionError(f"{name} exceeds inspection size limit")
            return total
        if isinstance(item, str) and len(item) > 64:
            raise DatasetInspectionError(f"{name} contains an oversized label")
        return 1

    preflight(value)
    try:
        array = np.asarray(value)
    except (TypeError, ValueError):
        raise DatasetInspectionError(f"{name} has an invalid shape or data type") from None
    if array.size > MAX_ELEMENTS or array.nbytes > MAX_BYTES:
        raise DatasetInspectionError(f"{name} exceeds inspection size limit")
    return array


def inspect_dataset(
    features: object, labels: object | None = None, *, split: Split = "unspecified",
    task: Task = "unspecified",
) -> DatasetInspection:
    """Count shape, finite values and anonymous class frequencies; never save rows."""
    if split not in ("training", "validation", "test", "unspecified"):
        raise DatasetInspectionError("split must be training, validation, test, or unspecified")
    if task not in ("classification", "unspecified"):
        raise DatasetInspectionError("task must be classification or unspecified")
    x = _bounded_array(features, name="features")
    if x.ndim < 2 or x.shape[0] == 0 or x.shape[0] > MAX_SAMPLES or any(n == 0 for n in x.shape[1:]):
        raise DatasetInspectionError("features must be a nonempty sample-by-feature array")
    if x.dtype.kind not in "biuf":
        raise DatasetInspectionError("features must have a numeric or boolean dtype")
    missing = nonfinite = 0
    finite_min = finite_max = None
    if x.dtype.kind == "f":
        missing = int(np.count_nonzero(np.isnan(x)))
        nonfinite = int(np.count_nonzero(~np.isfinite(x)))
        finite = x[np.isfinite(x)]
    else:
        finite = x
    if finite.size:
        finite_min, finite_max = float(np.min(finite)), float(np.max(finite))

    class_distribution = None
    label_count = distinct = None
    ratio = None
    if labels is not None:
        y = _bounded_array(labels, name="labels")
        if y.ndim != 1 or len(y) != len(x):
            raise DatasetInspectionError("labels must be a one-dimensional array aligned with samples")
        if y.dtype.kind not in "biufUS":
            raise DatasetInspectionError("labels must be simple scalar classes")
        if y.dtype.kind == "f" and not np.isfinite(y).all():
            raise DatasetInspectionError("labels must not contain missing or nonfinite values")
        unique, counts = np.unique(y, return_counts=True)
        if task == "classification" and len(unique) > MAX_CLASSES:
            raise DatasetInspectionError("Too many distinct labels for bounded class inspection")
        label_count = len(y)
        distinct = len(unique)
        if task == "classification":
            # Identifiers are anonymous; raw class values may contain private data.
            class_distribution = {f"class_{i}": int(n) for i, n in enumerate(counts)}
            if len(counts) >= 2:
                ratio = float(max(counts) / min(counts))

    summary = (
        f"Supplied {split} split: {len(x)} samples; feature shape {tuple(x.shape[1:])}; "
        f"dtype {x.dtype.name}; finite range "
        f"{(finite_min, finite_max) if finite_min is not None else 'unavailable'}; "
        f"missing values {missing}; nonfinite values {nonfinite}."
    )
    if class_distribution is not None:
        summary += (
            f" Labels supplied for {label_count} samples; {distinct} distinct classes; "
            f"anonymous class counts {class_distribution}; "
            f"largest-to-smallest class ratio {ratio if ratio is not None else 'unavailable'}."
        )
    elif labels is not None:
        summary += f" Labels supplied for {label_count} samples; {distinct} distinct observed values. Classification task was not declared; class balance is unavailable."
    else:
        summary += " Labels were not supplied; class balance is unavailable."
    return DatasetInspection(
        split=split, task=task, sample_count=len(x), data_shape=tuple(int(n) for n in x.shape),
        feature_dimensions=tuple(int(n) for n in x.shape[1:]), data_type=x.dtype.name,
        finite_minimum=finite_min, finite_maximum=finite_max,
        missing_count=missing, nonfinite_count=nonfinite,
        label_count=label_count, distinct_label_count=distinct,
        class_distribution=class_distribution, imbalance_ratio=ratio,
        dataset_summary=summary,
    )
