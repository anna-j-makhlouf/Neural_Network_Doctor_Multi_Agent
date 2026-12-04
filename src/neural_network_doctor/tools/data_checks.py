"""Python-measured data facts that curves alone cannot show.

Two failure modes look alike in accuracy curves: a model that has learned
nothing but the most common class, and a model that is merely slow. These
checks measure which one happened, and whether the input features look
unscaled, so the agents and the final report do not have to guess.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from neural_network_doctor.graph.state import DataChecks
from neural_network_doctor.tools.training_data import PreparedTrainingData

# Standardized or [0, 1]-scaled features rarely exceed these; raw measurements
# (areas, counts, prices) usually do. A large spread ratio alone is not enough:
# [0, 1] data with near-constant columns (e.g. image edge pixels) has one too,
# so it only counts when values also leave the small range scaled data uses.
UNSCALED_ABS_MAX = 20.0
UNSCALED_STD_RATIO = 50.0
SCALED_RANGE_ABS_MAX = 5.0
PREDICTION_BATCH_SIZE = 256


def predicted_classes(model: tf.keras.Model, features: np.ndarray) -> np.ndarray:
    """Class index per row for softmax (N units) or sigmoid (1 unit) outputs."""
    outputs = np.asarray(model.predict(features, batch_size=PREDICTION_BATCH_SIZE, verbose=0))
    if outputs.ndim == 2 and outputs.shape[1] > 1:
        return outputs.argmax(axis=1)
    return (outputs.reshape(-1) > 0.5).astype(np.int64)


def measure_data_checks(model: tf.keras.Model, data: PreparedTrainingData) -> DataChecks:
    """Measure class balance, the baseline's prediction spread and feature scale."""
    _, counts = np.unique(data.y_val, return_counts=True)
    predicted = predicted_classes(model, data.x_val)
    predicted_count = int(np.unique(predicted).size)

    x_train = np.asarray(data.x_train, dtype=np.float64)
    abs_max = float(np.abs(x_train).max()) if x_train.size else 0.0
    stds = x_train.std(axis=0) if x_train.size else np.array([])
    nonzero = stds[stds > 1e-12]
    std_ratio = float(nonzero.max() / nonzero.min()) if nonzero.size >= 2 else None

    return DataChecks(
        validation_size=int(data.y_val.size),
        class_count=int(data.class_count),
        validation_majority_class_share=float(counts.max() / counts.sum()),
        baseline_predicted_class_count=predicted_count,
        baseline_predicts_single_class=predicted_count == 1,
        feature_abs_max=abs_max,
        feature_std_ratio=std_ratio,
        features_look_unscaled=abs_max > UNSCALED_ABS_MAX
        or (std_ratio is not None and std_ratio > UNSCALED_STD_RATIO and abs_max > SCALED_RANGE_ABS_MAX),
    )
