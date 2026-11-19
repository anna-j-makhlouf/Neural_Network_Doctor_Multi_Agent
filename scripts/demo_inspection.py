"""Inspect a real, untrained Keras model and small synthetic arrays offline."""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from neural_network_doctor.tools.dataset_inspection import inspect_dataset
from neural_network_doctor.tools.history_analysis import analyze_history
from neural_network_doctor.tools.inspection import inspect_model_to_state
from neural_network_doctor.tools.model_inspection import inspect_model


def main() -> int:
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(8,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ], name="untrained_demo_classifier")
    features = np.arange(96, dtype=np.float32).reshape(12, 8) / 100
    labels = np.array([0, 1] * 6, dtype=np.int64)
    architecture = inspect_model(model)
    dataset = inspect_dataset(features, labels, split="training", task="classification")
    state = inspect_model_to_state(
        model, dataset_features=features, dataset_labels=labels, dataset_split="training",
        dataset_task="classification",
        dataset_ref="synthetic-in-memory-demo",
    )
    print("Real Keras model inspected; it was not trained, evaluated, or saved.")
    print(f"Model: {architecture.model_name} ({architecture.model_type})")
    print(f"Shapes: {architecture.input_shape} -> {architecture.output_shape}")
    print(f"Parameters: total={architecture.total_parameters}, trainable={architecture.trainable_parameters}, non-trainable={architecture.non_trainable_parameters}")
    print(f"Layers: {[(layer.layer_type, layer.parameters) for layer in architecture.layers]}")
    print(f"Dataset: {dataset.dataset_summary}")
    print(f"DoctorState architecture: {state.architecture_summary}")
    print(f"DoctorState dataset: {state.dataset_summary}")
    print(f"DoctorState history={state.training_history}, evaluation={state.evaluation_metrics}")
    # Separate fictional history illustrates normalization, not this model's training.
    fictional = analyze_history({"loss": [0.9, 0.7], "val_loss": [1.0, 0.8]})
    print(f"Separate synthetic example history: {fictional.epoch_count} epochs; lowest validation loss at epoch {fictional.lowest_validation_loss.epoch}.")
    print("No Gemini request occurred.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
