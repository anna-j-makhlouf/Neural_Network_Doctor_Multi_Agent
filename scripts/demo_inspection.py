"""Inspect a real, untrained Keras model offline (no training, no Gemini)."""

from __future__ import annotations

import tensorflow as tf

from neural_network_doctor.tools.model_inspection import inspect_model


def main() -> int:
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(8,)),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ], name="untrained_demo_classifier")
    architecture = inspect_model(model)
    print("Real Keras model inspected; it was not trained, evaluated, or saved.")
    print(f"Model: {architecture.model_name} ({architecture.model_type})")
    print(f"Shapes: {architecture.input_shape} -> {architecture.output_shape}")
    print(f"Parameters: total={architecture.total_parameters}, trainable={architecture.trainable_parameters}, "
          f"non-trainable={architecture.non_trainable_parameters}")
    print(f"Layers: {[(layer.layer_type, layer.parameters) for layer in architecture.layers]}")
    print(f"Architecture summary given to the agents: {architecture.architecture_summary}")
    print("No Gemini request occurred.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
