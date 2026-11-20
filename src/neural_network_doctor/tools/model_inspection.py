"""Read-only inspection of small, already-instantiated built-in Keras models."""

from __future__ import annotations

from math import prod
from typing import Literal

import tensorflow as tf
from pydantic import BaseModel, ConfigDict


MAX_LAYERS = 24
MAX_SUMMARY_CHARS = 1500
_ACTIVATIONS = frozenset({
    "linear", "relu", "sigmoid", "softmax", "tanh", "elu", "selu",
    "gelu", "swish", "softplus", "softsign", "hard_sigmoid",
})
_LAYERS = {
    tf.keras.layers.InputLayer, tf.keras.layers.Dense, tf.keras.layers.Dropout,
    tf.keras.layers.Flatten, tf.keras.layers.BatchNormalization,
    tf.keras.layers.Conv2D,
}


class ModelInspectionError(ValueError):
    """The supplied model cannot be inspected within Task 9's safe scope."""


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class LayerInspection(_Record):
    name: str
    layer_type: str
    parameters: int
    trainable: bool
    units: int | None = None
    activation: str | None = None
    dropout_rate: float | None = None
    filters: int | None = None
    kernel_size: tuple[int, int] | None = None


class ModelInspection(_Record):
    model_name: str
    model_type: Literal["Sequential", "Functional"]
    input_shape: tuple[int | None, ...] | None
    output_shape: tuple[int | None, ...] | None
    layers: tuple[LayerInspection, ...]
    layer_count: int
    total_parameters: int
    trainable_parameters: int
    non_trainable_parameters: int
    compiled: bool
    optimizer_name: str | None = None
    loss_name: str | None = None
    architecture_summary: str


def _shape(value: object) -> tuple[int | None, ...] | None:
    if not isinstance(value, (tuple, list)):
        return None
    if any(item is not None and (type(item) is not int or item < 0) for item in value):
        return None
    return tuple(value)


def _activation(layer: object) -> str:
    name = getattr(getattr(layer, "activation", None), "__name__", None)
    if name not in _ACTIVATIONS:
        raise ModelInspectionError("Unsupported or custom activation function")
    return name


def inspect_model(model: object) -> ModelInspection:
    """Inspect metadata only; never call the model, read weights, or deserialize."""
    if type(model) is tf.keras.Sequential:
        model_type: Literal["Sequential", "Functional"] = "Sequential"
    elif type(model).__name__ == "Functional" and type(model).__module__.startswith("keras."):
        model_type = "Functional"
    else:
        raise ModelInspectionError("Only built-in Sequential or simple Functional models are supported")
    if not model.built:
        raise ModelInspectionError("Model is unbuilt; provide an already-built model")
    if model_type == "Functional" and (len(model.inputs) != 1 or len(model.outputs) != 1):
        raise ModelInspectionError("Functional model must have one input and one output")
    if not 1 <= len(model.layers) <= MAX_LAYERS:
        raise ModelInspectionError(f"Model must have between 1 and {MAX_LAYERS} layers")
    records: list[LayerInspection] = []
    for layer in model.layers:
        if type(layer) not in _LAYERS:
            raise ModelInspectionError(f"Unsupported layer type: {type(layer).__name__}")
        details: dict[str, object] = {}
        if type(layer) is tf.keras.layers.Dense:
            details = {"units": int(layer.units), "activation": _activation(layer)}
        elif type(layer) is tf.keras.layers.Dropout:
            details = {"dropout_rate": float(layer.rate)}
        elif type(layer) is tf.keras.layers.Conv2D:
            details = {
                "filters": int(layer.filters), "kernel_size": tuple(int(x) for x in layer.kernel_size),
                "activation": _activation(layer),
            }
        records.append(LayerInspection(
            name=layer.name, layer_type=type(layer).__name__,
            parameters=int(layer.count_params()), trainable=bool(layer.trainable), **details,
        ))
    total = int(model.count_params())
    if total < 0 or total > 100_000_000:
        raise ModelInspectionError("Model parameter count exceeds inspection limit")
    trainable = sum(prod(int(dim) for dim in weight.shape) for weight in model.trainable_weights)
    non_trainable = sum(prod(int(dim) for dim in weight.shape) for weight in model.non_trainable_weights)
    if total != trainable + non_trainable:
        raise ModelInspectionError("Model parameter counts are inconsistent")
    try:
        input_shape = _shape(model.input_shape)
        output_shape = _shape(model.output_shape)
    except (AttributeError, ValueError):
        input_shape = output_shape = None
    compiled = bool(model.compiled)
    optimizer = getattr(model, "optimizer", None) if compiled else None
    loss = getattr(model, "loss", None) if compiled else None
    loss_name = loss if isinstance(loss, str) else (
        type(loss).__name__ if isinstance(loss, tf.keras.losses.Loss) else None
    )
    dense_indices = [
        index for index, layer in enumerate(model.layers)
        if type(layer) is tf.keras.layers.Dense
    ]
    dense_only_sequential = (
        model_type == "Sequential"
        and bool(dense_indices)
        and all(
            type(layer) in {tf.keras.layers.InputLayer, tf.keras.layers.Dense}
            for layer in model.layers
        )
    )
    hidden_dense_indices = set(dense_indices[:-1]) if dense_only_sequential else set()
    parts = []
    for index, item in enumerate(records):
        if dense_only_sequential and index in dense_indices:
            role = "hidden" if index in hidden_dense_indices else "output"
            parts.append(
                f"Layer index {index}: {role} Dense("
                f"{item.units}, {item.activation}, {item.parameters})"
            )
            continue
        extra = (
            f" units={item.units}, activation={item.activation}" if item.units is not None else
            f" rate={item.dropout_rate:g}" if item.dropout_rate is not None else
            f" filters={item.filters}, kernel={item.kernel_size}, activation={item.activation}"
            if item.filters is not None else ""
        )
        parts.append(f"{item.layer_type}(index={index}{',' + extra if extra else ''}, params={item.parameters})")
    model_label = "Dense-only Sequential" if dense_only_sequential else model_type
    layer_label = (
        "layers (Dense fields: units, activation, parameters)"
        if dense_only_sequential else "layers"
    )
    summary = (
        f"Built {model_label} model; input shape {input_shape or 'unavailable'}; "
        f"output shape {output_shape or 'unavailable'}; {layer_label}: {' -> '.join(parts)}; "
        f"parameters: total={total}, trainable={trainable}, non_trainable={non_trainable}."
    )
    if len(summary) > MAX_SUMMARY_CHARS:
        raise ModelInspectionError("Architecture summary exceeds diagnosis input limit")
    return ModelInspection(
        model_name=model.name, model_type=model_type, input_shape=input_shape,
        output_shape=output_shape, layers=tuple(records), layer_count=len(records),
        total_parameters=total, trainable_parameters=trainable,
        non_trainable_parameters=non_trainable, compiled=compiled,
        optimizer_name=type(optimizer).__name__ if optimizer is not None else None,
        loss_name=loss_name, architecture_summary=summary,
    )
