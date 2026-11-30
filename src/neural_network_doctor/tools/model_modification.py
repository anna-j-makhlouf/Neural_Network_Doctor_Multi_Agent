"""Apply one grounded proposal to an independent, small Keras classifier.

This boundary accepts an already-instantiated model. It never loads a model
file, executes model-generated code, trains, evaluates, or writes experiments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import tensorflow as tf
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, ValidationError

from neural_network_doctor.agents.modification import (
    ActivationParameters, AdamBetaParameters, DropoutParameters, EarlyStoppingParameters, InitializerParameters, L1Parameters, L2Parameters,
    GradientClippingParameters, LayerWidthParameters, LearningRateParameters, ModificationKind, MomentumParameters, OptimizerParameters,
    ModificationValidationError,
    validate_modification_report,
)
from neural_network_doctor.graph.state import DoctorState, ModificationProposal
from neural_network_doctor.tools.model_inspection import (
    MAX_LAYERS, ModelInspection, ModelInspectionError, inspect_model,
)
from neural_network_doctor.utils.metrics import ACCURACY_ALIASES


MAX_MODEL_PARAMETERS = 1_000_000
MAX_INPUT_FEATURES = 4096
_LOSSES = frozenset({
    "binary_crossentropy", "categorical_crossentropy", "sparse_categorical_crossentropy",
})
_OPTIMIZERS = {"Adam": tf.keras.optimizers.Adam, "SGD": tf.keras.optimizers.SGD,
               "RMSprop": tf.keras.optimizers.RMSprop, "AdamW": tf.keras.optimizers.AdamW}
_INITIALIZERS = frozenset({
    tf.keras.initializers.GlorotUniform, tf.keras.initializers.GlorotNormal,
    tf.keras.initializers.HeNormal, tf.keras.initializers.HeUniform,
    tf.keras.initializers.LecunNormal, tf.keras.initializers.LecunUniform,
    tf.keras.initializers.Zeros, tf.keras.initializers.Ones,
    tf.keras.initializers.RandomNormal, tf.keras.initializers.RandomUniform,
})


class ModelModificationError(ValueError):
    """A proposal, model, or compilation setting is unsupported at execution."""


class CompilationSpec(BaseModel):
    """Explicit supported compile settings for an otherwise uncompiled model."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)
    optimizer: Literal["Adam", "SGD", "RMSprop", "AdamW"]
    loss: Literal[
        "binary_crossentropy", "categorical_crossentropy", "sparse_categorical_crossentropy"
    ]
    metrics: tuple[Literal[
        "accuracy", "binary_accuracy", "categorical_accuracy", "sparse_categorical_accuracy"
    ], ...] = ()
    learning_rate: FiniteFloat = Field(gt=0, le=0.1)


@dataclass(frozen=True)
class CompilationSettings:
    optimizer: str
    loss: str
    metrics: tuple[str, ...]
    learning_rate: float
    source: Literal["original_model", "explicit_specification"]


@dataclass(frozen=True)
class ModelModificationResult:
    model: tf.keras.Sequential
    kind: ModificationKind
    parameters: dict[str, object]
    original_architecture_summary: str
    candidate_architecture_summary: str
    original_parameter_count: int
    candidate_parameter_count: int
    change_description: str
    change_category: Literal["architecture", "compilation", "training_callback"]
    weight_policy: Literal["copied_compatible_weights", "fresh_initialization"]
    compilation_policy: str
    compilation: CompilationSettings
    callbacks: tuple[tf.keras.callbacks.Callback, ...]


@dataclass(frozen=True)
class _CompilePlan:
    optimizer_class: type[tf.keras.optimizers.Optimizer]
    optimizer_config: dict[str, object]
    loss: str
    metrics: tuple[str, ...]
    source: Literal["original_model", "explicit_specification"]


def _primitive_config(config: dict[str, object]) -> bool:
    return all(
        isinstance(key, str) and (
            value is None or type(value) in (str, bool) or
            (type(value) in (int, float) and math.isfinite(value))
        )
        for key, value in config.items()
    )


def _copy_initializer(initializer: object) -> tf.keras.initializers.Initializer:
    if type(initializer) not in _INITIALIZERS:
        raise ModelModificationError("Unsupported Dense initializer.")
    config = initializer.get_config()
    if not isinstance(config, dict) or not _primitive_config(config):
        raise ModelModificationError("Unsupported Dense initializer settings.")
    return type(initializer).from_config(config)


def _copy_regularizer(regularizer: object) -> tf.keras.regularizers.Regularizer | None:
    if regularizer is None:
        return None
    if type(regularizer) not in (tf.keras.regularizers.L1, tf.keras.regularizers.L2, tf.keras.regularizers.L1L2):
        raise ModelModificationError("Unsupported kernel regularizer.")
    config = regularizer.get_config()
    if not _primitive_config(config) or any(type(v) not in (int, float) or v < 0 for v in config.values()):
        raise ModelModificationError("Invalid existing kernel regularizer.")
    return type(regularizer).from_config(config)


def _validate_layer(layer: tf.keras.layers.Layer) -> None:
    if getattr(layer.dtype_policy, "name", None) != "float32":
        raise ModelModificationError("Only float32 layers are supported.")
    if type(layer) is tf.keras.layers.Dense:
        name = getattr(layer.activation, "__name__", None)
        if name is None or tf.keras.activations.get(name) is not layer.activation:
            raise ModelModificationError("Custom Dense activations are unsupported.")
        if any(getattr(layer, field) is not None for field in (
            "bias_regularizer", "activity_regularizer", "kernel_constraint", "bias_constraint",
        )):
            raise ModelModificationError("Unsupported Dense regularizer or constraint.")
        if layer.get_config().get("quantization_config") is not None:
            raise ModelModificationError("Quantized Dense layers are unsupported.")
        expected = 2 if layer.use_bias else 1
        if len(layer.weights) != expected:
            raise ModelModificationError("Dense layer has unsupported extra weights.")
        _copy_initializer(layer.kernel_initializer)
        _copy_initializer(layer.bias_initializer)
        _copy_regularizer(layer.kernel_regularizer)
    elif type(layer) is tf.keras.layers.Dropout:
        if layer.noise_shape is not None or layer.weights:
            raise ModelModificationError("Dropout with noise shape or weights is unsupported.")
    else:
        raise ModelModificationError("Only built-in Dense and Dropout layers are supported.")


def _clone_layer(
    layer: tf.keras.layers.Layer, *, units: int | None = None,
    dropout_rate: float | None = None, l2_factor: float | None = None,
    activation: str | None = None, l1_factor: float | None = None,
    initializer: str | None = None,
) -> tf.keras.layers.Layer:
    if type(layer) is tf.keras.layers.Dense:
        regularizer = (
            tf.keras.regularizers.L2(l2_factor) if l2_factor is not None
            else _copy_regularizer(layer.kernel_regularizer)
        )
        if l1_factor is not None:
            existing_l2 = float(getattr(regularizer, "l2", 0.0)) if regularizer is not None else 0.0
            regularizer = tf.keras.regularizers.L1L2(l1=l1_factor, l2=existing_l2) if existing_l2 else tf.keras.regularizers.L1(l1_factor)
        return tf.keras.layers.Dense(
            units=units if units is not None else layer.units,
            activation=activation if activation is not None else layer.activation.__name__, use_bias=layer.use_bias,
            kernel_initializer=tf.keras.initializers.get(initializer) if initializer is not None else _copy_initializer(layer.kernel_initializer),
            bias_initializer=_copy_initializer(layer.bias_initializer),
            kernel_regularizer=regularizer, name=layer.name,
            trainable=layer.trainable, dtype="float32",
        )
    if type(layer) is tf.keras.layers.Dropout:
        return tf.keras.layers.Dropout(
            rate=dropout_rate if dropout_rate is not None else layer.rate,
            seed=layer.seed, name=layer.name, trainable=layer.trainable, dtype="float32",
        )
    raise ModelModificationError("Unsupported layer type.")


def _validate_proposal(proposal: ModificationProposal, state: DoctorState) -> dict[str, object]:
    if type(state) is not DoctorState or type(proposal) is not ModificationProposal:
        raise ModelModificationError("A validated DoctorState and ModificationProposal are required.")
    if proposal.research_evidence_index is None:
        raise ModelModificationError("Proposal lacks a research evidence index.")
    if not any(
        proposal.model_dump(mode="python") == item.model_dump(mode="python")
        for item in state.proposed_modifications
    ):
        raise ModelModificationError("Proposal is absent from the current state.")
    try:
        _, checked = validate_modification_report({
            "proposals": [proposal.model_dump(mode="python")],
            "summary": "One grounded modification is proposed.",
        }, state)
    except (ValidationError, ModificationValidationError, TypeError, ValueError):
        raise ModelModificationError("Proposal failed execution-boundary grounding or parameter validation.") from None
    if len(checked) != 1 or checked[0].model_dump(mode="python") != proposal.model_dump(mode="python"):
        raise ModelModificationError("Proposal changed during execution-boundary validation.")
    return checked[0].parameters


def _validate_model(model: object) -> tuple[ModelInspection, int, list[int]]:
    if type(model) is not tf.keras.Sequential:
        raise ModelModificationError("Only built Sequential models are supported.")
    try:
        inspection = inspect_model(model)
    except (ModelInspectionError, ValueError, TypeError):
        raise ModelModificationError("Model inspection failed or the model is unsupported.") from None
    if (
        inspection.input_shape is None or len(inspection.input_shape) != 2
        or inspection.input_shape[0] is not None
        or type(inspection.input_shape[1]) is not int
        or not 1 <= inspection.input_shape[1] <= MAX_INPUT_FEATURES
        or inspection.output_shape is None or len(inspection.output_shape) != 2
        or inspection.output_shape[0] is not None
    ):
        raise ModelModificationError("Only fixed-width, single-input classifiers are supported.")
    if inspection.total_parameters > MAX_MODEL_PARAMETERS:
        raise ModelModificationError("Original model exceeds the parameter limit.")
    if not model.trainable:
        raise ModelModificationError("A fully frozen model is not a supported modification target.")
    if any(type(layer) not in (tf.keras.layers.Dense, tf.keras.layers.Dropout) for layer in model.layers):
        raise ModelModificationError("Model contains an unsupported layer.")
    if type(model.layers[-1]) is not tf.keras.layers.Dense:
        raise ModelModificationError("Output must be the final Dense layer.")
    for layer in model.layers:
        try:
            _validate_layer(layer)
        except ModelModificationError:
            raise
        except Exception:
            raise ModelModificationError("Layer configuration cannot be safely reconstructed.") from None
    dense_indices = [
        index for index, layer in enumerate(model.layers)
        if type(layer) is tf.keras.layers.Dense
    ]
    return inspection, inspection.input_shape[1], dense_indices[:-1]


def _compile_plan(
    model: tf.keras.Sequential, spec: CompilationSpec | None,
) -> _CompilePlan:
    if model.compiled:
        if spec is not None:
            raise ModelModificationError("A compiled model cannot also use a compilation specification.")
        optimizer = model.optimizer
        if type(optimizer) not in _OPTIMIZERS.values():
            raise ModelModificationError("Unsupported optimizer algorithm.")
        compile_config = model.get_compile_config()
        if (
            compile_config.get("loss_weights") is not None
            or compile_config.get("weighted_metrics") is not None
            or compile_config.get("run_eagerly") is not False
            or compile_config.get("steps_per_execution") != 1
            or compile_config.get("jit_compile") is not False
        ):
            raise ModelModificationError("Unsupported nondefault compilation settings.")
        loss = compile_config.get("loss")
        metrics = compile_config.get("metrics") or []
        optimizer_config = optimizer.get_config()
        source: Literal["original_model", "explicit_specification"] = "original_model"
        optimizer_class = type(optimizer)
    else:
        if type(spec) is not CompilationSpec:
            raise ModelModificationError("Uncompiled models require an explicit CompilationSpec.")
        loss = spec.loss
        metrics = list(spec.metrics)
        optimizer_class = _OPTIMIZERS[spec.optimizer]
        optimizer_config = optimizer_class(learning_rate=spec.learning_rate).get_config()
        source = "explicit_specification"
    if type(loss) is not str or loss not in _LOSSES or not isinstance(metrics, (list, tuple)) or (
        len(metrics) > 1 or any(type(metric) is not str or metric not in ACCURACY_ALIASES for metric in metrics)
    ):
        raise ModelModificationError("Only supported classification loss and accuracy metrics are accepted.")
    if not isinstance(optimizer_config, dict) or not _primitive_config(optimizer_config):
        raise ModelModificationError("Optimizer configuration is unsupported or contains a schedule.")
    learning_rate = optimizer_config.get("learning_rate")
    if type(learning_rate) not in (int, float) or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ModelModificationError("Optimizer learning rate must be a fixed positive value.")
    return _CompilePlan(optimizer_class, optimizer_config, loss, tuple(metrics), source)


def _check_classifier(plan: _CompilePlan, model: tf.keras.Sequential) -> None:
    units = model.layers[-1].units
    activation = model.layers[-1].activation.__name__
    if plan.loss == "binary_crossentropy":
        supported = units == 1 and activation == "sigmoid"
    else:
        supported = units >= 2 and activation == "softmax"
    if not supported:
        raise ModelModificationError("Output units or activation do not match the classification loss.")


def _estimated_parameters(
    model: tf.keras.Sequential, input_features: int,
    *, width_index: int | None = None, width_units: int | None = None,
) -> int:
    features = input_features
    count = 0
    for index, layer in enumerate(model.layers):
        if type(layer) is tf.keras.layers.Dense:
            units = width_units if index == width_index else layer.units
            count += features * units + (units if layer.use_bias else 0)
            features = units
    return count


def _same_learning_rate(left: float, right: float) -> bool:
    return math.isclose(left, right, rel_tol=1e-7, abs_tol=1e-9)


def build_fresh_supported_clone(
    original_model: tf.keras.Model, *,
    compilation_spec: CompilationSpec | None = None,
) -> tf.keras.Sequential:
    """Rebuild a supported model without copying weights or optimizer state.

    Task 14 seeds Keras before calling this factory. Only validated built-in
    layers, initializers, loss, metrics, and optimizer settings are rebuilt.
    """
    inspection, input_features, _ = _validate_model(original_model)
    try:
        plan = _compile_plan(original_model, compilation_spec)
        _check_classifier(plan, original_model)
        clone = tf.keras.Sequential(
            [tf.keras.Input(shape=(input_features,)), *[
                _clone_layer(layer) for layer in original_model.layers
            ]],
            name=f"{original_model.name}_fresh_baseline",
        )
        clone.compile(
            optimizer=plan.optimizer_class.from_config(dict(plan.optimizer_config)),
            loss=plan.loss, metrics=list(plan.metrics),
            run_eagerly=False, steps_per_execution=1, jit_compile=False,
        )
        rebuilt = inspect_model(clone)
    except ModelModificationError:
        raise
    except Exception:
        raise ModelModificationError("Fresh model reconstruction failed.") from None
    if (
        not clone.built or rebuilt.input_shape != inspection.input_shape
        or rebuilt.output_shape != inspection.output_shape
        or rebuilt.total_parameters != inspection.total_parameters
        or any(new is old for new in clone.layers for old in original_model.layers)
        or any(new is old for new in clone.weights for old in original_model.weights)
        or clone.optimizer is getattr(original_model, "optimizer", None)
    ):
        raise ModelModificationError("Fresh model failed independence or shape validation.")
    return clone


def apply_model_modification(
    original_model: tf.keras.Model,
    proposal: ModificationProposal,
    *,
    state: DoctorState,
    compilation_spec: CompilationSpec | None = None,
) -> ModelModificationResult:
    """Revalidate one state proposal and create an independent real candidate.

    Compatible weights are copied except for width or initializer changes,
    where the entire candidate starts fresh. The optimizer is always new and its
    training state is never copied. No callbacks are invoked here.
    """
    if type(state) is not DoctorState:
        raise ModelModificationError("A validated DoctorState is required.")
    try:
        state = DoctorState.model_validate_json(state.model_dump_json(warnings="error"))
    except Exception:
        raise ModelModificationError("State failed execution-boundary validation.") from None
    parameters = _validate_proposal(proposal, state)
    inspection, input_features, hidden_dense = _validate_model(original_model)
    if not state.model_ref or state.architecture_summary != inspection.architecture_summary:
        raise ModelModificationError("State does not identify this inspected model.")
    try:
        plan = _compile_plan(original_model, compilation_spec)
    except ModelModificationError:
        raise
    except Exception:
        raise ModelModificationError("Compilation settings cannot be safely reconstructed.") from None
    _check_classifier(plan, original_model)
    if (
        state.optimization_objective is not None
        and state.optimization_objective.metric_name == "validation_accuracy"
        and not plan.metrics
    ):
        raise ModelModificationError("The accuracy objective requires a compiled accuracy metric.")
    kind = proposal.kind
    width_index: int | None = None
    width_units: int | None = None
    dropout_index: int | None = None
    insert_after: int | None = None
    l2_indices: set[int] = set()
    l1_index: int | None = None
    l1_factor: float | None = None
    activation_index: int | None = None
    activation_name: str | None = None
    initializer_index: int | None = None
    initializer_name: str | None = None
    optimizer_name: str | None = None
    clipnorm: float | None = None
    momentum: float | None = None
    beta_parameters: dict[str, float] = {}
    callbacks: tuple[tf.keras.callbacks.Callback, ...] = ()
    category: Literal["architecture", "compilation", "training_callback"]
    description: str

    if kind == "learning_rate":
        requested = LearningRateParameters.model_validate(parameters).value
        if _same_learning_rate(float(plan.optimizer_config["learning_rate"]), requested):
            raise ModelModificationError("Requested learning rate is unchanged.")
        category = "compilation"
        description = f"Set independent {plan.optimizer_class.__name__} learning rate to {requested:g}."
    elif kind == "optimizer":
        optimizer_name = OptimizerParameters.model_validate(parameters).name
        if optimizer_name == plan.optimizer_class.__name__:
            raise ModelModificationError("Requested optimizer is unchanged.")
        category = "compilation"
        description = f"Changed optimizer from {plan.optimizer_class.__name__} to {optimizer_name}; preserved learning rate."
    elif kind == "gradient_clipping":
        clipnorm = GradientClippingParameters.model_validate(parameters).clipnorm
        if plan.optimizer_config.get("clipvalue") is not None or plan.optimizer_config.get("global_clipnorm") is not None:
            raise ModelModificationError("Existing incompatible clipping must be removed separately.")
        if plan.optimizer_config.get("clipnorm") == clipnorm:
            raise ModelModificationError("Requested clipping is unchanged.")
        category = "compilation"
        description = f"Set optimizer clipnorm to {clipnorm:g}; other optimizer settings preserved."
    elif kind == "momentum":
        momentum = MomentumParameters.model_validate(parameters).momentum
        if plan.optimizer_class is not tf.keras.optimizers.SGD:
            raise ModelModificationError("Momentum changes require SGD.")
        if plan.optimizer_config.get("momentum") == momentum:
            raise ModelModificationError("Requested momentum is unchanged.")
        category = "compilation"
        description = f"Set SGD momentum to {momentum:g}; other optimizer settings preserved."
    elif kind == "adam_beta":
        if plan.optimizer_class not in (tf.keras.optimizers.Adam, tf.keras.optimizers.AdamW):
            raise ModelModificationError("Beta changes require Adam or AdamW.")
        beta_parameters = AdamBetaParameters.model_validate(parameters).model_dump(exclude_none=True)
        if all(plan.optimizer_config.get(key) == value for key, value in beta_parameters.items()):
            raise ModelModificationError("Requested beta settings are unchanged.")
        category = "compilation"
        description = "Changed Adam beta settings; other optimizer settings preserved."
    elif kind == "dropout":
        if not hidden_dense:
            raise ModelModificationError("Dropout requires a hidden Dense layer.")
        requested = DropoutParameters.model_validate(parameters).rate
        for index in hidden_dense:
            if index + 1 < len(original_model.layers) and type(original_model.layers[index + 1]) is tf.keras.layers.Dropout:
                dropout_index = index + 1
                break
        if dropout_index is not None:
            if _same_learning_rate(float(original_model.layers[dropout_index].rate), requested):
                raise ModelModificationError("Requested Dropout rate is unchanged.")
            description = f"Changed Dropout at layer index {dropout_index} to rate {requested:g}."
        else:
            insert_after = hidden_dense[0]
            if len(original_model.layers) + 1 > MAX_LAYERS:
                raise ModelModificationError("Candidate would exceed the layer limit.")
            description = f"Inserted Dropout after hidden Dense layer index {insert_after} at rate {requested:g}."
        category = "architecture"
    elif kind == "l2":
        if not hidden_dense:
            raise ModelModificationError("L2 requires a hidden Dense layer.")
        requested = L2Parameters.model_validate(parameters).factor
        if any(original_model.layers[index].kernel_regularizer is not None for index in hidden_dense):
            raise ModelModificationError("An existing hidden kernel regularizer cannot be overwritten.")
        l2_indices = set(hidden_dense)
        category = "architecture"
        description = "Applied L2 to hidden Dense kernels only; output and biases were preserved."
    elif kind == "l1":
        checked = L1Parameters.model_validate(parameters)
        l1_index, l1_factor = checked.target_layer_index, checked.factor
        if l1_index not in hidden_dense:
            raise ModelModificationError("Target index is not a hidden Dense layer.")
        existing = original_model.layers[l1_index].kernel_regularizer
        if existing is not None and float(getattr(existing, "l1", 0.0)) > 0:
            raise ModelModificationError("An existing L1 regularizer cannot be overwritten.")
        category = "architecture"
        description = f"Applied L1 to hidden Dense layer {l1_index}, preserving existing L2 if present."
    elif kind == "layer_width":
        checked = LayerWidthParameters.model_validate(parameters)
        width_index, width_units = checked.target_layer_index, checked.units
        if width_index not in hidden_dense:
            raise ModelModificationError("Target index is not a hidden Dense layer.")
        if original_model.layers[width_index].units == width_units:
            raise ModelModificationError("Requested hidden layer width is unchanged.")
        category = "architecture"
        description = f"Resized hidden Dense layer index {width_index} to {width_units} units."
    elif kind == "activation":
        checked = ActivationParameters.model_validate(parameters)
        activation_index, activation_name = checked.target_layer_index, checked.activation
        if activation_index not in hidden_dense:
            raise ModelModificationError("Target index is not a hidden Dense layer.")
        if original_model.layers[activation_index].activation.__name__ == activation_name:
            raise ModelModificationError("Requested activation is unchanged.")
        category = "architecture"
        description = f"Changed hidden Dense layer index {activation_index} activation to {activation_name}."
    elif kind == "initializer":
        checked = InitializerParameters.model_validate(parameters)
        initializer_index, initializer_name = checked.target_layer_index, checked.initializer
        if initializer_index not in hidden_dense:
            raise ModelModificationError("Target index is not a hidden Dense layer.")
        if type(original_model.layers[initializer_index].kernel_initializer) is type(tf.keras.initializers.get(initializer_name)):
            raise ModelModificationError("Requested initializer is unchanged.")
        category = "architecture"
        description = f"Changed hidden Dense layer index {initializer_index} kernel initializer to {initializer_name}."
    elif kind == "early_stopping":
        checked = EarlyStoppingParameters.model_validate(parameters)
        if checked.monitor == "val_accuracy" and "accuracy" not in plan.metrics:
            raise ModelModificationError("val_accuracy requires a compiled accuracy metric.")
        callbacks = (tf.keras.callbacks.EarlyStopping(
            monitor=checked.monitor, patience=checked.patience,
            restore_best_weights=checked.restore_best_weights,
            mode="min" if checked.monitor == "val_loss" else "max",
        ),)
        category = "training_callback"
        description = f"Prepared EarlyStopping for {checked.monitor}; it has not run."
    else:
        raise ModelModificationError("Unsupported modification kind.")

    estimated = _estimated_parameters(
        original_model, input_features, width_index=width_index, width_units=width_units,
    )
    if estimated > MAX_MODEL_PARAMETERS:
        raise ModelModificationError("Candidate would exceed the parameter limit.")
    original_weights = [value.copy() for value in original_model.get_weights()]
    if any(not np.all(np.isfinite(value)) for value in original_weights):
        raise ModelModificationError("Original model weights contain nonfinite values.")
    try:
        cloned_layers: list[tf.keras.layers.Layer] = []
        for index, layer in enumerate(original_model.layers):
            cloned_layers.append(_clone_layer(
                layer,
                units=width_units if index == width_index else None,
                dropout_rate=requested if index == dropout_index else None,
                l2_factor=requested if index in l2_indices else None,
                activation=activation_name if index == activation_index else None,
                initializer=initializer_name if index == initializer_index else None,
                l1_factor=l1_factor if index == l1_index else None,
            ))
            if index == insert_after:
                cloned_layers.append(tf.keras.layers.Dropout(rate=requested, dtype="float32"))
        candidate = tf.keras.Sequential(
            [tf.keras.Input(shape=(input_features,)), *cloned_layers],
            name=f"{original_model.name}_candidate",
        )
        if kind in ("layer_width", "initializer"):
            weight_policy: Literal["copied_compatible_weights", "fresh_initialization"] = "fresh_initialization"
        else:
            candidate.set_weights(original_weights)
            weight_policy = "copied_compatible_weights"
        optimizer_config = dict(plan.optimizer_config)
        if kind == "learning_rate":
            optimizer_config["learning_rate"] = requested
        if kind == "gradient_clipping":
            optimizer_config["clipnorm"] = clipnorm
        if kind == "momentum":
            optimizer_config["momentum"] = momentum
        if kind == "adam_beta":
            optimizer_config.update(beta_parameters)
        optimizer = (_OPTIMIZERS[optimizer_name](learning_rate=optimizer_config["learning_rate"])
                     if optimizer_name else plan.optimizer_class.from_config(optimizer_config))
        candidate.compile(
            optimizer=optimizer, loss=plan.loss, metrics=list(plan.metrics),
            run_eagerly=False, steps_per_execution=1, jit_compile=False,
        )
        candidate_inspection = inspect_model(candidate)
    except ModelModificationError:
        raise
    except Exception:
        raise ModelModificationError("Candidate construction or compilation failed.") from None

    if (
        candidate is original_model or not candidate.built
        or candidate_inspection.input_shape != inspection.input_shape
        or candidate_inspection.output_shape != inspection.output_shape
        or candidate_inspection.total_parameters != estimated
        or candidate_inspection.total_parameters > MAX_MODEL_PARAMETERS
        or len(candidate.layers) > MAX_LAYERS
        or any(new is old for new in candidate.layers for old in original_model.layers)
        or any(new is old for new in candidate.weights for old in original_model.weights)
        or candidate.optimizer is getattr(original_model, "optimizer", None)
        or not all(np.array_equal(before, after) for before, after in zip(
            original_weights, original_model.get_weights(), strict=True
        ))
    ):
        raise ModelModificationError("Candidate validation or original-preservation check failed.")
    if any(not np.all(np.isfinite(value)) for value in candidate.get_weights()):
        raise ModelModificationError("Candidate weights contain nonfinite values.")
    if kind == "learning_rate" and not _same_learning_rate(
        float(candidate.optimizer.learning_rate.numpy()), requested
    ):
        raise ModelModificationError("Candidate learning rate did not match the proposal.")
    if kind == "layer_width" and candidate.layers[width_index].units != width_units:
        raise ModelModificationError("Candidate layer width did not match the proposal.")
    if kind == "activation" and candidate.layers[activation_index].activation.__name__ != activation_name:
        raise ModelModificationError("Candidate activation did not match the proposal.")
    if kind == "initializer" and type(candidate.layers[initializer_index].kernel_initializer) is not type(tf.keras.initializers.get(initializer_name)):
        raise ModelModificationError("Candidate initializer did not match the proposal.")
    if kind == "l1" and not _same_learning_rate(float(candidate.layers[l1_index].kernel_regularizer.l1), l1_factor):
        raise ModelModificationError("Candidate L1 regularizer did not match the proposal.")
    if kind == "l2" and any(
        type(candidate.layers[index].kernel_regularizer) is not tf.keras.regularizers.L2
        or not _same_learning_rate(candidate.layers[index].kernel_regularizer.l2, requested)
        for index in l2_indices
    ):
        raise ModelModificationError("Candidate L2 regularizer did not match the proposal.")
    if kind == "dropout":
        actual_index = dropout_index if dropout_index is not None else insert_after + 1
        if type(candidate.layers[actual_index]) is not tf.keras.layers.Dropout or not _same_learning_rate(
            float(candidate.layers[actual_index].rate), requested
        ):
            raise ModelModificationError("Candidate Dropout did not match the proposal.")

    settings = CompilationSettings(
        optimizer=type(candidate.optimizer).__name__, loss=plan.loss, metrics=plan.metrics,
        learning_rate=float(candidate.optimizer.learning_rate.numpy()), source=plan.source,
    )
    policy = ("Switched optimizer with a fresh state and preserved loss, metrics, and learning rate."
        if kind == "optimizer" else
        "Compiled from explicit settings; independent optimizer with fresh state."
        if plan.source == "explicit_specification" else
        "Preserved supported loss, metrics, and optimizer algorithm; independent optimizer with fresh state."
    )
    return ModelModificationResult(
        model=candidate, kind=kind, parameters=dict(parameters),
        original_architecture_summary=inspection.architecture_summary,
        candidate_architecture_summary=candidate_inspection.architecture_summary,
        original_parameter_count=inspection.total_parameters,
        candidate_parameter_count=candidate_inspection.total_parameters,
        change_description=description, change_category=category,
        weight_policy=weight_policy, compilation_policy=policy,
        compilation=settings, callbacks=callbacks,
    )
