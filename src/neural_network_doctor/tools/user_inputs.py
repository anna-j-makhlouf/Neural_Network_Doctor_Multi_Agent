"""Load a deliberately narrow, bounded model template and NumPy dataset.

The Keras archive is treated as data: supported layers are rebuilt explicitly.
Uploaded weights are not read and no uploaded Keras object is deserialized.
The training engine initializes independent baseline/candidates from scratch.
"""

from __future__ import annotations

import json
import math
import zipfile
from pathlib import Path

import numpy as np
import tensorflow as tf

from neural_network_doctor.tools.model_modification import build_fresh_supported_clone
from neural_network_doctor.tools.training_data import MAX_DATA_BYTES, MAX_FEATURES, MAX_SAMPLES


class InputError(ValueError):
    """An uploaded input is outside the supported safe subset."""


MAX_UPLOAD_BYTES = 64_000_000
MAX_MODEL_CONFIG_BYTES = 1_000_000
_INITIALIZERS = {name: getattr(tf.keras.initializers, name) for name in (
    "GlorotUniform", "GlorotNormal", "HeNormal", "HeUniform", "LecunNormal",
    "LecunUniform", "Zeros", "Ones", "RandomNormal", "RandomUniform",
)}
_ACTIVATIONS = {"linear", "relu", "sigmoid", "softmax", "tanh", "elu", "selu", "softplus", "softsign"}
_OPTIMIZERS = {"Adam": tf.keras.optimizers.Adam, "SGD": tf.keras.optimizers.SGD,
               "RMSprop": tf.keras.optimizers.RMSprop, "AdamW": tf.keras.optimizers.AdamW}


def _bounded_archive(path: Path) -> zipfile.ZipFile:
    if not path.is_file() or path.stat().st_size > MAX_UPLOAD_BYTES:
        raise InputError("File is missing or exceeds the upload limit.")
    try:
        archive = zipfile.ZipFile(path)
        entries = archive.infolist()
        if (len(entries) > 32 or len({item.filename for item in entries}) != len(entries)
                or sum(item.file_size for item in entries) > MAX_DATA_BYTES
                or any(item.file_size > MAX_DATA_BYTES or item.flag_bits & 1 for item in entries)):
            archive.close()
            raise InputError("Archive exceeds the supported size or structure.")
        return archive
    except (OSError, zipfile.BadZipFile):
        raise InputError("File is not a supported archive.") from None


def _initializer(value: object) -> tf.keras.initializers.Initializer:
    if not isinstance(value, dict) or value.get("class_name") not in _INITIALIZERS:
        raise InputError("Only supported built-in initializers are allowed.")
    if value.get("module") != "keras.initializers" or value.get("registered_name") is not None:
        raise InputError("Custom initializers are not allowed.")
    config = value.get("config")
    if not isinstance(config, dict) or any(
        type(key) is not str or not (item is None or type(item) in (int, float, bool, str))
        or (type(item) is float and not math.isfinite(item))
        for key, item in config.items()
    ):
        raise InputError("Initializer configuration is unsupported.")
    return _INITIALIZERS[value["class_name"]].from_config(config)


def _is_float32_policy(value: object) -> bool:
    if isinstance(value, dict):
        return (value.get("class_name") == "DTypePolicy" and value.get("module") == "keras"
                and value.get("registered_name") is None and value.get("config") == {"name": "float32"})
    return value == "float32"


def load_model_template(path: Path) -> tf.keras.Sequential:
    """Rebuild a restricted Dense/Dropout Sequential model without custom code."""
    try:
        with _bounded_archive(path) as archive:
            if set(archive.namelist()) != {"config.json", "metadata.json", "model.weights.h5"}:
                raise InputError("Only standard .keras archives are supported.")
            if archive.getinfo("config.json").file_size > MAX_MODEL_CONFIG_BYTES:
                raise InputError("Model configuration is too large.")
            config = json.loads(archive.read("config.json"))
        if (not isinstance(config, dict) or config.get("module") != "keras"
                or config.get("class_name") != "Sequential" or config.get("registered_name") is not None):
            raise InputError("Only built-in Sequential models are supported.")
        model_config, compile_config = config["config"], config["compile_config"]
        if (model_config.get("trainable", True) is not True
                or not _is_float32_policy(model_config.get("dtype", "float32"))):
            raise InputError("Only trainable float32 models are supported for uploaded templates.")
        layers = model_config["layers"]
        if not isinstance(layers, list) or not 2 <= len(layers) <= 25:
            raise InputError("Model layer count is unsupported.")
        first = layers[0]
        shape = first["config"]["batch_shape"]
        if (first.get("class_name") != "InputLayer" or first.get("module") != "keras.layers"
                or first.get("registered_name") is not None or len(shape) != 2
                or shape[0] is not None or type(shape[1]) is not int or not 1 <= shape[1] <= MAX_FEATURES
                or first["config"].get("dtype") != "float32"
                or first["config"].get("sparse", False) or first["config"].get("ragged", False)
                or first["config"].get("optional", False)):
            raise InputError("A fixed-width built-in input layer is required.")
        model = tf.keras.Sequential([tf.keras.Input(shape=(shape[1],), dtype="float32")])
        parameter_count, width = 0, shape[1]
        for item in layers[1:]:
            if not isinstance(item, dict) or item.get("module") != "keras.layers" or item.get("registered_name") is not None:
                raise InputError("Custom layers are not supported.")
            settings = item["config"]
            if settings.get("trainable", True) is not True:
                raise InputError("Frozen layers are not supported for uploaded templates.")
            if not _is_float32_policy(settings.get("dtype", "float32")):
                raise InputError("Only float32 layers are supported.")
            if item.get("class_name") == "Dense":
                allowed = {"name", "trainable", "dtype", "units", "activation", "use_bias",
                           "kernel_initializer", "bias_initializer", "kernel_regularizer",
                           "bias_regularizer", "activity_regularizer", "kernel_constraint",
                           "bias_constraint", "quantization_config"}
                if set(settings) - allowed or settings.get("activity_regularizer") is not None:
                    raise InputError("Dense configuration contains unsupported options.")
                units, activation = settings["units"], settings["activation"]
                if type(units) is not int or not 1 <= units <= 4096 or activation not in _ACTIVATIONS:
                    raise InputError("Dense units or activation are unsupported.")
                if (settings.get("kernel_regularizer") is not None or settings.get("bias_regularizer") is not None
                        or settings.get("kernel_constraint") is not None or settings.get("bias_constraint") is not None
                        or settings.get("quantization_config") is not None):
                    raise InputError("Regularized, constrained, or quantized uploaded layers are unsupported.")
                bias = settings.get("use_bias", True)
                if type(bias) is not bool:
                    raise InputError("Dense bias setting is invalid.")
                parameter_count += width * units + (units if bias else 0)
                if parameter_count > 1_000_000:
                    raise InputError("Model has too many parameters.")
                model.add(tf.keras.layers.Dense(
                    units, activation=activation, use_bias=bias,
                    kernel_initializer=_initializer(settings["kernel_initializer"]),
                    bias_initializer=_initializer(settings["bias_initializer"]),
                ))
                width = units
            elif item.get("class_name") == "Dropout":
                if set(settings) - {"name", "trainable", "dtype", "rate", "noise_shape", "seed"}:
                    raise InputError("Dropout configuration contains unsupported options.")
                rate = settings["rate"]
                if type(rate) not in (int, float) or not math.isfinite(rate) or not 0 <= rate < 1 or settings.get("noise_shape") is not None:
                    raise InputError("Dropout settings are unsupported.")
                model.add(tf.keras.layers.Dropout(rate, seed=settings.get("seed")))
            else:
                raise InputError("Only Dense and Dropout layers are supported.")
        optimizer = compile_config["optimizer"]
        optimizer_name, optimizer_config = optimizer["class_name"], optimizer["config"]
        if (optimizer_name not in _OPTIMIZERS or optimizer.get("module") != "keras.optimizers"
                or optimizer.get("registered_name") is not None or not isinstance(optimizer_config, dict)
                or any(not (value is None or type(value) in (int, float, bool, str))
                       or (type(value) is float and not math.isfinite(value)) for value in optimizer_config.values())):
            raise InputError("Only supported fixed-configuration built-in optimizers are accepted.")
        rate = optimizer_config.get("learning_rate")
        if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
            raise InputError("Optimizer learning rate must be a finite positive number.")
        loss, metrics = compile_config["loss"], compile_config.get("metrics")
        if loss not in {"binary_crossentropy", "categorical_crossentropy", "sparse_categorical_crossentropy"} or metrics != ["accuracy"]:
            raise InputError("A supported classification loss and accuracy metric are required.")
        if (compile_config.get("loss_weights") is not None or compile_config.get("weighted_metrics") is not None
                or compile_config.get("run_eagerly", False) is not False
                or compile_config.get("steps_per_execution", 1) != 1
                or compile_config.get("jit_compile", False) is not False):
            raise InputError("Non-default compilation options are unsupported.")
        model.compile(optimizer=_OPTIMIZERS[optimizer_name].from_config(optimizer_config), loss=loss, metrics=metrics)
        build_fresh_supported_clone(model)  # Apply the existing engine's full compatibility checks.
        return model
    except InputError:
        raise
    except Exception:
        raise InputError("Model archive is malformed or outside the supported subset.") from None


def load_numpy_dataset(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load only numeric x/y arrays from a bounded NPZ; pickle is forbidden."""
    try:
        with _bounded_archive(path) as archive:
            if set(archive.namelist()) != {"x.npy", "y.npy"}:
                raise InputError("Dataset must contain exactly x and y arrays.")
            for name in ("x.npy", "y.npy"):
                with archive.open(name) as stream:
                    version = np.lib.format.read_magic(stream)
                    if version == (1, 0):
                        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                    elif version == (2, 0):
                        shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                    else:
                        raise InputError("Unsupported NumPy array format.")
                    if (not isinstance(shape, tuple) or not shape or len(shape) > 2
                            or any(type(n) is not int or n < 1 for n in shape)
                            or shape[0] > MAX_SAMPLES or (len(shape) == 2 and shape[1] > MAX_FEATURES)
                            or dtype.hasobject or dtype.itemsize * math.prod(shape) > MAX_DATA_BYTES):
                        raise InputError("Dataset array header exceeds supported limits.")
        with np.load(path, allow_pickle=False) as source:
            x, y = source["x"], source["y"]
        if (x.ndim != 2 or y.ndim != 1 or x.shape[0] != y.shape[0]
                or not 2 <= x.shape[0] <= MAX_SAMPLES or not 1 <= x.shape[1] <= MAX_FEATURES
                or x.dtype.kind not in "iuf" or y.dtype.kind not in "iu"
                or x.nbytes + y.nbytes > MAX_DATA_BYTES or not np.isfinite(x).all()
                or (np.abs(x.astype("float64")) > np.finfo("float32").max).any()
                or y.min() < 0 or y.max() >= 100
                or not np.array_equal(np.unique(y), np.arange(len(np.unique(y))))
                or len(np.unique(y)) < 2):
            raise InputError("Dataset arrays have unsupported shape, type, or values.")
        return x.astype("float32"), y.astype("int64")
    except InputError:
        raise
    except Exception:
        raise InputError("Dataset archive is malformed or unsupported.") from None
