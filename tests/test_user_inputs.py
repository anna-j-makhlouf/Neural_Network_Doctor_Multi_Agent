"""Bounded user input parsing; tests use only local synthetic data."""

from pathlib import Path
import json
import io
import zipfile

import numpy as np
import pytest
import tensorflow as tf

from neural_network_doctor.tools.user_inputs import InputError, load_model_template, load_numpy_dataset


def test_supported_model_template_and_numeric_dataset(tmp_path: Path) -> None:
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(4,)), tf.keras.layers.Dense(6, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    path = tmp_path / "model.keras"
    model.save(path)
    loaded = load_model_template(path)
    assert loaded.input_shape == model.input_shape
    assert loaded.output_shape == model.output_shape
    assert loaded.count_params() == model.count_params()
    assert loaded.get_compile_config()["loss"] == "binary_crossentropy"
    dataset = tmp_path / "data.npz"
    np.savez_compressed(dataset, x=np.ones((12, 4), dtype="float32"), y=np.arange(12) % 2)
    x, y = load_numpy_dataset(dataset)
    assert x.shape == (12, 4) and y.shape == (12,)


def test_rejects_custom_model_before_weights_are_loaded(tmp_path: Path, monkeypatch) -> None:
    called = []
    monkeypatch.setattr(tf.keras.Sequential, "load_weights", lambda *args, **kwargs: called.append(True))
    path = tmp_path / "unsafe.keras"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("config.json", json.dumps({"module": "custom", "class_name": "Sequential"}))
        archive.writestr("metadata.json", "{}")
        archive.writestr("model.weights.h5", b"not needed")
    with pytest.raises(InputError):
        load_model_template(path)
    assert not called


def test_rejects_pickle_dataset(tmp_path: Path) -> None:
    path = tmp_path / "unsafe.npz"
    np.savez(path, x=np.array([object()], dtype=object), y=np.array([0]))
    with pytest.raises(InputError):
        load_numpy_dataset(path)


def test_rejects_nested_custom_layer_before_loading_weights(tmp_path: Path, monkeypatch) -> None:
    model = tf.keras.Sequential([tf.keras.Input(shape=(4,)), tf.keras.layers.Dense(1, activation="sigmoid")])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    original, edited = tmp_path / "original.keras", tmp_path / "edited.keras"
    model.save(original)
    with zipfile.ZipFile(original) as source, zipfile.ZipFile(edited, "w") as destination:
        for name in source.namelist():
            content = source.read(name)
            if name == "config.json":
                data = json.loads(content)
                data["config"]["layers"][1]["module"] = "untrusted.module"
                content = json.dumps(data).encode()
            destination.writestr(name, content)
    called = []
    monkeypatch.setattr(tf.keras.Sequential, "load_weights", lambda *args, **kwargs: called.append(True))
    with pytest.raises(InputError):
        load_model_template(edited)
    assert not called


def test_template_never_reads_uploaded_weight_payload(tmp_path: Path, monkeypatch) -> None:
    model = tf.keras.Sequential([tf.keras.Input(shape=(4,)), tf.keras.layers.Dense(1, activation="sigmoid")])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    original, edited = tmp_path / "original.keras", tmp_path / "template.keras"
    model.save(original)
    with zipfile.ZipFile(original) as source, zipfile.ZipFile(edited, "w") as destination:
        for name in source.namelist():
            destination.writestr(name, b"unread weight payload" if name == "model.weights.h5" else source.read(name))
    monkeypatch.setattr(tf.keras.Sequential, "load_weights", lambda *args, **kwargs: pytest.fail("weights must not be read"))
    assert load_model_template(edited).output_shape == (None, 1)


def test_huge_array_header_is_rejected_before_numpy_load(tmp_path: Path, monkeypatch) -> None:
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, {
        "descr": "<f4", "fortran_order": False, "shape": (2, 1_000_000_000),
    })
    labels = io.BytesIO()
    np.save(labels, np.array([0, 1], dtype="int64"), allow_pickle=False)
    path = tmp_path / "huge.npz"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("x.npy", header.getvalue())
        archive.writestr("y.npy", labels.getvalue())
    monkeypatch.setattr(np, "load", lambda *args, **kwargs: pytest.fail("must reject before allocation"))
    with pytest.raises(InputError, match="header"):
        load_numpy_dataset(path)


