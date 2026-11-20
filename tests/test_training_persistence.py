"""Real but tiny offline tests for safe Keras artifact persistence."""

from __future__ import annotations

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from neural_network_doctor.tools.training_persistence import (
    TrainingPersistenceError, save_training_artifact,
)


@pytest.fixture
def model() -> tf.keras.Sequential:
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(3,)),
        tf.keras.layers.Dense(4, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return model


def _metadata() -> dict[str, object]:
    return {
        "dataset_ref": "synthetic_fixture",
        "validation_split_ref": "fixed_validation",
        "objective": {"metric_name": "validation_accuracy", "direction": "maximize"},
        "random_seed": 17,
        "maximum_epochs": 3,
        "actual_epochs": 2,
        "batch_size": 8,
        "initialization": "from_scratch",
        "modification_kind": "dropout",
        "modification_parameters": {"rate": 0.25},
        "compilation": {"optimizer": "Adam", "loss": "binary_crossentropy"},
        "parameter_count": 21,
        "validation_metrics": {"validation_accuracy": 0.75, "validation_loss": 0.6},
        "training_history": {"loss": [0.8, 0.7], "val_loss": [0.9, 0.6]},
        "tensorflow_version": tf.__version__,
        "keras_version": tf.keras.__version__,
    }


def test_save_creates_real_reloadable_model_and_metadata(
    tmp_path: Path, model: tf.keras.Sequential,
) -> None:
    metadata = _metadata()
    before = json.dumps(metadata, sort_keys=True)
    model_ref = save_training_artifact(
        model, metadata, output_dir=tmp_path / "artifacts", run_id="experiment-001",
    )

    model_path = Path(model_ref)
    assert model_path.is_absolute()
    assert model_path == tmp_path / "artifacts" / "experiment-001" / "model.keras"
    assert model_path.is_file() and model_path.stat().st_size > 0
    metadata_path = model_path.with_name("metadata.json")
    assert metadata_path.is_file()
    saved = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert saved == {**metadata, "model_ref": model_ref, "run_id": "experiment-001"}
    assert json.dumps(metadata, sort_keys=True) == before
    loaded = tf.keras.models.load_model(model_path, compile=False, safe_mode=True)
    assert loaded.count_params() == model.count_params()
    assert loaded.input_shape == model.input_shape
    assert loaded.output_shape == model.output_shape
    for saved_weight, current_weight in zip(loaded.weights, model.weights, strict=True):
        np.testing.assert_array_equal(saved_weight.numpy(), current_weight.numpy())
    assert sorted(path.name for path in model_path.parent.iterdir()) == [
        "metadata.json", "model.keras",
    ]


def test_existing_run_is_not_overwritten(tmp_path: Path, model: tf.keras.Sequential) -> None:
    output = tmp_path / "artifacts"
    model_ref = save_training_artifact(model, _metadata(), output_dir=output, run_id="baseline")
    model_path = Path(model_ref)
    original_model = model_path.read_bytes()
    original_metadata = model_path.with_name("metadata.json").read_bytes()

    with pytest.raises(TrainingPersistenceError, match="already exists"):
        save_training_artifact(model, _metadata(), output_dir=output, run_id="baseline")
    assert model_path.read_bytes() == original_model
    assert model_path.with_name("metadata.json").read_bytes() == original_metadata


@pytest.mark.parametrize("run_id", [
    "", ".", "..", "../outside", "a/b", "a\\b", "/absolute", "contains space",
])
def test_run_id_cannot_escape_output_directory(
    tmp_path: Path, model: tf.keras.Sequential, run_id: str,
) -> None:
    output = tmp_path / "artifacts"
    with pytest.raises(TrainingPersistenceError, match="Run identifier"):
        save_training_artifact(model, _metadata(), output_dir=output, run_id=run_id)
    assert not output.exists()


@pytest.mark.parametrize("metadata", [
    {"api_key": "do-not-save"},
    {"nested": {"access_token": "do-not-save"}},
    {"raw_data": [1, 2, 3]},
    {"x_train": [[0.1, 0.2]]},
    {"validation_metrics": {"validation_loss": math.nan}},
    {"training_history": np.array([0.1, 0.2])},
    {"training_history": [0.1] * 1_025},
])
def test_nonprimitive_sensitive_or_raw_metadata_is_rejected(
    tmp_path: Path, model: tf.keras.Sequential, metadata: dict[str, object],
) -> None:
    output = tmp_path / "artifacts"
    with pytest.raises(TrainingPersistenceError):
        save_training_artifact(model, metadata, output_dir=output, run_id="run-1")
    assert not (output / "run-1").exists()


def test_conflicting_model_reference_is_rejected(
    tmp_path: Path, model: tf.keras.Sequential,
) -> None:
    output = tmp_path / "artifacts"
    with pytest.raises(TrainingPersistenceError, match="model_ref"):
        save_training_artifact(
            model, {**_metadata(), "model_ref": "/another/run/model.keras"},
            output_dir=output, run_id="run-1",
        )
    assert not (output / "run-1").exists()


def test_output_directory_symlink_is_rejected(
    tmp_path: Path, model: tf.keras.Sequential,
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    link = tmp_path / "linked_artifacts"
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(TrainingPersistenceError, match="unsafe"):
        save_training_artifact(model, _metadata(), output_dir=link, run_id="run-1")
    assert list(outside.iterdir()) == []


def test_system_temp_directory_alias_can_be_used(model: tf.keras.Sequential) -> None:
    # macOS commonly reports temporary paths under root-owned /var -> /private/var.
    with tempfile.TemporaryDirectory() as temporary:
        output = Path(temporary) / "artifacts"
        model_ref = save_training_artifact(
            model, _metadata(), output_dir=output, run_id="run-1",
        )
        assert Path(model_ref).is_file()
        assert Path(model_ref) == output.resolve() / "run-1" / "model.keras"


def test_ancestor_symlink_is_rejected(tmp_path: Path, model: tf.keras.Sequential) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    link = tmp_path / "linked_parent"
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(TrainingPersistenceError, match="unsafe"):
        save_training_artifact(
            model, _metadata(), output_dir=link / "artifacts", run_id="run-1",
        )
    assert list(outside.iterdir()) == []


def test_existing_run_symlink_is_not_followed(
    tmp_path: Path, model: tf.keras.Sequential,
) -> None:
    output = tmp_path / "artifacts"
    output.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (output / "run-1").symlink_to(outside, target_is_directory=True)
    with pytest.raises(TrainingPersistenceError, match="already exists"):
        save_training_artifact(model, _metadata(), output_dir=output, run_id="run-1")
    assert list(outside.iterdir()) == []


def test_failed_model_save_removes_only_its_new_run(
    tmp_path: Path, model: tf.keras.Sequential, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "artifacts"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")

    def fail_after_partial_write(path: Path) -> None:
        path.write_bytes(b"partial")
        raise RuntimeError("private provider detail")

    monkeypatch.setattr(model, "save", fail_after_partial_write)
    with pytest.raises(TrainingPersistenceError) as caught:
        save_training_artifact(model, _metadata(), output_dir=output, run_id="run-1")
    assert "private provider detail" not in str(caught.value)
    assert not (output / "run-1").exists()
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_failed_safe_reload_removes_staged_artifact(
    tmp_path: Path, model: tf.keras.Sequential, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_reload(*args: object, **kwargs: object) -> None:
        assert kwargs == {"compile": False, "safe_mode": True}
        raise RuntimeError("private provider detail")

    monkeypatch.setattr(tf.keras.models, "load_model", fail_reload)
    output = tmp_path / "artifacts"
    with pytest.raises(TrainingPersistenceError) as caught:
        save_training_artifact(model, _metadata(), output_dir=output, run_id="run-1")
    assert "private provider detail" not in str(caught.value)
    assert not (output / "run-1").exists()


def test_reload_with_wrong_weights_is_rejected(
    tmp_path: Path, model: tf.keras.Sequential, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_load = tf.keras.models.load_model

    def altered_reload(*args: object, **kwargs: object) -> tf.keras.Model:
        loaded = original_load(*args, **kwargs)
        loaded.weights[0].assign_add(tf.ones_like(loaded.weights[0]))
        return loaded

    monkeypatch.setattr(tf.keras.models, "load_model", altered_reload)
    output = tmp_path / "artifacts"
    with pytest.raises(TrainingPersistenceError):
        save_training_artifact(model, _metadata(), output_dir=output, run_id="run-1")
    assert not (output / "run-1").exists()


def test_keyboard_interrupt_cleans_new_run_and_propagates(
    tmp_path: Path, model: tf.keras.Sequential, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "artifacts"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")

    def interrupted_save(path: Path) -> None:
        path.write_bytes(b"partial")
        raise KeyboardInterrupt

    monkeypatch.setattr(model, "save", interrupted_save)
    with pytest.raises(KeyboardInterrupt):
        save_training_artifact(model, _metadata(), output_dir=output, run_id="run-1")
    assert not (output / "run-1").exists()
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_saving_does_not_train_or_evaluate(
    tmp_path: Path, model: tf.keras.Sequential, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("Training and evaluation are separate from persistence")

    for method in ("fit", "evaluate", "predict"):
        monkeypatch.setattr(model, method, forbidden)
    model_ref = save_training_artifact(
        model, _metadata(), output_dir=tmp_path / "artifacts", run_id="run-1",
    )
    assert Path(model_ref).is_file()
