"""Save a verified Keras artifact and bounded JSON metadata in one new run directory.

The caller owns the output root and run identifier. No path from an agent's
proposal is used. A final ``model.keras`` appears only after save and safe
reload succeed; failures remove the newly created run directory.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import stat
from pathlib import Path

import numpy as np
import tensorflow as tf

from neural_network_doctor.tools.model_inspection import ModelInspectionError, inspect_model
from neural_network_doctor.tools.model_modification import MAX_MODEL_PARAMETERS


MAX_METADATA_BYTES = 256_000
MAX_METADATA_DEPTH = 10
MAX_METADATA_ITEMS = 1_024
MAX_METADATA_STRING_CHARS = 8_192
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")
_SENSITIVE_KEY_PARTS = (
    "api_key", "apikey", "secret", "password", "credential", "private_key",
    "token",
)
_RAW_DATA_KEYS = frozenset({
    "raw_data", "training_data", "validation_data", "test_data",
    "x_train", "y_train", "x_validation", "y_validation", "x_test", "y_test",
    "features", "labels", "targets", "samples", "tensors",
})


class TrainingPersistenceError(ValueError):
    """The requested artifact could not be saved and verified safely."""


def _check_metadata(value: object, *, depth: int = 0) -> None:
    if depth > MAX_METADATA_DEPTH:
        raise TrainingPersistenceError("Metadata nesting exceeds the limit.")
    if value is None or type(value) in (bool, int):
        return
    if type(value) is float:
        if not math.isfinite(value):
            raise TrainingPersistenceError("Metadata contains a nonfinite number.")
        return
    if type(value) is str:
        if len(value) > MAX_METADATA_STRING_CHARS:
            raise TrainingPersistenceError("Metadata text exceeds the limit.")
        return
    if type(value) is list:
        if len(value) > MAX_METADATA_ITEMS:
            raise TrainingPersistenceError("Metadata list exceeds the limit.")
        for item in value:
            _check_metadata(item, depth=depth + 1)
        return
    if type(value) is dict:
        if len(value) > MAX_METADATA_ITEMS:
            raise TrainingPersistenceError("Metadata mapping exceeds the limit.")
        for key, item in value.items():
            if type(key) is not str or not key or len(key) > 128:
                raise TrainingPersistenceError("Metadata keys must be short nonempty strings.")
            normalized = re.sub(r"[^a-z0-9]+", "_", key.casefold()).strip("_")
            if normalized in _RAW_DATA_KEYS or any(
                part in normalized for part in _SENSITIVE_KEY_PARTS
            ):
                raise TrainingPersistenceError("Metadata contains a disallowed sensitive or raw-data field.")
            _check_metadata(item, depth=depth + 1)
        return
    raise TrainingPersistenceError("Metadata must contain JSON primitive values only.")


def _serialized_metadata(metadata: dict[str, object], *, model_ref: str, run_id: str) -> str:
    if type(metadata) is not dict:
        raise TrainingPersistenceError("Metadata must be a JSON mapping.")
    _check_metadata(metadata)
    if "model_ref" in metadata and metadata["model_ref"] != model_ref:
        raise TrainingPersistenceError("Metadata model_ref does not match the saved artifact.")
    if "run_id" in metadata and metadata["run_id"] != run_id:
        raise TrainingPersistenceError("Metadata run_id does not match the requested run.")
    payload = {**metadata, "model_ref": model_ref, "run_id": run_id}
    try:
        serialized = json.dumps(payload, allow_nan=False, sort_keys=True, separators=(",", ":"))
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise TrainingPersistenceError("Metadata cannot be serialized safely.") from None
    if len(serialized.encode("utf-8")) > MAX_METADATA_BYTES:
        raise TrainingPersistenceError("Metadata exceeds the size limit.")
    return serialized


def _canonical_output_path(output_dir: Path) -> Path:
    """Allow OS-owned ancestor aliases such as macOS /var, never caller links."""
    if not isinstance(output_dir, Path) or ".." in output_dir.parts:
        raise TrainingPersistenceError("Output directory must be a safe pathlib Path.")
    requested = output_dir if output_dir.is_absolute() else Path.cwd() / output_dir
    canonical = Path("/")
    components = requested.parts[1:]
    for index, component in enumerate(components):
        candidate = canonical / component
        try:
            details = candidate.lstat()
        except FileNotFoundError:
            canonical = candidate
            continue
        if stat.S_ISLNK(details.st_mode):
            if (
                index == len(components) - 1
                or candidate.parent != Path("/")
                or details.st_uid != 0
            ):
                raise TrainingPersistenceError("Output directory contains an unsafe symlink.")
            try:
                canonical = candidate.resolve(strict=True)
            except (OSError, RuntimeError):
                raise TrainingPersistenceError("Output directory contains an unsafe symlink.") from None
        else:
            canonical = candidate
    return canonical


def _open_output_dir(output_dir: Path) -> tuple[Path, int]:
    """Create/open each component without following an existing symlink."""
    path = _canonical_output_path(output_dir)
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    descriptor = os.open("/", flags)
    try:
        for component in path.parts[1:]:
            try:
                os.mkdir(component, mode=0o700, dir_fd=descriptor)
            except FileExistsError:
                pass
            child = os.open(component, flags, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        details = os.fstat(descriptor)
        if details.st_uid != os.getuid() or details.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
            raise TrainingPersistenceError("Output directory must be owned and privately writable.")
        return path, descriptor
    except Exception:
        os.close(descriptor)
        raise


def _regular_nonempty_file(path: Path) -> bool:
    try:
        details = path.lstat()
    except OSError:
        return False
    return stat.S_ISREG(details.st_mode) and details.st_size > 0


def save_training_artifact(
    model: tf.keras.Model,
    metadata: dict[str, object],
    *,
    output_dir: Path,
    run_id: str,
) -> str:
    """Save a new ``model.keras`` plus ``metadata.json`` and return its absolute path.

    The output root may already exist, but the run directory must be new. The
    original model is never trained or evaluated here. Errors contain no model
    contents, metadata values, paths, or provider credentials.
    """
    if type(run_id) is not str or _RUN_ID.fullmatch(run_id) is None:
        raise TrainingPersistenceError("Run identifier must be one safe path component.")
    if not isinstance(model, tf.keras.Model) or not model.built:
        raise TrainingPersistenceError("A built Keras model is required for persistence.")
    try:
        original = inspect_model(model)
    except (ModelInspectionError, TypeError, ValueError):
        raise TrainingPersistenceError("Model is outside the supported persistence scope.") from None
    if original.total_parameters > MAX_MODEL_PARAMETERS:
        raise TrainingPersistenceError("Model exceeds the persistence parameter limit.")

    try:
        root, root_fd = _open_output_dir(output_dir)
    except (OSError, TrainingPersistenceError):
        raise TrainingPersistenceError("Output directory is unavailable or unsafe.") from None
    try:
        run_dir = root / run_id
        model_ref = str(run_dir / "model.keras")
        serialized = _serialized_metadata(metadata, model_ref=model_ref, run_id=run_id)
        try:
            os.mkdir(run_id, mode=0o700, dir_fd=root_fd)
        except FileExistsError:
            raise TrainingPersistenceError("Run identifier already exists.") from None
        except OSError:
            raise TrainingPersistenceError("Could not create the run directory.") from None

        # This directory was created exclusively above. Only its own partial
        # files may be removed if save, reload, or finalization fails.
        pending_model = run_dir / ".model.pending.keras"
        pending_metadata = run_dir / ".metadata.pending.json"
        final_model = run_dir / "model.keras"
        final_metadata = run_dir / "metadata.json"
        try:
            model.save(pending_model)
            if not _regular_nonempty_file(pending_model):
                raise TrainingPersistenceError("Keras did not create a valid model file.")
            reloaded = tf.keras.models.load_model(
                pending_model, compile=False, safe_mode=True,
            )
            verified = inspect_model(reloaded)
            if (
                verified.total_parameters != original.total_parameters
                or verified.input_shape != original.input_shape
                or verified.output_shape != original.output_shape
            ):
                raise TrainingPersistenceError("Saved model did not pass reload verification.")
            source_weights = model.get_weights()
            loaded_weights = reloaded.get_weights()
            if len(source_weights) != len(loaded_weights) or any(
                not np.array_equal(source, loaded)
                for source, loaded in zip(source_weights, loaded_weights, strict=True)
            ):
                raise TrainingPersistenceError("Saved weights did not pass reload verification.")
            with pending_metadata.open("x", encoding="utf-8") as stream:
                stream.write(serialized)
                stream.write("\n")
            if not _regular_nonempty_file(pending_metadata):
                raise TrainingPersistenceError("Metadata file was not created.")
            # The public model path is published last. A partially staged run
            # therefore cannot be mistaken for a completed model artifact.
            os.replace(pending_metadata, final_metadata)
            os.replace(pending_model, final_model)
            if not _regular_nonempty_file(final_model) or not _regular_nonempty_file(final_metadata):
                raise TrainingPersistenceError("Saved artifact is incomplete.")
            return model_ref
        except (KeyboardInterrupt, SystemExit):
            shutil.rmtree(run_dir, ignore_errors=True)
            raise
        except Exception:
            shutil.rmtree(run_dir, ignore_errors=True)
            raise TrainingPersistenceError("Model artifact save or verification failed.") from None
    finally:
        os.close(root_fd)
