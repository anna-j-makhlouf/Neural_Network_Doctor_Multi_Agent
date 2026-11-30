"""Train the six digits baseline configurations locally; never call Gemini."""
from __future__ import annotations

import json
import argparse
import tempfile
from pathlib import Path
from uuid import uuid4

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from neural_network_doctor.graph.state import DoctorState, OptimizationObjective
from neural_network_doctor.tools.model_training import TrainingConfig, train_baseline
from neural_network_doctor.tools.training_data import prepare_training_data
from live_doctor_4_agents import PRESETS, digits_split_indices, make_source_model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", action="append", choices=PRESETS, help="Check only named presets; repeat to select several.")
    args = parser.parse_args()
    digits = load_digits()
    features = digits.data.astype("float32") / 16.0
    labels = digits.target.astype("int64")
    development, _ = digits_split_indices(labels, 42)
    objective = OptimizationObjective(metric_name="validation_accuracy", direction="maximize")
    results = {}
    with tempfile.TemporaryDirectory(prefix="doctor-preset-check-") as temporary:
        for preset in args.preset or PRESETS:
            indices = development
            if preset == "overfit":
                indices, _ = train_test_split(indices, train_size=100, random_state=42, stratify=labels[indices])
            data = prepare_training_data(features[indices], labels[indices], seed=42, validation_fraction=0.2,
                                         dataset_ref="sklearn-digits-v1")
            config = TrainingConfig(epochs=5, batch_size=32, seed=42, dataset_ref=data.dataset_ref,
                                    validation_split_ref=data.validation_split_ref, objective=objective)
            model = make_source_model(42, preset)
            run, _ = train_baseline(model, state=DoctorState(), data=data, config=config, output_dir=Path(temporary))
            results[preset] = {"validation_accuracy": run.metrics.validation_accuracy,
                               "validation_loss": run.metrics.validation_loss,
                               "training_accuracy": run.history.training_accuracy,
                               "training_loss": run.history.training_loss,
                               "validation_accuracy_by_epoch": run.history.validation_accuracy,
                               "validation_loss_by_epoch": run.history.validation_loss}
            print(preset, "validation_accuracy", run.metrics.validation_accuracy,
                  "training_accuracy", run.history.training_accuracy[-1], flush=True)
    output = Path("artifacts/preset_checks")
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"presets-{uuid4().hex[:12]}.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump({"seed": 42, "epochs": 5, "batch_size": 32, "results": results}, handle, indent=2)
    print("Saved measured baseline histories:", path)


if __name__ == "__main__":
    main()
