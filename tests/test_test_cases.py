"""The shipped T01-T10 test cases stay valid uploads and match their manifest."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from neural_network_doctor.tools.user_inputs import load_model_template, load_numpy_dataset

CASES_DIR = Path(__file__).resolve().parents[1] / "test_cases"
MANIFEST = json.loads((CASES_DIR / "manifest.json").read_text()) if (CASES_DIR / "manifest.json").is_file() else []


def test_manifest_lists_ten_cases_with_folders() -> None:
    assert [entry["test"] for entry in MANIFEST] == sorted(path.name for path in CASES_DIR.iterdir() if path.is_dir())
    assert len(MANIFEST) == 10


@pytest.mark.parametrize("entry", MANIFEST, ids=[entry["test"] for entry in MANIFEST])
def test_case_passes_upload_checks_and_matches_manifest(entry: dict) -> None:
    case = CASES_DIR / entry["test"]
    assert json.loads((case / "test_info.json").read_text()) == entry
    model = load_model_template(case / "model.keras")
    features, labels = load_numpy_dataset(case / "dataset.npz")
    assert features.shape == (entry["samples"], entry["features"])
    assert len(np.unique(labels)) == entry["classes"]
    assert model.count_params() == entry["parameters"]
