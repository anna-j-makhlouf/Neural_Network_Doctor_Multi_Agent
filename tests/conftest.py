"""Shared pytest fixtures for project setup tests."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Return the repository root."""
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def verify_setup_module(project_root: Path) -> ModuleType:
    """Load the setup verifier without turning scripts into a package."""
    script_path = project_root / "scripts" / "verify_setup.py"
    spec = importlib.util.spec_from_file_location("verify_setup", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load setup verifier from {script_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
