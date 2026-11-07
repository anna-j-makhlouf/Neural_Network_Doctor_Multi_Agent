"""Verify the local development setup without calling an API or training a model."""

from __future__ import annotations

import importlib
import importlib.metadata
import os
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]

REQUIRED_DISTRIBUTIONS = (
    "langgraph",
    "langchain",
    "langchain-core",
    "langchain-google-genai",
    "langchain-chroma",
    "pydantic",
    "tensorflow",
    "scikit-learn",
    "pandas",
    "numpy",
    "matplotlib",
    "python-dotenv",
    "pytest",
)

EXPECTED_DIRECTORIES = (
    "src/neural_network_doctor",
    "src/neural_network_doctor/agents",
    "src/neural_network_doctor/graph",
    "src/neural_network_doctor/tools",
    "src/neural_network_doctor/rag",
    "src/neural_network_doctor/utils",
    "tests",
    "scripts",
)

EXPECTED_FILES = (
    "requirements.txt",
    "pyproject.toml",
    ".env.example",
    ".gitignore",
)

MINIMUM_PYTHON = (3, 10)
MAXIMUM_PYTHON_EXCLUSIVE = (3, 14)


def _report(status: str, message: str) -> None:
    """Print a consistently formatted verification result."""
    print(f"{status:<7} {message}")


def check_project_import() -> bool:
    """Return whether the project package is importable."""
    try:
        package = importlib.import_module("neural_network_doctor")
    except ImportError as exc:
        _report("FAIL", f"Project package import failed: {exc}")
        return False

    version = getattr(package, "__version__", "unknown version")
    _report("PASS", f"Imported neural_network_doctor ({version})")
    return True


def check_python_version() -> bool:
    """Return whether the active interpreter is in the supported range."""
    current = sys.version_info[:2]
    if MINIMUM_PYTHON <= current < MAXIMUM_PYTHON_EXCLUSIVE:
        _report("PASS", f"Python {current[0]}.{current[1]} is supported")
        return True

    _report(
        "FAIL",
        f"Python {current[0]}.{current[1]} is unsupported; use Python 3.10-3.13",
    )
    return False


def check_required_packages() -> bool:
    """Return whether every required distribution is installed."""
    all_available = True
    for distribution in REQUIRED_DISTRIBUTIONS:
        try:
            version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            _report("FAIL", f"Required package is not installed: {distribution}")
            all_available = False
        else:
            _report("PASS", f"Found {distribution} {version}")
    return all_available


def check_expected_paths() -> bool:
    """Return whether the required project directories and files exist."""
    all_present = True

    for relative_path in EXPECTED_DIRECTORIES:
        if (PROJECT_ROOT / relative_path).is_dir():
            _report("PASS", f"Directory exists: {relative_path}")
        else:
            _report("FAIL", f"Missing directory: {relative_path}")
            all_present = False

    for relative_path in EXPECTED_FILES:
        if (PROJECT_ROOT / relative_path).is_file():
            _report("PASS", f"Configuration file exists: {relative_path}")
        else:
            _report("FAIL", f"Missing configuration file: {relative_path}")
            all_present = False

    return all_present


def check_google_api_key() -> None:
    """Report credential presence without displaying the credential value."""
    try:
        from dotenv import load_dotenv
    except ImportError:
        # The dependency check reports this as a failure. Keep this check safe too.
        _report("WARNING", "Cannot inspect .env because python-dotenv is unavailable")
        return

    load_dotenv(PROJECT_ROOT / ".env", override=False)
    key = os.getenv("GOOGLE_API_KEY", "").strip()
    if key and key != "your_gemini_api_key_here":
        _report("PASS", "GOOGLE_API_KEY is configured")
    else:
        _report(
            "WARNING",
            "GOOGLE_API_KEY is not configured; API features are unavailable",
        )


def main() -> int:
    """Run all setup checks and return a process exit code."""
    print("AI Neural Network Doctor setup verification")
    print("=" * 43)

    essential_checks = (
        check_python_version(),
        check_project_import(),
        check_required_packages(),
        check_expected_paths(),
    )
    check_google_api_key()

    if all(essential_checks):
        print("\nSetup verification passed.")
        return 0

    print("\nSetup verification failed. Resolve the FAIL items above.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
