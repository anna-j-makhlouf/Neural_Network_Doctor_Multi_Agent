"""Tests for the Task 1 project foundation."""

from __future__ import annotations

import importlib
from pathlib import Path
import subprocess


REQUIRED_DIRECTORIES = (
    "src/neural_network_doctor/agents",
    "src/neural_network_doctor/graph",
    "src/neural_network_doctor/tools",
    "src/neural_network_doctor/rag",
    "src/neural_network_doctor/utils",
    "tests",
    "scripts",
)

REQUIRED_CONFIGURATION_FILES = (
    "requirements.txt",
    "pyproject.toml",
    ".env.example",
    ".gitignore",
)

IGNORED_PATHS = (
    ".env",
    ".venv/example",
    "__pycache__/module.pyc",
    ".pytest_cache/example",
    "models/model.keras",
    "training_artifacts/run.bin",
    "experiment_outputs/trial.json",
    "chroma_db/index.bin",
)


def test_project_package_imports() -> None:
    package = importlib.import_module("neural_network_doctor")

    assert package.__version__ == "0.1.0"


def test_required_directories_exist(project_root: Path) -> None:
    missing = [
        path for path in REQUIRED_DIRECTORIES if not (project_root / path).is_dir()
    ]

    assert missing == []


def test_required_configuration_files_exist(project_root: Path) -> None:
    missing = [
        path
        for path in REQUIRED_CONFIGURATION_FILES
        if not (project_root / path).is_file()
    ]

    assert missing == []


def test_gitignore_excludes_sensitive_and_generated_files(
    project_root: Path,
) -> None:
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "--stdin"],
        cwd=project_root,
        input="\n".join(IGNORED_PATHS),
        capture_output=True,
        text=True,
        check=False,
    )

    ignored = set(result.stdout.splitlines())
    assert result.returncode == 0
    assert ignored == set(IGNORED_PATHS)

    env_example_result = subprocess.run(
        ["git", "check-ignore", "--no-index", ".env.example"],
        cwd=project_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert env_example_result.returncode == 1


def test_env_example_contains_placeholder_only(project_root: Path) -> None:
    contents = (project_root / ".env.example").read_text(encoding="utf-8")

    assert contents.splitlines() == [
        "GOOGLE_API_KEY=your_gemini_api_key_here",
        "GEMINI_MODEL=gemini-3.5-flash-lite",
        "GEMINI_TEMPERATURE=0.2",
        "GEMINI_TIMEOUT_SECONDS=30",
        "GEMINI_MAX_RETRIES=1",
        "GEMINI_REQUESTS_PER_MINUTE=10",
    ]


def test_verification_warns_safely_when_credentials_are_missing(
    monkeypatch,
    capsys,
    tmp_path: Path,
    verify_setup_module,
) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    monkeypatch.setattr(verify_setup_module, "PROJECT_ROOT", tmp_path)

    verify_setup_module.check_google_api_key()
    output = capsys.readouterr().out

    assert "WARNING GOOGLE_API_KEY is not configured" in output
    assert "your_gemini_api_key_here" not in output


def test_verification_returns_nonzero_for_essential_failure(
    monkeypatch,
    verify_setup_module,
) -> None:
    monkeypatch.setattr(verify_setup_module, "check_project_import", lambda: False)
    monkeypatch.setattr(verify_setup_module, "check_required_packages", lambda: True)
    monkeypatch.setattr(verify_setup_module, "check_expected_paths", lambda: True)
    monkeypatch.setattr(verify_setup_module, "check_google_api_key", lambda: None)

    assert verify_setup_module.main() == 1


def test_verification_returns_zero_when_essential_checks_pass(
    monkeypatch,
    verify_setup_module,
) -> None:
    monkeypatch.setattr(verify_setup_module, "check_python_version", lambda: True)
    monkeypatch.setattr(verify_setup_module, "check_project_import", lambda: True)
    monkeypatch.setattr(verify_setup_module, "check_required_packages", lambda: True)
    monkeypatch.setattr(verify_setup_module, "check_expected_paths", lambda: True)
    monkeypatch.setattr(verify_setup_module, "check_google_api_key", lambda: None)

    assert verify_setup_module.main() == 0
