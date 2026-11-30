"""Offline checks for the live runner's request budget and diagnostics."""

import pytest
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import numpy as np
from sklearn.datasets import load_digits
from neural_network_doctor.tools.training_data import TrainingDataError, verify_disjoint_feature_rows

from scripts.live_doctor_4_agents import InvocationMeter, PRESETS, artifact_details, digits_split_indices, make_source_model


def test_invocation_meter_caps_requests_and_records_only_exception_type() -> None:
    class FailingRunnable:
        def invoke(self):
            raise ConnectionError("private provider data")

    meter = InvocationMeter(1)
    with pytest.raises(ConnectionError):
        meter.invoke(FailingRunnable(), "diagnosis")
    assert meter.count == 1
    assert meter.failures == ["diagnosis: ConnectionError"]
    with pytest.raises(RuntimeError, match="budget exhausted"):
        meter.invoke(FailingRunnable(), "diagnosis")
    assert meter.count == 1
    assert "private" not in str(meter.failures)


def test_opt_in_message_capture_redacts_credentials_without_extra_calls() -> None:
    runnable = MagicMock()
    runnable.invoke.return_value = AIMessage(content="Done")
    messages = [SystemMessage(content="Use the supplied evidence."),
                HumanMessage(content="api_key=secret-token")]
    meter = InvocationMeter(1, inspect_execution=True)
    meter.invoke(runnable, "diagnosis", messages)
    assert [item["type"] for item in meter.messages] == ["SystemMessage", "HumanMessage", "AIMessage"]
    assert "secret-token" not in str(meter.messages)
    assert runnable.invoke.call_count == 1
    assert InvocationMeter(1).messages == []


def test_artifact_details_stay_within_run_directory(tmp_path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    candidate = run / "candidate"
    candidate.mkdir()
    (candidate / "metadata.json").write_text(
        '{"parameter_count": 12, "elapsed_seconds": 0.5, "private_extra": "ignored"}',
        encoding="utf-8",
    )
    details = artifact_details(str(candidate / "model.keras"), run)
    assert details["parameter_count"] == 12
    assert "private_extra" not in details
    assert artifact_details(str(tmp_path / "other" / "model.keras"), run) == {}


def test_artifact_metadata_symlink_cannot_escape_run_directory(tmp_path) -> None:
    run = tmp_path / "run"
    candidate = run / "candidate"
    candidate.mkdir(parents=True)
    external = tmp_path / "private.json"
    external.write_text('{"parameter_count": 100}', encoding="utf-8")
    (candidate / "metadata.json").symlink_to(external)
    assert artifact_details(str(candidate / "model.keras"), run) == {}


def test_digits_final_test_indices_are_disjoint_and_reproducible() -> None:
    labels = load_digits().target
    development, held_out = digits_split_indices(labels, 42)
    other_development, other_held_out = digits_split_indices(labels, 42)
    assert not set(development) & set(held_out)
    assert len(development) + len(held_out) == len(labels)
    assert np.array_equal(development, other_development)
    assert np.array_equal(held_out, other_held_out)
    assert set(labels[held_out]) == set(range(10))


def test_digits_presets_keep_classifier_shape_and_original_default() -> None:
    assert len(PRESETS) == 6
    for name in PRESETS:
        model = make_source_model(42, name)
        assert tuple(model.input_shape) == (None, 64)
        assert tuple(model.output_shape) == (None, 10)
        assert model.layers[-1].activation.__name__ == "softmax"
    default = make_source_model(42)
    assert float(default.optimizer.learning_rate.numpy()) == pytest.approx(0.00001)


def test_held_out_split_rejects_duplicate_feature_rows() -> None:
    with pytest.raises(TrainingDataError, match="held-out"):
        verify_disjoint_feature_rows(np.array([[1, 2], [3, 4]], dtype="float32"),
                                     np.array([[1, 2]], dtype="float32"))


def test_runner_offline_fixture_executes_real_training_and_heldout_test(tmp_path, monkeypatch, capsys) -> None:
    """All model responses are scripted; retrieval shape and Keras execution are real."""
    import scripts.live_doctor_4_agents as runner
    from neural_network_doctor.agents.research import ResearchSource

    source = ResearchSource(
        source_id="local", title="Local source", source_reference="https://example.org/source",
        excerpt="Learning rates can be adjusted as a controlled experiment.",
    )
    reports = {
        "DiagnosisReport": {"findings": [{"issue": "Possible optimization issue", "evidence": "A test hypothesis.", "certainty": "suspected"}], "summary": "A test hypothesis."},
        "ResearchReport": {"recommendations": [{"source_id": "local", "related_issue": "Possible optimization issue", "recommendation": "Try a learning rate.", "supporting_quote": "Learning rates can be adjusted", "supporting_rationale": "The source discusses a possible test."}], "summary": "A test is available."},
        "ModificationReport": {"proposals": [{"kind": "learning_rate", "parameters": {"value": 0.001}, "rationale": "Test the rate.", "research_evidence_index": 0}], "summary": "One candidate."},
        "EvaluationReport": {"interpretation": "no_improvement", "findings": [], "summary": "The experiment is complete.", "recommended_decision": "stop", "rationale": "The budget is exhausted."},
    }
    client = MagicMock()
    client.with_structured_output.side_effect = lambda schema, **kwargs: SimpleNamespace(
        invoke=lambda *args, **kw: reports[schema.__name__]
    )

    def bind_tools(tools):
        name = tools[0].name
        return SimpleNamespace(invoke=lambda *args, **kwargs: AIMessage(content=[], tool_calls=[{
            "name": name, "args": {} if name == "retrieve_neural_network_research" else {"proposal_index": 0},
            "id": f"fixture-{name}", "type": "tool_call",
        }]))

    client.bind_tools.side_effect = bind_tools
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["live_doctor_4_agents.py", "--live", "--epochs", "1", "--inspect-execution"])
    monkeypatch.setenv("GEMINI_MAX_RETRIES", "0")
    monkeypatch.setenv("DOCTOR_VALIDATION_DEBUG", "0")
    monkeypatch.setattr(runner, "load_gemini_config", lambda: SimpleNamespace(model="offline-fixture"))
    monkeypatch.setattr(runner, "create_gemini_client", lambda config: client)
    monkeypatch.setattr(runner, "LocalSentenceTransformerEmbeddings", lambda: SimpleNamespace(dimension=8))
    monkeypatch.setattr(runner, "ResearchVectorStore", lambda *args, **kwargs: SimpleNamespace(count=lambda: 1))
    monkeypatch.setattr(runner, "DiagnosisRetriever", lambda store: lambda state: (source,))
    assert runner.main() == 0
    output = capsys.readouterr().out
    result = json.loads(next(line.removeprefix("Result JSON: ") for line in output.splitlines() if line.startswith("Result JSON: ")))
    assert result["api_attempts"] == 6  # Invocations of scripted mocks, not API requests.
    assert result["checkpoint_history"]
    assert any(item["type"] == "AIMessage" for item in result["inspected_messages"])
    assert any(item["type"] == "ToolMessage" for item in result["inspected_messages"])
    assert len(result["experiments"]) == 1
    assert result["baseline_score"] is not None
    assert result["final_test_metrics"] is not None
    assert Path(result["best_model"]).is_file()
    saved = tmp_path / "artifacts" / "live_doctor_runs" / result["run_id"] / "run_summary.json"
    assert json.loads(saved.read_text(encoding="utf-8")) == result
