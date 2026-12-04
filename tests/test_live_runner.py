"""Offline checks for the live runner's request budget and diagnostics."""

import pytest
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from pydantic import BaseModel

import numpy as np
from sklearn.datasets import load_digits
from neural_network_doctor.tools.training_data import TrainingDataError, verify_disjoint_feature_rows

from scripts.live_doctor_4_agents import (
    InvocationMeter, MeteredClient, PRESETS, artifact_details, digits_split_indices, make_source_model,
)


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


class _Report(BaseModel):
    verdict: str


def test_structured_calls_request_raw_and_return_only_parsed(capsys) -> None:
    raw = AIMessage(content='{"verdict":"ok"}', id="raw-1",
                    usage_metadata={"input_tokens": 7, "output_tokens": 3, "total_tokens": 10})
    inner = MagicMock()
    inner.with_structured_output.return_value.invoke.return_value = {
        "raw": raw, "parsed": _Report(verdict="ok"), "parsing_error": None,
    }
    meter = InvocationMeter(2, inspect_execution=True, print_messages=True)
    client = MeteredClient(inner, meter, "evaluation")
    result = client.with_structured_output(_Report, method="json_schema").invoke(
        [SystemMessage(content="Role."), HumanMessage(content="Evidence.")]
    )
    assert result == _Report(verdict="ok")  # callers see the same type as before
    assert inner.with_structured_output.call_args.kwargs == {"method": "json_schema", "include_raw": True}
    assert meter.count == 1
    assert meter.token_usage == {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}
    kinds = [item.get("kind", item["type"]) for item in meter.messages]
    assert kinds == ["SystemMessage", "HumanMessage", "AIMessage[response]", "parsed structured output"]
    assert meter.messages[2]["usage"]["total_tokens"] == 10
    out = capsys.readouterr().out
    assert "output (raw) · AIMessage[response] · id=raw-1" in out
    assert "parsed _Report (Pydantic structured output)" in out


def test_structured_parsing_error_is_raised_after_raw_is_recorded() -> None:
    inner = MagicMock()
    inner.with_structured_output.return_value.invoke.return_value = {
        "raw": AIMessage(content="not json"), "parsed": None, "parsing_error": ValueError("bad json"),
    }
    meter = InvocationMeter(1, inspect_execution=True)
    with pytest.raises(ValueError, match="bad json"):
        MeteredClient(inner, meter, "diagnosis").with_structured_output(_Report).invoke(
            [HumanMessage(content="x")]
        )
    assert meter.failures == ["diagnosis: ValueError"]
    assert any(item.get("kind") == "AIMessage[response]" for item in meter.messages)


def test_console_distinguishes_tool_requests_responses_and_results_once(capsys) -> None:
    meter = InvocationMeter(3, print_messages=True)
    request = AIMessage(content=[], tool_calls=[{"name": "retrieve_neural_network_research", "args": {},
                                                 "id": "call-9", "type": "tool_call"}])
    result = ToolMessage(content='{"sources": []}', tool_call_id="call-9", name="retrieve_neural_network_research")
    meter.record("research", "output", request)
    meter.record("research", "input", [request, result])  # request already shown: not repeated
    out = capsys.readouterr().out
    assert out.count("AIMessage[tool-call request]") == 1
    assert "tool_call → retrieve_neural_network_research({}) call_id=call-9" in out
    assert "ToolMessage[tool result]" in out and "answers call_id=call-9" in out
    quiet = InvocationMeter(1)
    quiet.record("research", "output", request)
    assert capsys.readouterr().out == ""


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

    def structured(schema, **kwargs):
        # Mirrors LangChain's include_raw=True contract: raw AIMessage + parsed.
        def invoke(*args, **kw):
            parsed = reports[schema.__name__]
            if not kwargs.get("include_raw"):
                return parsed
            raw = AIMessage(content=json.dumps(parsed), id=f"raw-{schema.__name__}",
                            usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120})
            return {"raw": raw, "parsed": schema.model_validate(parsed), "parsing_error": None}
        return SimpleNamespace(invoke=invoke)

    client.with_structured_output.side_effect = structured

    def bind_tools(tools):
        name = tools[0].name
        return SimpleNamespace(invoke=lambda *args, **kwargs: AIMessage(content=[], tool_calls=[{
            "name": name, "args": {} if name == "retrieve_neural_network_research" else {"proposal_index": 0},
            "id": f"fixture-{name}", "type": "tool_call",
        }]))

    client.bind_tools.side_effect = bind_tools
    # The follow-up Explainer is a plain chat call on the same thread.
    client.invoke.return_value = AIMessage(content="One learning-rate candidate was measured.")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["live_doctor_4_agents.py", "--live", "--epochs", "1", "--inspect-execution",
                                     "--follow-up", "Which change was tested?", "--name", "  Offline   fixture run "])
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
    assert result["api_attempts"] == 7  # 6 investigation calls + 1 follow-up (scripted mocks).
    assert result["run_name"] == "Offline fixture run"   # whitespace normalised
    assert result["created_at"][:4].isdigit() and "T" in result["created_at"]
    assert result["api_retries"] == 0
    [follow_up] = result["follow_ups"]
    assert follow_up["answer"] == "One learning-rate candidate was measured."
    assert follow_up["checkpoints_after"] > follow_up["checkpoints_before"]
    assert "Q: Which change was tested?" in output
    # 4 structured calls (diagnosis, research, modification, evaluation) report usage.
    assert result["token_usage"] == {"input_tokens": 400, "output_tokens": 80, "total_tokens": 480}
    # Messages are printed live, classified by LangChain type and AI role.
    printed = [line for line in output.splitlines() if line.startswith("[MSG] ")]
    for kind in ("SystemMessage", "HumanMessage", "AIMessage[tool-call request]",
                 "AIMessage[response]", "ToolMessage[tool result]", "(Pydantic structured output)"):
        assert any(kind in line for line in printed), kind
    assert any("tool_call → run_verified_experiment" in line for line in output.splitlines())
    assert any("answers call_id=fixture-run_verified_experiment" in line for line in output.splitlines())
    kinds = {(item["agent"], item.get("kind")) for item in result["inspected_messages"]}
    assert ("diagnosis", "AIMessage[response]") in kinds  # raw structured-output message captured
    assert ("experiment-tool-selection", "ToolMessage[tool result]") in kinds
    assert result["checkpoint_history"]
    assert any(item["type"] == "AIMessage" for item in result["inspected_messages"])
    assert any(item["type"] == "ToolMessage" for item in result["inspected_messages"])
    assert len(result["experiments"]) == 1
    assert result["baseline_score"] is not None
    assert result["final_test_metrics"] is not None
    assert Path(result["best_model"]).is_file()
    saved = tmp_path / "artifacts" / "live_doctor_runs" / result["run_id"] / "run_summary.json"
    assert json.loads(saved.read_text(encoding="utf-8")) == result
    # Typed event log: metadata only, one llm_call per metered invocation.
    events = [json.loads(line) for line in (saved.parent / "events.jsonl").read_text().splitlines()]
    kinds = [item["kind"] for item in events]
    assert kinds[0] == "run_started" and kinds[-1] == "run_finished"
    for kind in ("stage", "llm_call", "tool_result", "follow_up"):
        assert kind in kinds, kind
    calls = [item for item in events if item["kind"] == "llm_call"]
    assert len(calls) == result["api_attempts"] and all(item["ok"] for item in calls)
    assert {item["total_tokens"] for item in calls if item["role"] == "diagnosis"} == {120}
    assert {item["response"] for item in calls if item["role"] == "diagnosis"} == {"structured output"}
    assert "content" not in (saved.parent / "events.jsonl").read_text()
    # Portable outputs: repo-relative artifact paths, no local absolute directory.
    assert str(tmp_path.resolve()) not in saved.read_text(encoding="utf-8")
    assert result["best_model"].startswith("artifacts/live_doctor_runs/")
    assert str(tmp_path.resolve()) not in output


def test_ai_previews_show_text_not_provider_signatures(capsys) -> None:
    from scripts.live_doctor_4_agents import message_text

    # Shape returned live by gemini-3.5-flash-lite: text block carrying a thought signature.
    raw = AIMessage(content=[{"type": "text", "text": '{"verdict":"ok"}', "extras": {"signature": "EqMBCqAB-opaque"}}])
    assert message_text(raw) == '{"verdict":"ok"}'
    meter = InvocationMeter(1, inspect_execution=True, print_messages=True)
    meter.record("evaluation", "output (raw)", raw)
    assert "signature" not in capsys.readouterr().out
    assert "signature" not in meter.messages[0]["content"]
    assert message_text(HumanMessage(content="plain")) == "plain"


def test_portable_paths_strip_only_the_root_prefix(tmp_path) -> None:
    from scripts.live_doctor_4_agents import portable_paths

    root = tmp_path.resolve()
    value = {"best": str(root / "artifacts" / "m.keras"), "other": "/elsewhere/x.keras",
             "nested": [f"Parent configuration: {root}/artifacts/p.keras; trained from scratch."],
             "number": 3}
    assert portable_paths(value, root) == {
        "best": "artifacts/m.keras", "other": "/elsewhere/x.keras",
        "nested": ["Parent configuration: artifacts/p.keras; trained from scratch."], "number": 3,
    }


@pytest.mark.parametrize("seconds", ["10", "9000"])
def test_runner_rejects_out_of_range_time_limits(monkeypatch, seconds) -> None:
    import scripts.live_doctor_4_agents as runner

    monkeypatch.setattr("sys.argv", ["live_doctor_4_agents.py", "--max-wall-seconds", seconds])
    with pytest.raises(SystemExit):
        runner.main()


def test_event_log_is_optional_and_never_raises(tmp_path) -> None:
    from scripts.live_doctor_4_agents import EventLog

    EventLog().write("stage", event="ignored")  # no path: no-op
    blocked = tmp_path / "missing-dir" / "events.jsonl"
    EventLog(blocked).write("stage", event="x")  # OSError is swallowed
    assert not blocked.exists()
    log = EventLog(tmp_path / "events.jsonl")
    log.write("llm_call", kind="field named like the event kind", value=object())  # never raises
    assert (tmp_path / "events.jsonl").read_text().count("llm_call") == 1


def test_run_with_an_empty_final_round_still_counts_as_complete() -> None:
    from scripts.live_doctor_4_agents import stages_produced_experiment
    from neural_network_doctor.graph.state import (
        AttemptedModification, DiagnosisFinding, DoctorState, ExperimentResult,
        ModificationProposal, ResearchEvidence,
    )
    from neural_network_doctor.utils.metrics import StandardMetrics

    proposal = ModificationProposal(kind="learning_rate", parameters={"value": 0.01},
                                    rationale="Test.", research_evidence_index=0)
    state = DoctorState(
        diagnosis_findings=[DiagnosisFinding(issue="Slow.", evidence="Loss still falling.")],
        research_evidence=[ResearchEvidence(source="kb", recommendation="For Slow.: try it.")],
        proposed_modifications=[],  # second round: the agent proposed nothing more
        attempted_modifications=[AttemptedModification(experiment_number=1, proposal=proposal, status="completed")],
        current_experiment=1,
        experiment_history=[ExperimentResult(experiment_number=1,
                                             validation_metrics=StandardMetrics(validation_accuracy=0.9))],
    )
    assert stages_produced_experiment(state) is True
    assert stages_produced_experiment(state.with_updates(attempted_modifications=[], experiment_history=[])) is False


def _offline_setup(runner, monkeypatch, tmp_path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "load_gemini_config", lambda: SimpleNamespace(model="offline-fixture"))
    monkeypatch.setattr(runner, "LocalSentenceTransformerEmbeddings", lambda: SimpleNamespace(dimension=8))
    monkeypatch.setattr(runner, "ResearchVectorStore", lambda *args, **kwargs: SimpleNamespace(count=lambda: 1))
    monkeypatch.setattr(runner, "DiagnosisRetriever", lambda store: lambda state: ())


def _events(run_dir) -> list[dict]:
    return [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]


def test_rejected_upload_records_its_reason_in_the_run_folder(tmp_path, monkeypatch, capsys) -> None:
    import tensorflow as tf
    import scripts.live_doctor_4_agents as runner

    _offline_setup(runner, monkeypatch, tmp_path)
    model = tf.keras.Sequential([tf.keras.Input((2,)), tf.keras.layers.Dense(2, activation="softmax")])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.save(tmp_path / "model.keras")
    x = np.repeat(np.arange(20, dtype="float32").reshape(10, 2), 4, axis=0)  # every row 4 times
    np.savez(tmp_path / "data.npz", x=x, y=np.tile(np.array([0, 1], dtype="int64"), 20))
    monkeypatch.setattr("sys.argv", ["live_doctor_4_agents.py", "--live", "--run-id", "aaaaaaaaaaaa",
                                     "--model-file", str(tmp_path / "model.keras"),
                                     "--dataset-file", str(tmp_path / "data.npz")])
    assert runner.main() == 2
    assert "Input error: Identical feature rows" in capsys.readouterr().out
    [stopped] = [event for event in _events(tmp_path / "artifacts/live_doctor_runs/aaaaaaaaaaaa")
                 if event["kind"] == "run_stopped"]
    assert stopped["stage"] == "input validation"
    assert "Identical feature rows" in stopped["reason"] and "numpy.unique" in stopped["reason"]


def test_setup_failure_is_recorded_before_it_propagates(tmp_path, monkeypatch) -> None:
    import scripts.live_doctor_4_agents as runner

    _offline_setup(runner, monkeypatch, tmp_path)
    monkeypatch.setattr(runner, "ResearchVectorStore", lambda *args, **kwargs: SimpleNamespace(count=lambda: 0))
    monkeypatch.setattr("sys.argv", ["live_doctor_4_agents.py", "--live", "--run-id", "bbbbbbbbbbbb"])
    with pytest.raises(RuntimeError, match="RAG collection is empty"):
        runner.main()
    [stopped] = _events(tmp_path / "artifacts/live_doctor_runs/bbbbbbbbbbbb")
    assert stopped["kind"] == "run_stopped" and stopped["stage"] == "setup"
    assert "RAG collection is empty" in stopped["reason"]
