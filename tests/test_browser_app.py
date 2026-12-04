"""The initial browser page renders without starting training or Gemini."""

from pathlib import Path
from unittest.mock import MagicMock
import json
import threading

from streamlit.testing.v1 import AppTest
import neural_network_doctor.utils.gemini as gemini


def test_initial_page_does_not_start_a_run() -> None:
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
    app.run()
    assert not app.exception
    assert app.title[0].value == "Neural Network Doctor"
    assert {button.label for button in app.button} == {"Start investigation", "Open saved result"}
    assert not app.query_params.get("run")


def test_dashboard_and_knowledge_browsing_do_not_launch_workflow(monkeypatch) -> None:
    popen = MagicMock()
    monkeypatch.setattr("subprocess.Popen", popen)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
    next(item for item in app.radio if item.label == "Navigate").set_value("Dashboard").run()
    assert not app.exception
    assert any(item.label == "Knowledge documents" for item in app.metric)
    next(item for item in app.radio if item.label == "Navigate").set_value("Knowledge base").run()
    assert not app.exception
    assert any(item.label == "Categories" and item.value == "8" for item in app.metric)
    next(item for item in app.text_input if item.label == "Search titles and summaries").set_value("underfitting").run()
    assert not app.exception
    assert any("underfitting" in item.label.lower() for item in app.expander)
    popen.assert_not_called()


def test_start_and_rerun_do_not_launch_twice(monkeypatch) -> None:
    monkeypatch.setattr(gemini, "load_gemini_config", lambda: object())
    fake_process = MagicMock()
    recorded = {
        "baseline_accuracy": 0.6, "baseline_details": {"parameter_count": 12, "elapsed_seconds": 1.0},
        "experiments": [{"experiment_number": 1, "validation_metrics": {"validation_accuracy": 0.7}}],
        "candidate_details": {"1": {"parameter_count": 12, "elapsed_seconds": 1.1,
                                      "training_history": {"training_accuracy": [0.5, 0.7], "validation_accuracy": [0.4, 0.7]}}},
        "failed_experiments": [], "diagnoses": [], "research": [], "proposals": [],
        "tool_trace": [], "stop_reason": "budget exhausted",
    }
    done = threading.Event()

    def lines():
        yield "Event: diagnosis: started\n"
        yield "Result JSON: " + json.dumps(recorded) + "\n"
        yield "Final best model reference: None\n"
        done.set()

    fake_process.stdout = lines()
    fake_process.wait.return_value = 0
    popen = MagicMock(return_value=fake_process)
    monkeypatch.setattr("subprocess.Popen", popen)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
    app.run()
    next(button for button in app.button if button.label == "Start investigation").click().run()
    assert done.wait(5)
    assert not app.exception
    assert app.query_params.get("run")
    app.run()
    assert not app.exception
    assert len(app.dataframe) == 1
    assert app.dataframe[0].value.iloc[1]["Validation accuracy"] == 0.7
    assert popen.call_count == 1


def test_distinct_browser_runs_do_not_mix_events(monkeypatch) -> None:
    monkeypatch.setattr(gemini, "load_gemini_config", lambda: object())
    processes = []
    finished = []
    for message in ("first-only", "second-only"):
        done = threading.Event()

        def lines(text=message, event=done):
            yield text + "\n"
            event.set()

        process = MagicMock()
        process.stdout = lines()
        process.wait.return_value = 1
        processes.append(process)
        finished.append(done)
    popen = MagicMock(side_effect=processes)
    monkeypatch.setattr("subprocess.Popen", popen)
    path = str(Path(__file__).resolve().parents[1] / "app.py")
    first, second = AppTest.from_file(path), AppTest.from_file(path)
    first.run()
    next(button for button in first.button if button.label == "Start investigation").click().run()
    assert finished[0].wait(5)
    second.run()
    next(button for button in second.button if button.label == "Start investigation").click().run()
    assert finished[1].wait(5)
    first.run()
    second.run()
    assert first.query_params["run"] != second.query_params["run"]
    assert "first-only" in first.code[0].value
    assert "second-only" not in first.code[0].value
    assert "second-only" in second.code[0].value
    assert "first-only" not in second.code[0].value
    assert popen.call_count == 2


def test_loss_objective_displays_loss_comparison(monkeypatch) -> None:
    monkeypatch.setattr(gemini, "load_gemini_config", lambda: object())
    result = {
        "objective": {"metric_name": "validation_loss", "direction": "minimize"},
        "baseline_accuracy": 0.6, "baseline_score": 1.2, "baseline_details": {},
        "experiments": [{"experiment_number": 1, "validation_metrics": {"validation_loss": 0.8}}],
        "candidate_details": {"1": {}}, "failed_experiments": [], "diagnoses": [],
        "research": [], "proposals": [], "tool_trace": [], "stop_reason": "budget",
    }
    done = threading.Event()

    def lines():
        yield "Result JSON: " + json.dumps(result) + "\n"
        done.set()

    process = MagicMock()
    process.stdout = lines()
    process.wait.return_value = 0
    popen = MagicMock(return_value=process)
    monkeypatch.setattr("subprocess.Popen", popen)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
    app.run()
    app.selectbox[0].select("validation_loss").run()
    next(button for button in app.button if button.label == "Start investigation").click().run()
    assert done.wait(5)
    app.run()
    assert not app.exception
    assert app.dataframe[0].value.iloc[1]["Validation loss"] == 0.8
    assert "validation_loss" in popen.call_args.args[0]


def test_saved_result_replay_does_not_start_process(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(gemini, "load_gemini_config", lambda: object())
    popen = MagicMock()
    monkeypatch.setattr("subprocess.Popen", popen)
    script = tmp_path / "app.py"
    script.write_text((Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8"), encoding="utf-8")
    run_id = "abcdef123456"
    directory = tmp_path / "artifacts" / "live_doctor_runs" / run_id
    directory.mkdir(parents=True)
    payload = {
        "run_id": run_id, "workflow_completed": True,
        "configuration": {"seed": 42, "epochs": 5, "batch_size": 32},
        "objective": {"metric_name": "validation_accuracy", "direction": "maximize"},
        "baseline_accuracy": 0.6, "baseline_score": 0.6, "baseline_details": {},
        "candidate_details": {}, "experiments": [], "failed_experiments": [],
        "diagnoses": [], "research": [], "proposals": [], "tool_trace": [],
        "errors": [], "best_model": None, "stop_reason": "fixture",
    }
    (directory / "run_summary.json").write_text(json.dumps(payload), encoding="utf-8")
    app = AppTest.from_file(str(script), default_timeout=30)
    app.query_params["run"] = run_id
    app.run()
    assert not app.exception
    assert any("Read-only replay" in info.value for info in app.info)
    assert app.dataframe[0].value.iloc[0]["Validation accuracy"] == 0.6
    assert [tab.label for tab in app.tabs] == ["Overview", "Agent insights", "Experiments & models", "Technical details"]
    next(item for item in app.radio if item.label == "Navigate").set_value("New investigation").run()
    assert not app.exception
    assert not any(title.value == "Your investigation" for title in app.title)
    popen.assert_not_called()


def test_failed_saved_run_explains_recorded_error_without_starting_work(tmp_path, monkeypatch) -> None:
    popen = MagicMock()
    monkeypatch.setattr("subprocess.Popen", popen)
    script = tmp_path / "app.py"
    script.write_text((Path(__file__).resolve().parents[1] / "app.py").read_text(), encoding="utf-8")
    run_id = "deadbeef1234"
    directory = tmp_path / "artifacts" / "live_doctor_runs" / run_id
    directory.mkdir(parents=True)
    payload = {
        "run_id": run_id, "workflow_completed": False,
        "configuration": {"seed": 42, "epochs": 5, "batch_size": 32},
        "objective": {"metric_name": "validation_accuracy", "direction": "maximize"},
        "baseline_accuracy": 0.6, "baseline_score": 0.6, "baseline_details": {},
        "candidate_details": {}, "experiments": [], "failed_experiments": [],
        "diagnoses": [], "research": [], "proposals": [], "tool_trace": [],
        "errors": ["Modification: Gemini service is temporarily unavailable."],
        "best_model": None, "stop_reason": "blocking errors are recorded",
    }
    (directory / "run_summary.json").write_text(json.dumps(payload), encoding="utf-8")
    app = AppTest.from_file(str(script), default_timeout=30)
    app.query_params["run"] = run_id
    app.run()
    assert not app.exception
    assert any("Gemini service is temporarily unavailable" in element.value for element in app.markdown)
    popen.assert_not_called()


def test_second_browser_cannot_start_while_training_is_running(monkeypatch) -> None:
    monkeypatch.setattr(gemini, "load_gemini_config", lambda: object())
    started, release = threading.Event(), threading.Event()

    def lines():
        started.set()
        yield "Training started\n"
        release.wait(10)

    process = MagicMock()
    process.stdout = lines()
    process.wait.return_value = 0
    popen = MagicMock(return_value=process)
    monkeypatch.setattr("subprocess.Popen", popen)
    path = str(Path(__file__).resolve().parents[1] / "app.py")
    first, second = AppTest.from_file(path), AppTest.from_file(path)
    try:
        first.run()
        next(button for button in first.button if button.label == "Start investigation").click().run()
        assert started.wait(5)
        second.run()
        assert next(button for button in second.button if button.label == "Start investigation").disabled
        assert popen.call_count == 1
    finally:
        release.set()


def test_follow_up_question_is_passed_to_runner_and_answer_is_shown(monkeypatch) -> None:
    monkeypatch.setattr(gemini, "load_gemini_config", lambda: object())
    recorded = {
        "baseline_accuracy": 0.6, "baseline_details": {}, "candidate_details": {},
        "experiments": [{"experiment_number": 1, "validation_metrics": {"validation_accuracy": 0.7}}],
        "failed_experiments": [], "diagnoses": [], "research": [], "proposals": [],
        "tool_trace": [], "stop_reason": "budget exhausted",
        "warnings": ["Experiment selection fell back to Python (no_tool_call): the first validated proposal (index 0) was run instead of a model-chosen one."],
        "api_attempts": 7, "api_retries": 1, "token_usage": {"total_tokens": 10828},
        "follow_ups": [{"question": "Why this change?", "answer": "It targeted the measured gap.",
                        "checkpoints_before": 11, "checkpoints_after": 14, "history_messages_sent": 1}],
    }
    done = threading.Event()

    def lines():
        yield "Result JSON: " + json.dumps(recorded) + "\n"
        done.set()

    process = MagicMock(stdout=lines())
    process.wait.return_value = 0
    popen = MagicMock(return_value=process)
    monkeypatch.setattr("subprocess.Popen", popen)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
    app.run()
    next(item for item in app.text_input if item.label == "Optional follow-up question").set_value("Why this change?").run()
    next(button for button in app.button if button.label == "Start investigation").click().run()
    assert done.wait(5)
    command = popen.call_args.args[0]
    assert command[command.index("--follow-up") + 1] == "Why this change?"
    app.run()
    assert not app.exception
    shown = " ".join(str(element.value) for element in [*app.markdown, *app.caption])
    assert "Follow-up (same checkpointed thread)" in shown
    assert "Why this change?" in shown and "Checkpoints 11 → 14" in shown
    assert "fell back to Python (no_tool_call)" in shown
    assert "Gemini calls: 7" in shown and "tokens: 10828" in shown
    assert any("It targeted the measured gap." in str(element.value) for element in app.get("markdown") + app.get("text"))


def test_replay_resolves_repo_relative_artifact_refs(tmp_path, monkeypatch) -> None:
    """Newer runners write repo-relative paths; the app resolves them against its root."""
    monkeypatch.setattr("subprocess.Popen", MagicMock())
    script = tmp_path / "app.py"
    script.write_text((Path(__file__).resolve().parents[1] / "app.py").read_text(), encoding="utf-8")
    run_id = "0123456789ab"
    run_dir = tmp_path / "artifacts" / "live_doctor_runs" / run_id
    baseline_dir, candidate_dir = run_dir / "baseline-aaaaaaaaaaaa", run_dir / "experiment-001-bbbbbbbbbbbb"
    for directory, accuracy in ((baseline_dir, 0.6), (candidate_dir, 0.8)):
        directory.mkdir(parents=True)
        (directory / "model.keras").write_bytes(b"model bytes")
        (directory / "metadata.json").write_text(json.dumps({
            "validation_metrics": {"validation_accuracy": accuracy},
            "architecture_summary": "Layer index 0: hidden Dense(8, relu, 72) -> Layer index 1: output Dense(2, softmax, 18)",
        }), encoding="utf-8")
    relative = f"artifacts/live_doctor_runs/{run_id}/experiment-001-bbbbbbbbbbbb/model.keras"
    payload = {
        "run_id": run_id, "workflow_completed": True,
        "configuration": {"seed": 42, "epochs": 5, "batch_size": 32},
        "objective": {"metric_name": "validation_accuracy", "direction": "maximize"},
        "baseline_accuracy": 0.6, "baseline_score": 0.6, "baseline_details": {},
        "candidate_details": {"1": {"parent_model_ref": f"artifacts/live_doctor_runs/{run_id}/baseline-aaaaaaaaaaaa/model.keras"}},
        "experiments": [{"experiment_number": 1, "model_ref": relative,
                         "validation_metrics": {"validation_accuracy": 0.8}}],
        "failed_experiments": [], "diagnoses": [], "research": [], "proposals": [], "tool_trace": [],
        "errors": [], "best_model": relative, "best_score": 0.8, "stop_reason": "budget exhausted",
    }
    (run_dir / "run_summary.json").write_text(json.dumps(payload), encoding="utf-8")
    app = AppTest.from_file(str(script), default_timeout=30)
    app.query_params["run"] = run_id
    app.run()
    assert not app.exception
    table = app.dataframe[0].value
    candidate = table[table["Model"] == "Candidate 1"].iloc[0]
    assert candidate["Parent"] == "Baseline"            # relative parent ref matched the baseline artifact
    assert "Download selected model" in [button.label for button in app.download_button]


def test_cancel_terminates_only_the_running_process(monkeypatch) -> None:
    monkeypatch.setattr(gemini, "load_gemini_config", lambda: object())
    stopped = threading.Event()

    class FakeProcess:
        def __init__(self):
            self.terminate_calls = 0
            self.stdout = self._lines()

        def _lines(self):
            yield "Event: diagnosis: started\n"
            stopped.wait(10)  # blocks like a real runner until terminated

        def poll(self):
            return -15 if stopped.is_set() else None

        def terminate(self):
            self.terminate_calls += 1
            stopped.set()

        def wait(self):
            return -15

    process = FakeProcess()
    monkeypatch.setattr("subprocess.Popen", MagicMock(return_value=process))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
    app.run()
    next(button for button in app.button if button.label == "Start investigation").click().run()
    app.run()
    cancel_button = next(button for button in app.button if button.label == "Cancel investigation")
    cancel_button.click().run()
    assert process.terminate_calls == 1
    for _ in range(50):  # let the launch thread observe the closed stream
        app.run()
        if any("cancelled" in str(item.value) for item in app.warning):
            break
    assert not app.exception
    assert any("was cancelled" in str(item.value) for item in app.warning)


def test_crashed_runner_shows_redacted_error_tail(monkeypatch) -> None:
    monkeypatch.setattr(gemini, "load_gemini_config", lambda: object())
    done = threading.Event()

    def fake_popen(command, **kwargs):
        kwargs["stderr"].write("Traceback (most recent call last):\n"
                               "RuntimeError: Expanded RAG collection is empty.\n"
                               "api_key=AIzaSyA0123456789abcdefghijklmnopqrstu\n")
        kwargs["stderr"].flush()

        def lines():
            yield "Event: baseline: started\n"
            done.set()

        process = MagicMock(stdout=lines())
        process.wait.return_value = 1
        return process

    monkeypatch.setattr("subprocess.Popen", fake_popen)
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30)
    app.run()
    next(button for button in app.button if button.label == "Start investigation").click().run()
    assert done.wait(5)
    for _ in range(50):
        app.run()
        logged = " ".join(str(item.value) for item in app.code)
        if "Runner error output" in logged:
            break
    assert "Expanded RAG collection is empty" in logged
    assert "AIzaSy" not in logged and "[REDACTED]" in logged


def test_saved_investigations_can_be_deleted_only_after_confirmation(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(gemini, "load_gemini_config", lambda: object())
    script = tmp_path / "app.py"
    script.write_text((Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8"), encoding="utf-8")
    root = tmp_path / "artifacts" / "live_doctor_runs"
    for run_id, name in (("aaaaaaaaaaaa", "Keep me"), ("bbbbbbbbbbbb", "Delete me")):
        directory = root / run_id
        directory.mkdir(parents=True)
        (directory / "run_summary.json").write_text(json.dumps({
            "run_id": run_id, "run_name": name, "workflow_completed": True,
            "configuration": {"seed": 42, "epochs": 5, "batch_size": 32},
            "objective": {"metric_name": "validation_accuracy", "direction": "maximize"},
            "baseline_accuracy": 0.6, "baseline_score": 0.6, "baseline_details": {},
            "candidate_details": {}, "experiments": [], "failed_experiments": [],
            "diagnoses": [], "research": [], "proposals": [], "tool_trace": [],
            "errors": [], "best_model": None, "stop_reason": "fixture",
        }), encoding="utf-8")
    (root / "cccccccccccc").mkdir()                       # rejected upload: no summary
    outside = tmp_path / "artifacts" / "keep.txt"
    outside.write_text("not a run")
    app = AppTest.from_file(str(script), default_timeout=30)
    app.run()
    next(item for item in app.radio if item.label == "Navigate").set_value("Saved investigations").run()
    picker = next(item for item in app.multiselect if item.label == "Investigations to delete")
    picker.set_value(["bbbbbbbbbbbb"]).run()
    delete = next(button for button in app.button if button.label == "Delete selected")
    assert delete.disabled                                 # nothing happens without confirmation
    next(box for box in app.checkbox if box.label.startswith("Also remove 1 folder")).check().run()
    next(box for box in app.checkbox if box.label.startswith("Yes, permanently delete 2")).check().run()
    next(button for button in app.button if button.label == "Delete selected").click().run()
    assert not app.exception
    assert (root / "aaaaaaaaaaaa").is_dir() and outside.is_file()
    assert not (root / "bbbbbbbbbbbb").exists() and not (root / "cccccccccccc").exists()
    assert any("Deleted 2 item(s)." in item.value for item in app.success)
