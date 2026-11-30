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
