"""Local interface for the controlled real Gemini/digits demonstration.

Run with ``streamlit run app.py``. Sessions and process output live in memory;
restarting the server loses the display, but saved model artifacts remain on disk.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import json
import math
import re
import tempfile
from pathlib import Path
from uuid import uuid4

import streamlit as st
from neural_network_doctor.utils.gemini import GeminiConfigurationError, load_gemini_config

ROOT = Path(__file__).resolve().parent


@st.cache_resource
def runs() -> dict[str, dict]:
    return {}


@st.cache_resource
def run_lock() -> threading.Lock:
    return threading.Lock()


def saved_run(identifier: str) -> dict | None:
    """Read a recorded result; never invoke the graph or start a process."""
    if not re.fullmatch(r"[0-9a-f]{12,32}", identifier):
        return None
    root = (ROOT / "artifacts" / "live_doctor_runs").resolve()
    try:
        summary = (root / identifier / "run_summary.json").resolve()
        if not summary.is_relative_to(root):
            return None
        if summary.stat().st_size > 1_000_000:
            return None
        value = json.loads(summary.read_text(encoding="utf-8"))
        required_lists = ("diagnoses", "research", "proposals", "experiments", "failed_experiments", "tool_trace", "errors")
        if (not isinstance(value, dict) or value.get("run_id") != identifier
                or not isinstance(value.get("configuration"), dict)
                or not isinstance(value.get("objective"), dict)
                or not isinstance(value.get("baseline_details"), dict)
                or not isinstance(value.get("candidate_details"), dict)
                or any(not isinstance(value.get(key), list) for key in required_lists)
                or "baseline_accuracy" not in value):
            return None
        config = value["configuration"]
        metric = value["objective"].get("metric_name")
        if (metric not in ("validation_accuracy", "validation_loss")
                or any(type(config.get(key)) is not int for key in ("seed", "epochs", "batch_size"))
                or any(not isinstance(item, dict) for item in value["failed_experiments"])
                or any(not isinstance(item, dict) for item in value["candidate_details"].values())
                or (value.get("best_model") is not None and not isinstance(value["best_model"], str))):
            return None
        baseline = value.get("baseline_score")
        if baseline is not None and (type(baseline) not in (int, float) or not math.isfinite(baseline)):
            return None
        for item in value["experiments"]:
            if not isinstance(item, dict) or type(item.get("experiment_number")) is not int:
                return None
            metrics = item.get("validation_metrics")
            if not isinstance(metrics, dict):
                return None
            score = metrics.get(metric)
            if type(score) not in (int, float) or not math.isfinite(score):
                return None
        if any(type(item.get("experiment_number")) is not int for item in value["failed_experiments"]):
            return None
        completed = value.get("workflow_completed") is True
        return {"id": identifier, "running": False, "exit_code": 0 if completed else 2,
                "seed": config["seed"], "epochs": config["epochs"], "batch_size": config["batch_size"],
                "objective": value["objective"]["metric_name"], "replay": True,
                "lines": ["Recorded result loaded; no experiment or API call was started.",
                          "Result JSON: " + json.dumps(value),
                          "Final best model reference: " + str(value.get("best_model"))]}
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return None


def launch(run: dict) -> None:
    """Run the existing real workflow once, collecting bounded console events."""
    temp_dir = None
    try:
        input_args = []
        if run["model_bytes"] is not None:
            temp_dir = tempfile.TemporaryDirectory(prefix="neural-doctor-input-")
            model_path, data_path = Path(temp_dir.name) / "model.keras", Path(temp_dir.name) / "data.npz"
            model_path.write_bytes(run.pop("model_bytes"))
            data_path.write_bytes(run.pop("data_bytes"))
            input_args = ["--model-file", str(model_path), "--dataset-file", str(data_path)]
        process = subprocess.Popen(
            [sys.executable, "-u", str(ROOT / "scripts/live_doctor_4_agents.py"), "--live",
             "--seed", str(run["seed"]), "--epochs", str(run["epochs"]),
             "--batch-size", str(run["batch_size"]), "--objective", run["objective"],
             "--max-experiments", str(run["max_experiments"]), "--run-id", run["id"], *input_args],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            run["lines"].append(line.rstrip())
            if len(run["lines"]) > 1000:
                del run["lines"][:100]
        run["exit_code"] = process.wait()
    except Exception:
        run["lines"].append("Unable to launch the local workflow. Check the environment.")
        run["exit_code"] = 1
    finally:
        if temp_dir is not None:
            temp_dir.cleanup()
        run.pop("model_bytes", None)
        run.pop("data_bytes", None)
        run["running"] = False


st.set_page_config(page_title="Neural Network Doctor", layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
.block-container {max-width: 1250px; padding-top: 2rem;}
[data-testid="stMetric"] {border: 1px solid rgba(120,150,170,.25); border-radius: 10px; padding: 1rem;}
h1 {font-size: 2.1rem !important; letter-spacing: -.02em;}
[data-testid="stSidebar"] {border-right: 1px solid rgba(120,150,170,.18);}
</style>""", unsafe_allow_html=True)
page = st.sidebar.radio("Navigate", ["Investigation", "Saved investigations", "Knowledge base", "About"])
if page == "About":
    st.title("Neural Network Doctor")
    st.write("Investigate a classifier with four collaborating Gemini agents, local research retrieval and measured Keras experiments.")
    st.info("Supported models are built-in Sequential Dense/Dropout classification templates. Uploaded weights are not reused; each candidate trains from scratch.")
    st.markdown("**Workflow:** Baseline training → Diagnosis → Research + local RAG → Modification → Experiment → Evaluation → Continue or finish")
    st.caption("Agent interpretations are hypotheses. Python validates executable changes and selects the best measured model. Improvement is not guaranteed.")
    st.stop()
if page == "Knowledge base":
    from neural_network_doctor.rag.documents import expanded_documents
    st.title("Knowledge base")
    st.caption("Original local technical summaries and syntheses. Browsing makes no Gemini calls.")
    documents = expanded_documents()
    categories = sorted({item.topic for item in documents})
    category = st.selectbox("Category", ["All", *categories])
    query = st.text_input("Search titles and summaries").strip().casefold()
    matching = [item for item in documents if (category == "All" or item.topic == category)
                and (not query or query in (item.title + " " + item.text).casefold())]
    st.caption(f"{len(matching)} of {len(documents)} documents")
    for document in matching:
        with st.expander(document.title):
            st.write(document.text)
            st.caption(f"Category: {document.topic} · {document.source_type.replace('_', ' ')}")
            st.link_button(document.source_title or "View source", document.source_reference)
    st.info("Executable changes are limited to learning rate, dropout, L2, hidden-layer width and early stopping. Other topics are advisory.")
    st.stop()
if page == "Saved investigations":
    st.title("Saved investigations")
    st.caption("Read-only results; opening a run does not start training or call Gemini.")
    root = ROOT / "artifacts" / "live_doctor_runs"
    identifiers = sorted((item.name for item in root.iterdir() if item.is_dir() and re.fullmatch(r"[0-9a-f]{12,32}", item.name)), reverse=True) if root.is_dir() else []
    available = [identifier for identifier in identifiers if saved_run(identifier) is not None]
    if not available:
        st.info("No readable saved investigations are available yet.")
    else:
        selected = st.selectbox("Saved run", available)
        recovered = saved_run(selected)
        result = json.loads(next(line.removeprefix("Result JSON: ") for line in recovered["lines"] if line.startswith("Result JSON: ")))
        st.write({"Objective": result["objective"].get("metric_name"), "Completed experiments": len(result["experiments"]),
                  "Best score": result.get("best_score"), "Workflow completed": result.get("workflow_completed", False)})
        if st.button("Open investigation"):
            st.query_params["run"] = selected
            st.info("Select Investigation in the sidebar to view this saved run.")
    st.stop()
st.title("Neural Network Doctor")
st.write("Investigate a classifier with Gemini and real Keras training.")
st.caption("BASELINE  →  DIAGNOSIS  →  RESEARCH  →  MODIFICATION  →  EXPERIMENT  →  EVALUATION")
st.subheader("Configure an investigation")
input_mode = st.radio("Model and dataset", ["Digits CPU preset", "Upload supported template and data"])
model_upload = data_upload = None
if input_mode == "Digits CPU preset":
    st.caption("The preset intentionally uses a very low starting learning rate to make optimization issues observable; it is not a representative trained model.")
else:
    st.caption("Supported: built-in float32 Sequential Dense/Dropout .keras model and .npz containing numeric x and integer class-index y arrays. Custom code is not loaded. The uploaded model is a template: baseline and candidates are initialized and trained from scratch; uploaded weights are not used as the baseline.")
    model_upload = st.file_uploader("Model template (.keras)", type=["keras"])
    data_upload = st.file_uploader("Dataset with x and y (.npz)", type=["npz"])
    if model_upload and model_upload.size > 64_000_000 or data_upload and data_upload.size > 64_000_000:
        st.warning("Each upload must be no larger than 64 MB.")
max_experiments = int(st.number_input("Maximum candidate experiments", min_value=1, max_value=3, value=1))
st.caption(f"At most {max_experiments} candidate(s) and {6 * max_experiments} Gemini model invocations; the agent may stop earlier.")
objective = st.selectbox("Optimization objective", ["validation_accuracy", "validation_loss"],
                         format_func=lambda name: "Maximize validation accuracy" if name == "validation_accuracy" else "Minimize validation loss")
columns = st.columns(3)
seed = int(columns[0].number_input("Random seed", min_value=0, max_value=2**31 - 1, value=42))
epochs = int(columns[1].number_input("Epochs per training run", min_value=1, max_value=20, value=5))
batch_size = int(columns[2].number_input("Batch size", min_value=1, max_value=256, value=32))
st.info("A run uses your configured Gemini API key and local research index. Provider requests may incur charges. Live status is held in memory; completed results are saved locally for read-only replay.")
try:
    load_gemini_config()
    provider_ready = True
    st.caption("Gemini configuration is present; connectivity is checked when a run starts.")
except GeminiConfigurationError:
    provider_ready = False
    st.warning("Set GOOGLE_API_KEY in your local .env and check the Gemini settings before starting.")

run_id = st.query_params.get("run")
registry = runs()
run = registry.get(run_id) if run_id else None
if run_id and run is None:
    run = saved_run(run_id)
    if run is not None:
        registry[run_id] = run
    else:
        st.warning("This run is not in server memory and no readable saved summary was found.")

with st.expander("Open a saved result"):
    requested_id = st.text_input("Saved run ID", max_chars=32)
    if st.button("Open saved result"):
        recovered = saved_run(requested_id)
        if recovered is None:
            st.warning("No readable summary was found for that run ID.")
        else:
            registry[requested_id] = recovered
            st.query_params["run"] = requested_id
            st.rerun()

uploads_ready = input_mode == "Digits CPU preset" or bool(
    model_upload and data_upload and model_upload.size <= 64_000_000 and data_upload.size <= 64_000_000
)
running = any(item["running"] for item in registry.values())
if running:
    st.caption("A local investigation is already running; another start is disabled.")
if st.button("Start investigation", type="primary", disabled=not provider_ready or not uploads_ready or running):
    with run_lock():
        if any(item["running"] for item in registry.values()):
            st.warning("Another investigation has already started.")
        else:
            run_id = uuid4().hex
            run = {"id": run_id, "running": True, "lines": [], "exit_code": None,
                   "seed": seed, "epochs": epochs, "batch_size": batch_size, "objective": objective,
                   "max_experiments": max_experiments,
                   "model_bytes": model_upload.getvalue() if model_upload else None,
                   "data_bytes": data_upload.getvalue() if data_upload else None}
            registry[run_id] = run
            st.query_params["run"] = run_id
            threading.Thread(target=launch, args=(run,), daemon=True).start()
            st.rerun()


@st.fragment(run_every="2s")
def show_run(identifier: str) -> None:
    current = runs().get(identifier)
    if current is None:
        return
    if running and not any(item["running"] for item in runs().values()):
        st.rerun()
    st.subheader(f"Run {identifier}")
    if current.get("replay"):
        st.info("Read-only replay of a saved result. This does not resume training or call Gemini.")
    st.caption(f"Seed {current['seed']} · {current['epochs']} epochs · batch size {current['batch_size']} · {current['objective']}")
    if current["running"]:
        st.info("Investigation is running. Events appear below as they become available.")
    elif current["exit_code"] == 0:
        st.success("The workflow completed.")
    else:
        st.error("The workflow stopped before completing. See its recorded output below.")
    lines = list(current["lines"])
    if current["running"]:
        events = [line for line in lines if line.startswith("Event:")]
        st.write("Current recorded stage:", events[-1].removeprefix("Event: ") if events else "Waiting for the first event")
    result_lines = [line.removeprefix("Result JSON: ") for line in lines if line.startswith("Result JSON: ")]
    if result_lines:
        result = json.loads(result_lines[-1])
        metric = result.get("objective", {}).get("metric_name", "validation_accuracy")
        baseline = result.get("baseline_score", result["baseline_accuracy"])
        metric_label = "Validation accuracy" if metric == "validation_accuracy" else "Validation loss"
        change_label = "Change (percentage points)" if metric == "validation_accuracy" else "Change in loss"
        baseline_details = result["baseline_details"]
        cards = st.columns(3)
        cards[0].metric("Baseline " + metric_label.lower(), f"{baseline:.4f}" if baseline is not None else "Unavailable")
        best = result.get("best_score")
        cards[1].metric("Best " + metric_label.lower(), f"{best:.4f}" if isinstance(best, (int, float)) else "Unavailable")
        cards[2].metric("Completed experiments", len(result["experiments"]))
        root = (ROOT / "artifacts" / "live_doctor_runs" / identifier).resolve()
        baseline_metrics = {}
        metadata_files = list(root.glob("baseline-*/metadata.json")) if root.is_dir() else []
        if len(metadata_files) == 1:
            metadata_file = metadata_files[0].resolve()
            if metadata_file.is_relative_to(root) and metadata_file.stat().st_size <= 100_000:
                try:
                    baseline_metrics = json.loads(metadata_file.read_text()).get("validation_metrics", {})
                except (OSError, ValueError):
                    pass
        if not isinstance(baseline_metrics, dict):
            baseline_metrics = {}
        rows = [{"Model": "Baseline", "Status": "completed" if baseline is not None else "unavailable",
                 metric_label: baseline, change_label: 0.0 if baseline is not None else None,
                 "Validation accuracy": baseline_metrics.get("validation_accuracy", result.get("baseline_accuracy") if metric != "validation_accuracy" else baseline),
                 "Validation loss": baseline_metrics.get("validation_loss", baseline if metric == "validation_loss" else None),
                 "Parent": None, "Modification": None,
                 "Parameters": baseline_details.get("parameter_count"),
                 "Seconds": baseline_details.get("elapsed_seconds")}]
        scores_by_ref = {str(metadata_files[0].parent / "model.keras"): baseline} if len(metadata_files) == 1 else {}
        scores_by_ref.update({item["model_ref"]: item["validation_metrics"].get(metric)
                              for item in result["experiments"] if item.get("model_ref")})
        for experiment in result["experiments"]:
            score = experiment["validation_metrics"][metric]
            details = result["candidate_details"].get(str(experiment["experiment_number"]), {})
            parent_score = scores_by_ref.get(details.get("parent_model_ref"))
            rows.append({"Model": f"Candidate {experiment['experiment_number']}", "Status": "completed",
                         metric_label: score,
                         "Validation accuracy": experiment["validation_metrics"].get("validation_accuracy"),
                         "Validation loss": experiment["validation_metrics"].get("validation_loss"),
                         "Parent": details.get("parent_model_ref"),
                         "Modification": (details.get("modification") or {}).get("kind") if isinstance(details.get("modification"), dict) else None,
                         "Change from parent": ((score - parent_score) * (100 if metric == "validation_accuracy" else 1)) if parent_score is not None else None,
                         change_label: ((score - baseline) * (100 if metric == "validation_accuracy" else 1)) if baseline is not None else None,
                         "Parameters": details.get("parameter_count"),
                         "Seconds": details.get("elapsed_seconds")})
        for failure in result["failed_experiments"]:
            rows.append({"Model": f"Candidate {failure['experiment_number']}", "Status": "failed",
                         metric_label: None, change_label: None,
                         "Parameters": None, "Seconds": None})
        st.subheader("Measured results")
        if result.get("baseline_learning_rate") is not None:
            policy = ("Later candidates build on the best measured configuration"
                      if result.get("build_on_best", False) else
                      "Candidates start from the original baseline configuration")
            st.caption(f"Original baseline learning rate: {result['baseline_learning_rate']:.6g}. {policy} and train from scratch.")
        st.dataframe(rows, hide_index=True)
        measured_rows = [{"Model": row["Model"], metric_label: row[metric_label]} for row in rows
                         if row.get(metric_label) is not None]
        if len(measured_rows) > 1:
            st.caption(f"Recorded {metric_label.lower()} by model; {'higher' if metric == 'validation_accuracy' else 'lower'} is better.")
            st.bar_chart(measured_rows, x="Model", y=metric_label)
            running_best = None
            series = []
            for row in measured_rows:
                score = row[metric_label]
                if running_best is None or (score > running_best if metric == "validation_accuracy" else score < running_best):
                    running_best = score
                series.append({"Model": row["Model"], "Best so far": running_best})
            st.caption("Best verified objective after each completed model.")
            st.line_chart(series, x="Model", y="Best so far")
        st.caption("Candidates build on the best recorded configuration when enabled, but train independently from scratch; trained weights are not inherited.")
        if result.get("candidate_details"):
            with st.expander("Experiment lineage"):
                for number, details in result["candidate_details"].items():
                    st.write(f"Candidate {number}")
                    st.write("Recorded parent:", details.get("parent_model_ref") or "Unavailable")
                    st.write("Applied change:", details.get("modification") or "Unavailable")
                    record = next((item for item in result["experiments"] if str(item["experiment_number"]) == str(number)), None)
                    if record:
                        st.write("Measured objective:", record["validation_metrics"].get(metric, "Unavailable"))
                        if record.get("model_ref") == result.get("best_model"):
                            st.success("Selected best model")
        with st.expander("Recorded model architectures"):
            references = []
            if len(metadata_files) == 1:
                references.append(("Baseline", str(metadata_files[0].parent / "model.keras")))
            references.append(("Selected model", result.get("best_model")))
            references.extend((f"Candidate {item['experiment_number']}", item.get("model_ref")) for item in result["experiments"])
            shown = False
            for name, ref in references:
                if not ref:
                    continue
                artifact_root = (ROOT / "artifacts" / "live_doctor_runs" / identifier).resolve()
                metadata = (ROOT / ref).resolve().with_name("metadata.json")
                if metadata.is_relative_to(artifact_root) and metadata.is_file() and metadata.stat().st_size <= 100_000:
                    try:
                        architecture = json.loads(metadata.read_text()).get("architecture_summary")
                    except (OSError, ValueError):
                        architecture = None
                    if architecture:
                        st.write(name)
                        st.code(architecture.replace(" -> ", "\n    ↓\n") if isinstance(architecture, str) else json.dumps(architecture, indent=2), language=None)
                        shown = True
            if not shown:
                st.caption("Architecture metadata is unavailable for this saved run.")
        st.write(f"Stop reason: {result['stop_reason'] or 'not available'}")
        if result.get("evaluation_summary"):
            st.write("Evaluation agent:", result["evaluation_summary"])
            with st.expander("Evaluation findings and verified comparison"):
                st.json(result.get("evaluation_findings", []))
        if result.get("final_test_metrics") is not None:
            st.write("Final held-out test metrics (selected model only):", result["final_test_metrics"])
        with st.expander("AI diagnosis, research and proposals (unverified reasoning)"):
            st.caption("Agent claims may be wrong. The comparison table is based on recorded measurements.")
            for diagnosis in result["diagnoses"]:
                st.write(f"**{diagnosis.get('issue', 'Finding')}** · {diagnosis.get('certainty', 'uncertainty unavailable')}")
                st.write(diagnosis.get("evidence", "Evidence unavailable"))
            for evidence in result["research"]:
                st.write("**Research:**", evidence.get("recommendation", "Unavailable"))
                st.caption(evidence.get("source", "Source unavailable"))
            for proposal in result["proposals"]:
                st.write(f"**Proposal: {proposal.get('kind', 'unknown')}**", proposal.get("parameters", {}))
                st.write(proposal.get("rationale", "Reasoning unavailable"))
            st.json({key: result[key] for key in ("diagnoses", "research", "proposals", "failed_experiments")})
            if result.get("agent_history"):
                st.write("Agent responses by iteration")
                st.json(result["agent_history"])
            st.write("Changes actually applied")
            st.json({number: details.get("modification")
                     for number, details in result["candidate_details"].items()})
        with st.expander("Tool requests and responses"):
            st.json(result["tool_trace"])
        with st.expander("Training curves"):
            for name, details in [("Baseline", baseline_details), *(
                (f"Candidate {number}", data) for number, data in result["candidate_details"].items()
            )]:
                history = details.get("training_history") or {}
                curves = {key: history[key] for key in ("training_accuracy", "validation_accuracy")
                          if history.get(key) is not None}
                if curves:
                    st.write(f"{name} accuracy")
                    st.line_chart(curves)
                losses = {key: history[key] for key in ("training_loss", "validation_loss")
                          if history.get(key) is not None}
                if losses:
                    st.write(f"{name} loss")
                    st.line_chart(losses)
        st.download_button("Download run summary", json.dumps(result, indent=2),
                           file_name=f"doctor-{identifier}.json", mime="application/json", on_click="ignore")
        if result.get("final_report"):
            st.download_button("Download diagnostic report", result["final_report"],
                               file_name=f"doctor-report-{identifier}.txt", mime="text/plain", on_click="ignore")
    with st.expander("Run events and results", expanded=True):
        st.code("\n".join(line for line in lines if not line.startswith("Result JSON: ")) or "Starting…", language=None)
    refs = [line.split(": ", 1)[1] for line in lines if line.startswith("Final best model reference: ")]
    if refs and refs[-1] != "None":
        path = (ROOT / refs[-1]).resolve()
        artifact_root = (ROOT / "artifacts" / "live_doctor_runs" / identifier).resolve()
        if path.is_relative_to(artifact_root) and path.is_file() and path.suffix == ".keras":
            st.download_button("Download selected model", path.read_bytes(), file_name=path.name, on_click="ignore")
            metadata_path = path.with_name("metadata.json").resolve()
            if metadata_path.is_relative_to(artifact_root) and metadata_path.is_file() and metadata_path.stat().st_size <= 100_000:
                st.download_button("Download model configuration", metadata_path.read_bytes(),
                                   file_name="model-metadata.json", mime="application/json", on_click="ignore")


if run_id and run:
    show_run(run_id)
