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
from neural_network_doctor.ui_visuals import architecture_dot, architecture_layers, lineage_dot, workflow_dot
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


ARTIFACT_PREFIX = "artifacts/live_doctor_runs/"


def absolute_refs(value: object) -> object:
    """Resolve repo-relative artifact references written by newer runners.

    Older summaries already contain absolute paths and pass through unchanged;
    only whole values that are artifact paths are rewritten, never prose.
    """
    if isinstance(value, str):
        return str((ROOT / value).resolve()) if value.startswith(ARTIFACT_PREFIX) else value
    if isinstance(value, dict):
        return {key: absolute_refs(item) for key, item in value.items()}
    if isinstance(value, list):
        return [absolute_refs(item) for item in value]
    return value


ERROR_TAIL_LINES = 15


def error_tail(stream) -> list[str]:
    """Last lines of the runner's stderr, with credential patterns redacted."""
    from neural_network_doctor.graph.message_inspection import _preview

    try:
        stream.seek(0)
        text = stream.read()[-20_000:]
    except (OSError, ValueError):
        return []
    lines = [line for line in text.splitlines() if line.strip()][-ERROR_TAIL_LINES:]
    if not lines:
        return []
    return ["Runner error output (last lines):", *(_preview(line, 400)[0] for line in lines)]


def launch(run: dict) -> None:
    """Run the existing real workflow once, collecting bounded console events."""
    temp_dir = None
    error_log = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
    try:
        input_args = []
        if run.get("inspect_execution"):
            input_args.append("--inspect-execution")
        if run.get("follow_up"):
            input_args.extend(["--follow-up", run["follow_up"]])
        if run.get("preset"):
            input_args.extend(["--preset", run["preset"]])
        if run["model_bytes"] is not None:
            temp_dir = tempfile.TemporaryDirectory(prefix="neural-doctor-input-")
            model_path, data_path = Path(temp_dir.name) / "model.keras", Path(temp_dir.name) / "data.npz"
            model_path.write_bytes(run.pop("model_bytes"))
            data_path.write_bytes(run.pop("data_bytes"))
            input_args.extend(["--model-file", str(model_path), "--dataset-file", str(data_path)])
        process = subprocess.Popen(
            [sys.executable, "-u", str(ROOT / "scripts/live_doctor_4_agents.py"), "--live",
             "--seed", str(run["seed"]), "--epochs", str(run["epochs"]),
             "--batch-size", str(run["batch_size"]), "--objective", run["objective"],
             "--max-experiments", str(run["max_experiments"]), "--run-id", run["id"], *input_args],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=error_log,
            text=True, bufsize=1,
        )
        run["process"] = process  # lets the Cancel button terminate this run only
        assert process.stdout is not None
        for line in process.stdout:
            run["lines"].append(line.rstrip())
            if len(run["lines"]) > 1000:
                del run["lines"][:100]
        run["exit_code"] = process.wait()
        if run["exit_code"] not in (0, 2) and not run.get("cancelled"):
            # 2 = completed with an incomplete investigation (already explained
            # in stdout); anything else is a crash worth showing.
            run["lines"].extend(error_tail(error_log))
    except Exception:
        run["lines"].append("Unable to launch the local workflow. Check the environment.")
        run["exit_code"] = 1
    finally:
        error_log.close()
        if temp_dir is not None:
            temp_dir.cleanup()
        run.pop("model_bytes", None)
        run.pop("data_bytes", None)
        run.pop("process", None)
        run["running"] = False


def cancel(run: dict) -> None:
    """Terminate this run's runner process; saved artifacts stay on disk."""
    process = run.get("process")
    if process is not None and process.poll() is None:
        run["cancelled"] = True
        run["lines"].append("Investigation cancelled by the user.")
        process.terminate()


st.set_page_config(page_title="Neural Network Doctor", layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
.block-container {max-width: 1320px; padding-top: 2.8rem; padding-bottom: 5rem;}
h1 {font-size: 2.35rem !important; letter-spacing: -.035em; line-height: 1.16;}
h2, h3 {letter-spacing: -.02em;}
[data-testid="stSidebar"] {border-right: 1px solid #dce6eb;}
[data-testid="stMetric"] {background: #fff; border: 1px solid #dce7eb; border-radius: 14px; padding: 1.15rem 1.25rem; min-height: 115px;}
[data-testid="stMetricLabel"] {color: #526a78;}
[data-testid="stVerticalBlockBorderWrapper"] > div {background: #fff; border-color: #dce7eb; border-radius: 14px;}
[data-testid="stTabs"] [role="tablist"] {gap: 1.25rem; border-bottom: 1px solid #dce6eb; margin: 1.5rem 0;}
[data-testid="stTabs"] [role="tab"] {padding: .7rem .2rem;}
[data-testid="stExpander"] {border-color: #dce7eb; border-radius: 12px;}
.doctor-kicker {color:#147e91; font-size:.75rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; margin-bottom:.55rem;}
.doctor-intro {max-width: 680px; color:#526a78; font-size:1.05rem; line-height:1.65; margin-bottom:1rem;}
.doctor-brand {font-weight:750; color:#163b4b; font-size:1.05rem; letter-spacing:-.02em; padding:.8rem 0 .2rem;}
.doctor-brand small {display:block; color:#6a818d; font-weight:500; font-size:.72rem; letter-spacing:.06em; text-transform:uppercase; margin-top:.2rem;}
</style>""", unsafe_allow_html=True)
def navigate(destination: str, run_id: str | None = None) -> None:
    st.session_state.navigation = destination
    if run_id:
        st.query_params["run"] = run_id


if st.session_state.pop("show_results_after_start", False):
    st.session_state.navigation = "Investigation results"
if "navigation" not in st.session_state and st.query_params.get("run"):
    st.session_state.navigation = "Investigation results"
st.sidebar.markdown('<div class="doctor-brand">Neural Network Doctor<small>Investigation workspace</small></div>', unsafe_allow_html=True)
st.sidebar.divider()
page = st.sidebar.radio("Navigate", ["New investigation", "Investigation results", "Saved investigations", "Knowledge base", "Dashboard"], key="navigation")
if page == "Dashboard":
    st.markdown('<div class="doctor-kicker">Your workspace</div>', unsafe_allow_html=True)
    st.title("Neural Network Doctor")
    st.markdown('<div class="doctor-intro">A clearer way to investigate model behavior, explore ideas, and see what the measurements actually say.</div>', unsafe_allow_html=True)
    from neural_network_doctor.rag.documents import expanded_documents
    documents = expanded_documents()
    root = ROOT / "artifacts" / "live_doctor_runs"
    saved = [p for p in root.iterdir() if p.is_dir() and saved_run(p.name)] if root.is_dir() else []
    cards = st.columns(3)
    cards[0].metric("AI agents", 4)
    cards[1].metric("Knowledge documents", len(documents))
    cards[2].metric("Saved investigations", len(saved))
    st.divider()
    st.subheader("How an investigation works")
    st.caption("Each agent contributes a different perspective; Python runs the experiments and records the measurements.")
    left, right = st.columns(2, gap="large")
    with left.container(border=True):
        st.markdown("#### 01 · Diagnosis")
        st.write("Reviews the model and training measurements for possible issues.")
    with right.container(border=True):
        st.markdown("#### 02 · Research")
        st.write("Finds relevant technical guidance in the local knowledge base.")
    left, right = st.columns(2, gap="large")
    with left.container(border=True):
        st.markdown("#### 03 · Modification")
        st.write("Proposes a supported change to test as an experiment.")
    with right.container(border=True):
        st.markdown("#### 04 · Evaluation")
        st.write("Interprets the measured result and recommends whether to continue.")
    st.info("Supported models use built-in Sequential Dense/Dropout classification templates. Uploaded weights are not reused; each candidate trains from scratch.")
    with st.expander("Supported experiment types"):
        st.write("Learning rate, optimizer, norm clipping, SGD momentum, Adam betas, dropout, L1 and L2, hidden-layer width, activation, initializer and early stopping.")
    st.button("Start a new investigation", type="primary", on_click=navigate, args=("New investigation",))
    st.caption("Agent interpretations are hypotheses. Python validates executable changes and selects the best measured model. Improvement is not guaranteed.")
    st.stop()
if page == "Knowledge base":
    from neural_network_doctor.rag.documents import expanded_documents
    st.title("Knowledge base")
    st.caption("Original local technical summaries and syntheses. Browsing makes no Gemini calls.")
    documents = expanded_documents()
    legacy_categories = {"dropout": "regularization", "l2": "regularization", "early_stopping": "regularization",
                         "learning_rate": "optimization", "layer_width": "architecture"}
    category_for = lambda item: legacy_categories.get(item.topic, item.topic)
    categories = sorted({category_for(item) for item in documents})
    cards = st.columns(2)
    cards[0].metric("Documents", len(documents))
    cards[1].metric("Categories", len(categories))
    with st.expander("Category distribution"):
        st.bar_chart({category: sum(category_for(item) == category for item in documents) for category in categories})
    st.subheader("Semantic search")
    st.caption("Searches the existing local index. No Gemini calls, training, or reindexing.")
    semantic_query = st.text_input("Describe a training issue")
    if st.button("Search local index"):
        if not semantic_query.strip():
            st.info("Enter a question to search the local knowledge index.")
        else:
            try:
                import chromadb
                from neural_network_doctor.rag.embeddings import DEFAULT_EMBEDDING_MODEL, LocalSentenceTransformerEmbeddings
                from neural_network_doctor.rag.store import DEFAULT_STORE, ResearchVectorStore
                if not (DEFAULT_STORE / "chroma.sqlite3").is_file():
                    raise ValueError("index unavailable")
                client = chromadb.PersistentClient(path=str(DEFAULT_STORE))
                client.get_collection("doctor_research_expanded")
                embeddings = LocalSentenceTransformerEmbeddings()
                store = ResearchVectorStore(embeddings, model_id=DEFAULT_EMBEDDING_MODEL,
                                            dimension=embeddings.dimension, collection_name="doctor_research_expanded")
                sources = store.search(semantic_query)
                if not sources:
                    st.info("No matching passage met the existing retrieval settings.")
                for source in sources:
                    st.markdown(f"**{source.title}**")
                    st.write(source.excerpt)
                    st.link_button("Source: " + source.source_id, source.source_reference)
            except Exception:
                st.warning("The existing local index or embedding model is unavailable. Build the index using the README instructions.")
    st.divider()
    st.subheader("Browse the library")
    category = st.selectbox("Category", ["All", *categories])
    query = st.text_input("Search titles and summaries").strip().casefold()
    matching = [item for item in documents if (category == "All" or category_for(item) == category)
                and (not query or query in (item.title + " " + item.text).casefold())]
    st.caption(f"{len(matching)} of {len(documents)} documents")
    for document in matching:
        with st.expander(document.title):
            st.write(document.text)
            st.caption(f"Category: {category_for(document)} · {document.source_type.replace('_', ' ')}")
            st.link_button(document.source_title or "View source", document.source_reference)
    st.info("Executable changes include learning rate, optimizer, norm clipping, SGD momentum, Adam betas, dropout, L1, L2, hidden-layer width, activation, initializer and early stopping. Other topics are advisory.")
    st.stop()
if page == "Saved investigations":
    st.markdown('<div class="doctor-kicker">Your workspace</div>', unsafe_allow_html=True)
    st.title("Saved investigations")
    st.markdown('<div class="doctor-intro">Revisit an earlier investigation, inspect its results, or download its selected model.</div>', unsafe_allow_html=True)
    st.caption("Opening a saved result is read-only: it does not start training or call Gemini.")
    root = ROOT / "artifacts" / "live_doctor_runs"
    identifiers = sorted((item.name for item in root.iterdir() if item.is_dir() and re.fullmatch(r"[0-9a-f]{12,32}", item.name)), reverse=True) if root.is_dir() else []
    available = [identifier for identifier in identifiers if saved_run(identifier) is not None]
    if not available:
        st.info("No readable saved investigations are available yet.")
    else:
        def run_label(identifier: str) -> str:
            recovered = saved_run(identifier)
            if not recovered:
                return identifier
            return f"{identifier[:12]}… · {'Completed' if recovered['exit_code'] == 0 else 'Incomplete'}"
        selected = st.selectbox("Choose an investigation", available, format_func=run_label)
        recovered = saved_run(selected)
        result = json.loads(next(line.removeprefix("Result JSON: ") for line in recovered["lines"] if line.startswith("Result JSON: ")))
        columns = st.columns(3)
        columns[0].metric("Completed experiments", len(result["experiments"]))
        score = result.get("best_score")
        objective_name = result["objective"].get("metric_name")
        display_score = (f"{score:.2%}" if objective_name == "validation_accuracy" else f"{score:.4f}") if isinstance(score, (int, float)) else "Unavailable"
        columns[1].metric("Best recorded score", display_score)
        columns[2].metric("Status", "Completed" if result.get("workflow_completed") else "Incomplete")
        if result.get("errors"):
            st.warning("This saved investigation stopped with an error. Open it to see what happened.")
        st.caption(f"Objective: {result['objective'].get('metric_name', 'Unavailable')} · Dataset: {result.get('dataset_ref') or 'Unavailable'}")
        st.button("Open investigation", on_click=navigate, args=("Investigation results", selected))
    st.stop()
run_id = st.query_params.get("run")
registry = runs()
run = registry.get(run_id) if run_id else None
if run_id and run is None:
    run = saved_run(run_id)
    if run is not None:
        registry[run_id] = run
running = any(item["running"] for item in registry.values())
if page == "New investigation":
    st.markdown('<div class="doctor-kicker">Investigation workspace</div>', unsafe_allow_html=True)
    st.title("Neural Network Doctor")
    st.markdown('<div class="doctor-intro">Understand how your classifier is learning, explore potential improvements, and compare the results of real experiments.</div>', unsafe_allow_html=True)
    st.divider()
    st.subheader("1. Choose your model and data")
    st.caption("Start with a ready-to-use digits example, or provide a supported model template and dataset.")
    input_mode = st.radio("Model and dataset", ["Digits CPU preset", "Upload supported template and data"], horizontal=True)
    model_upload = data_upload = None
    if input_mode == "Digits CPU preset":
        st.caption("Choose a digits starting configuration below. Each baseline is trained from scratch.")
    else:
        st.caption("Supported: built-in float32 Sequential Dense/Dropout .keras model and .npz containing numeric x and integer class-index y arrays. Custom code is not loaded. The uploaded model is a template: baseline and candidates are initialized and trained from scratch; uploaded weights are not used as the baseline.")
        model_upload = st.file_uploader("Model template (.keras)", type=["keras"])
        data_upload = st.file_uploader("Dataset with x and y (.npz)", type=["npz"])
        if model_upload and model_upload.size > 64_000_000 or data_upload and data_upload.size > 64_000_000:
            st.warning("Each upload must be no larger than 64 MB.")
    st.divider()
    st.subheader("2. Set the objective and experiment budget")
    budget_col, objective_col = st.columns(2, gap="large")
    max_experiments = int(budget_col.number_input("Maximum candidate experiments", min_value=1, max_value=3, value=1))
    objective = objective_col.selectbox("Optimization objective", ["validation_accuracy", "validation_loss"],
                                        format_func=lambda name: "Maximize validation accuracy" if name == "validation_accuracy" else "Minimize validation loss")
    st.caption(f"Up to {max_experiments} candidate(s) and {6 * max_experiments} Gemini calls. The agents may stop earlier.")
    preset = "slow"
    if input_mode == "Digits CPU preset":
        preset_names = {"slow": "Slow convergence · very low learning rate",
                        "unstable": "High learning rate · possible instability",
                        "narrow": "Narrow hidden layers · limited capacity",
                        "regularized": "High dropout · regularization",
                        "overfit": "Larger model · smaller development set",
                        "healthy": "Standard learning rate · comparison"}
        preset = st.selectbox("Digits scenario", list(preset_names), format_func=preset_names.get)
        st.caption("These are starting configurations, not diagnoses. Their observed behavior can vary with seed and training budget.")
    st.divider()
    with st.expander("Advanced: training settings (defaults work for most runs)"):
        st.caption("The baseline and every candidate use the same split and training budget, so comparisons "
                   "stay fair; the agents cannot change it. If the report says training had not converged, "
                   "re-run with more epochs.")
        columns = st.columns(3, gap="large")
        seed = int(columns[0].number_input("Random seed", min_value=0, max_value=2**31 - 1, value=42))
        epochs = int(columns[1].number_input("Epochs per training run", min_value=1, max_value=20, value=10))
        batch_size = int(columns[2].number_input("Batch size", min_value=1, max_value=256, value=32))
    with st.expander("Advanced: technical execution details"):
        inspect_execution = st.checkbox("Record technical execution details", help="Opt in to local redacted message previews and checkpoint summaries. These can contain investigation context.")
        follow_up = st.text_input(
            "Optional follow-up question", max_chars=500,
            help="Asked after the investigation on the same checkpointed LangGraph thread (one extra Gemini call).",
        ).strip()
        st.caption("Previews are stored locally and may contain investigation context, even after credential redaction.")
    st.info("Starting an investigation uses Gemini and may incur charges. Results are saved locally so you can review them later.")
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
                st.session_state.show_results_after_start = True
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
                       "preset": preset if input_mode == "Digits CPU preset" else None,
                       "inspect_execution": inspect_execution,
                       "follow_up": follow_up or None,
                       "model_bytes": model_upload.getvalue() if model_upload else None,
                       "data_bytes": data_upload.getvalue() if data_upload else None}
                registry[run_id] = run
                st.query_params["run"] = run_id
                threading.Thread(target=launch, args=(run,), daemon=True).start()
                st.session_state.show_results_after_start = True
                st.rerun()


@st.fragment(run_every="2s")
def show_run(identifier: str) -> None:
    current = runs().get(identifier)
    if current is None:
        return
    if running and not any(item["running"] for item in runs().values()):
        st.rerun()
    st.markdown('<div class="doctor-kicker">Investigation results</div>', unsafe_allow_html=True)
    st.title("Your investigation")
    st.caption(f"Run ID: {identifier}")
    if current.get("replay"):
        st.info("Read-only replay of a saved result. This does not resume training or call Gemini.")
    st.caption(f"Seed {current['seed']} · {current['epochs']} epochs · batch size {current['batch_size']} · {current['objective']}")
    if current["running"]:
        st.info("Investigation is running. Events appear below as they become available.")
        st.button("Cancel investigation", key=f"cancel-{identifier}", on_click=cancel, args=(current,),
                  help="Stops the runner process. Completed models stay saved; no summary is written.")
    elif current.get("cancelled"):
        st.warning("This investigation was cancelled. Recorded events are shown below.")
    elif current["exit_code"] == 0:
        st.success("The workflow completed.")
    else:
        st.warning("This investigation stopped before it completed. Its recorded details are shown below.")
    lines = list(current["lines"])
    with st.expander("Investigation workflow", expanded=current["running"]):
        st.graphviz_chart(workflow_dot(lines), alt="Investigation stages and research knowledge connection")
        st.caption("Stage status reflects recorded events. Saved results without event history show unknown status.")
    if current["running"]:
        events = [line for line in lines if line.startswith("Event:")]
        st.write("Current recorded stage:", events[-1].removeprefix("Event: ") if events else "Waiting for the first event")
    result_lines = [line.removeprefix("Result JSON: ") for line in lines if line.startswith("Result JSON: ")]
    if result_lines:
        result = absolute_refs(json.loads(result_lines[-1]))
        metric = result.get("objective", {}).get("metric_name", "validation_accuracy")
        baseline = result.get("baseline_score", result["baseline_accuracy"])
        metric_label = "Validation accuracy" if metric == "validation_accuracy" else "Validation loss"
        change_label = "Change (percentage points)" if metric == "validation_accuracy" else "Change in loss"
        baseline_details = result["baseline_details"]
        overview_tab, agents_tab, experiments_tab, technical_tab = st.tabs(["Overview", "Agent insights", "Experiments & models", "Technical details"])
        with overview_tab:
            st.subheader("At a glance")
            st.caption(f"{len(result['experiments'])} completed experiment(s) · Objective: {metric_label.lower()} · {'Higher' if metric == 'validation_accuracy' else 'Lower'} is better")
            if result.get("errors"):
                st.write("**Recorded issue**")
                for error in result["errors"]:
                    st.write(error)
            st.write("**Why it stopped:**", result.get("stop_reason") or "Not recorded")
            for warning in result.get("warnings") or []:
                st.caption(f"Recorded warning: {warning}")
            usage = result.get("token_usage") or {}
            if result.get("api_attempts") is not None:
                st.caption(
                    f"Gemini calls: {result['api_attempts']} · transient-error retries: "
                    f"{result.get('api_retries', 'not recorded')} · tokens: "
                    f"{usage.get('total_tokens', 'not recorded')}"
                )
            test_metrics = result.get("final_test_metrics")
            if isinstance(test_metrics, dict):
                st.caption("Held-out test results for the selected model (not used to choose it)")
                accuracy, loss = test_metrics.get("accuracy"), test_metrics.get("loss")
                accuracy_text = f"{accuracy:.2%}" if isinstance(accuracy, (int, float)) else "Unavailable"
                loss_text = f"{loss:.4f}" if isinstance(loss, (int, float)) else "Unavailable"
                st.write(f"**Accuracy:** {accuracy_text}  ·  **Loss:** {loss_text}")
                other_metrics = {key: value for key, value in test_metrics.items() if key not in ("accuracy", "loss")}
                if other_metrics:
                    st.write("Other recorded test metrics:", other_metrics)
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
        selected = next((item for item in result["experiments"] if item.get("model_ref") and item["model_ref"] == result.get("best_model")), None)
        selected_metrics = selected.get("validation_metrics", {}) if selected else baseline_metrics if result.get("best_model") and len(metadata_files) == 1 and result["best_model"] == str(metadata_files[0].parent / "model.keras") else {}
        base_acc = baseline_metrics.get("validation_accuracy", result.get("baseline_accuracy"))
        best_acc = selected_metrics.get("validation_accuracy")
        base_loss = baseline_metrics.get("validation_loss")
        best_loss = selected_metrics.get("validation_loss")
        with overview_tab:
            secondary = st.columns(2, gap="large")
            secondary[0].metric("Baseline accuracy", f"{base_acc:.2%}" if isinstance(base_acc, (int, float)) else "Unavailable")
            secondary[1].metric("Selected accuracy", f"{best_acc:.2%}" if isinstance(best_acc, (int, float)) else "Unavailable", f"{(best_acc-base_acc)*100:+.2f} pp" if isinstance(base_acc, (int, float)) and isinstance(best_acc, (int, float)) else None)
            losses = st.columns(2, gap="large")
            losses[0].metric("Baseline loss", f"{base_loss:.4f}" if isinstance(base_loss, (int, float)) else "Unavailable")
            losses[1].metric("Selected loss", f"{best_loss:.4f}" if isinstance(best_loss, (int, float)) else "Unavailable")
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
        labels_by_ref = {str(metadata_files[0].parent / "model.keras"): "Baseline"} if len(metadata_files) == 1 else {}
        labels_by_ref.update({item["model_ref"]: f"Experiment {item['experiment_number']}"
                              for item in result["experiments"] if item.get("model_ref")})
        for experiment in result["experiments"]:
            score = experiment["validation_metrics"][metric]
            details = result["candidate_details"].get(str(experiment["experiment_number"]), {})
            parent_score = scores_by_ref.get(details.get("parent_model_ref"))
            rows.append({"Model": f"Candidate {experiment['experiment_number']}", "Status": "completed",
                         metric_label: score,
                         "Validation accuracy": experiment["validation_metrics"].get("validation_accuracy"),
                         "Validation loss": experiment["validation_metrics"].get("validation_loss"),
                         "Parent": labels_by_ref.get(details.get("parent_model_ref"), "Unavailable"),
                         "Modification": (details.get("modification") or {}).get("kind") if isinstance(details.get("modification"), dict) else None,
                         "Change from parent": ((score - parent_score) * (100 if metric == "validation_accuracy" else 1)) if parent_score is not None else None,
                         change_label: ((score - baseline) * (100 if metric == "validation_accuracy" else 1)) if baseline is not None else None,
                         "Parameters": details.get("parameter_count"),
                         "Seconds": details.get("elapsed_seconds")})
        for failure in result["failed_experiments"]:
            rows.append({"Model": f"Candidate {failure['experiment_number']}", "Status": "failed",
                         metric_label: None, change_label: None,
                         "Parameters": None, "Seconds": None})
        with overview_tab:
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
            cost_left, cost_right = st.columns(2)
            for column, key, label in ((cost_left, "Parameters", "Parameter count"), (cost_right, "Seconds", "Training duration (seconds)")):
                available = [{"Model": row["Model"], label: row[key]} for row in rows if isinstance(row.get(key), (int, float))]
                if available:
                    with column:
                        st.caption(label)
                        st.bar_chart(available, x="Model", y=label)
        with experiments_tab:
            st.caption("Candidates build on the best recorded configuration when enabled, but train independently from scratch; trained weights are not inherited.")
            with st.expander("Recorded optimizer configurations"):
                st.write("Baseline", baseline_details.get("compilation") or "Unavailable")
                for number, details in result.get("candidate_details", {}).items():
                    st.write(f"Candidate {number}", details.get("compilation") or "Unavailable")
                st.caption("AdamW weight decay belongs to the optimizer configuration and is distinct from an L2 kernel penalty.")
            if result.get("experiments") or result.get("failed_experiments"):
                st.subheader("Experiment lineage")
                baseline_ref = str(metadata_files[0].parent / "model.keras") if len(metadata_files) == 1 else None
                st.graphviz_chart(lineage_dot(result, baseline_ref), alt="Experiment lineage from recorded parent references")
                st.caption("Arrows connect recorded parent configurations. An unavailable parent is never guessed; candidates train from scratch.")
            with st.expander("Compare recorded architectures", expanded=True):
                references = []
                if len(metadata_files) == 1:
                    references.append(("Baseline", str(metadata_files[0].parent / "model.keras")))
                references.append(("Selected model", result.get("best_model")))
                references.extend((f"Candidate {item['experiment_number']}", item.get("model_ref")) for item in result["experiments"])
                shown = False
                architectures = []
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
                            architectures.append((name, architecture))
                baseline_layers = architecture_layers(architectures[0][1]) if architectures and architectures[0][0] == "Baseline" and isinstance(architectures[0][1], str) else None
                columns = st.columns(min(len(architectures), 3)) if architectures else []
                for index, (name, architecture) in enumerate(architectures):
                    with columns[index % len(columns)]:
                        st.markdown(f"**{name}**")
                        graph = architecture_dot(architecture, baseline_layers if name != "Baseline" else None) if isinstance(architecture, str) else None
                        if graph:
                            st.graphviz_chart(graph, alt=f"{name} recorded neural network layers")
                            if name != "Baseline" and baseline_layers and architecture_layers(architecture) == baseline_layers:
                                st.caption("Architecture unchanged from baseline; training settings may differ.")
                        else:
                            st.caption("Diagram unavailable; showing recorded metadata.")
                            st.code(architecture if isinstance(architecture, str) else json.dumps(architecture, indent=2), language=None)
                        shown = True
                if shown:
                    st.caption("Highlighted layers differ from the baseline by their recorded position. Layer details and parameter counts come from model inspection.")
                    base_compilation = baseline_details.get("compilation")
                    base_rate = base_compilation.get("learning_rate") if isinstance(base_compilation, dict) else None
                    for number, detail in result.get("candidate_details", {}).items():
                        compilation = detail.get("compilation")
                        candidate_rate = compilation.get("learning_rate") if isinstance(compilation, dict) else None
                        if isinstance(base_rate, (float, int)) and isinstance(candidate_rate, (float, int)) and base_rate != candidate_rate:
                            st.caption(f"Candidate {number} learning rate: {base_rate:.6g} → {candidate_rate:.6g} (recorded training configuration).")
                if not shown:
                    st.caption("Architecture metadata is unavailable for this saved run.")
        with agents_tab:
            if result.get("evaluation_summary"):
                st.write("Evaluation agent:", result["evaluation_summary"])
                with st.expander("Evaluation findings and verified comparison"):
                    st.json(result.get("evaluation_findings", []))
            st.subheader("Agent insights")
            st.caption("Agent interpretations are hypotheses; model selection and measurements are computed in Python.")
            with st.container(border=True):
                st.markdown("#### Diagnosis")
                for item in result.get("diagnoses", []):
                    st.markdown(f"**{item.get('issue', 'Finding')}** · {item.get('certainty', 'uncertainty unavailable')}")
                    st.write(item.get("evidence", "Evidence unavailable"))
                if not result.get("diagnoses"):
                    st.caption("No diagnosis recorded.")
            with st.container(border=True):
                st.markdown("#### Research & knowledge")
                for item in result.get("research", []):
                    st.write(item.get("recommendation", "Recommendation unavailable"))
                    source = item.get("source", "")
                    reference = source.split(" | ")[-1]
                    if reference.startswith("https://"):
                        st.link_button("Open research source", reference)
                    st.caption(source or "Source unavailable")
                if not result.get("research"):
                    st.caption("No research recorded.")
            with st.container(border=True):
                st.markdown("#### Modification")
                for item in result.get("proposals", []):
                    st.write(f"**{item.get('kind', 'Proposal')}**", item.get("parameters", {}))
                    st.write(item.get("rationale", "Reasoning unavailable"))
                if not result.get("proposals"):
                    st.caption("No proposal recorded.")
            with st.container(border=True):
                st.markdown("#### Evaluation")
                st.write(result.get("evaluation_summary") or "No evaluation recorded.")
                st.caption(f"Decision: {result.get('decision') or 'unavailable'} · Best model: {labels_by_ref.get(result.get('best_model'), 'unavailable')}")
            if result.get("follow_ups"):
                with st.container(border=True):
                    st.markdown("#### Follow-up (same checkpointed thread)")
                    for item in result["follow_ups"]:
                        st.markdown(f"**Q:** {item.get('question', '')}")
                        st.write(item.get("answer") or "No answer was returned; see recorded warnings.")
                        st.caption(f"Checkpoints {item.get('checkpoints_before')} → {item.get('checkpoints_after')} · "
                                   f"follow-up history sent: {item.get('history_messages_sent')} message(s)")
        with technical_tab:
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
            with st.expander("Technical execution: messages and checkpoints"):
                st.caption("Optional recorded messages are previews, may contain investigation context, and do not require another model call. Raw structured-provider messages may be unavailable.")
                messages = result.get("inspected_messages") or []
                checkpoints = result.get("checkpoint_history") or []
                if messages:
                    for message in messages:
                        st.markdown(f"**{message.get('agent', 'Agent')} · {message.get('direction', '')} · {message.get('type', 'message')} · iteration {message.get('iteration', '?')}**")
                        st.code(message.get("content", ""), language=None)
                        if message.get("tool_calls") and message["tool_calls"] != "[]":
                            st.caption("Tool calls: " + message["tool_calls"])
                        if message.get("tool_call_id"):
                            st.caption(f"Tool {message.get('tool_name') or 'unknown'} · call ID {message['tool_call_id']}")
                else:
                    st.caption("Detailed message capture was not enabled for this run. Existing tool exchanges are available above.")
                if checkpoints:
                    st.write("In-memory checkpoint history (recorded while the runner was active)")
                    st.dataframe(checkpoints, hide_index=True)
                else:
                    st.caption("No checkpoint history was recorded for this run.")
        with experiments_tab:
            with st.expander("Training curves"):
                import pandas as pd
                choices = {f"Candidate {number}": data for number, data in result["candidate_details"].items()}
                selected_candidate = st.selectbox("Compare baseline with", ["Baseline only", *choices])
                selected_curves = [("Baseline", baseline_details)]
                if selected_candidate in choices:
                    selected_curves.append((selected_candidate, choices[selected_candidate]))
                for label, keys in (("Accuracy by epoch", ("training_accuracy", "validation_accuracy")),
                                    ("Loss by epoch", ("training_loss", "validation_loss"))):
                    series = {f"{name} {key.replace('_', ' ')}": pd.Series(history[key], index=range(1, len(history[key]) + 1))
                              for name, details in selected_curves
                              for history in [details.get("training_history") or {}]
                              for key in keys if history.get(key) is not None}
                    if series:
                        st.markdown(f"**{label}**")
                        st.line_chart(pd.DataFrame(series), x_label="Epoch")
                    else:
                        st.caption(f"{label}: unavailable")
        st.download_button("Download run summary", json.dumps(result, indent=2),
                           file_name=f"doctor-{identifier}.json", mime="application/json", on_click="ignore")
        if result.get("final_report"):
            st.download_button("Download diagnostic report", result["final_report"],
                               file_name=f"doctor-report-{identifier}.txt", mime="text/plain", on_click="ignore")
    with st.expander("Run events and results"):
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


if run_id and run and page == "Investigation results":
    show_run(run_id)
elif page == "Investigation results":
    st.info("Select an investigation from Saved investigations or start a new one.")
