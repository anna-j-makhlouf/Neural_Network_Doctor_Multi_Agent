"""Local interface for the controlled real Gemini/digits demonstration.

Run with ``streamlit run app.py``. Sessions and process output live in memory;
restarting the server loses the display, but saved model artifacts remain on disk.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import html
import json
import math
import re
import shutil
import tempfile
from pathlib import Path
from uuid import uuid4

import streamlit as st
from neural_network_doctor import ui_charts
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


def saved_results(limit: int = 200) -> list[tuple[str, dict]]:
    """Validated saved summaries, newest first; read-only."""
    root = ROOT / "artifacts" / "live_doctor_runs"
    if not root.is_dir():
        return []
    found = []
    for item in root.iterdir():
        summary = item / "run_summary.json"
        if item.is_dir() and re.fullmatch(r"[0-9a-f]{12,32}", item.name) and summary.is_file():
            found.append((summary.stat().st_mtime, item.name))
    results = []
    for saved_at, identifier in sorted(found, reverse=True)[:limit]:
        recovered = saved_run(identifier)
        if recovered is not None:
            result = json.loads(recovered["lines"][1].removeprefix("Result JSON: "))
            results.append((identifier, {**result, "_saved_at": saved_at}))
    return results


def run_folders_without_summary() -> list[str]:
    """Run folders that never got a summary (e.g. a rejected upload); invisible elsewhere."""
    root = ROOT / "artifacts" / "live_doctor_runs"
    if not root.is_dir():
        return []
    active = {item["id"] for item in runs().values() if item.get("running")}
    return sorted(item.name for item in root.iterdir()
                  if item.is_dir() and re.fullmatch(r"[0-9a-f]{12,32}", item.name)
                  and item.name not in active and saved_run(item.name) is None)


def delete_runs(identifiers: list[str]) -> list[str]:
    """Permanently remove saved run folders; returns the ones deleted.

    Only folders named like a run id directly inside artifacts/live_doctor_runs
    are touched, and never a run that is still in progress.
    """
    root = (ROOT / "artifacts" / "live_doctor_runs").resolve()
    active = {item["id"] for item in runs().values() if item.get("running")}
    deleted = []
    for identifier in identifiers:
        if not re.fullmatch(r"[0-9a-f]{12,32}", identifier) or identifier in active:
            continue
        target = (root / identifier).resolve()
        if target.parent != root or not target.is_dir() or target.is_symlink():
            continue
        shutil.rmtree(target)
        runs().pop(identifier, None)
        deleted.append(identifier)
    return deleted


def with_saved_time(result: dict, identifier: str) -> dict:
    """Add the summary file's time so older runs (no created_at) still get a dated name."""
    summary = ROOT / "artifacts" / "live_doctor_runs" / identifier / "run_summary.json"
    try:
        return {**result, "_saved_at": summary.stat().st_mtime}
    except OSError:
        return result


def score_text(value: object, metric: str) -> str:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value):
        return "—"
    return f"{value:.4f}"


def delta_html(diff: float, better: bool, percentage_points: bool) -> str:
    """Signed change, green when better and red when worse."""
    css = "up" if better else "down" if diff else ""
    text = f"{diff:+.2f} pp" if percentage_points else f"{diff:+.4f}"
    return f'<span class="{css}">{text}</span>'


def panel_title(text: str, count: int | None = None) -> None:
    badge = f'<span class="count">{count}</span>' if count is not None else ""
    st.markdown(f'<div class="panel-title">{html.escape(text)}{badge}</div>', unsafe_allow_html=True)


def hero_card(label: str, who: str, value: str, sub: str = "") -> None:
    st.markdown(
        f'<div class="hero-card"><div class="label">{html.escape(label)}</div>'
        f'<div class="who">{html.escape(who)}</div><div class="value">{html.escape(value)}</div>'
        f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def sidebar_runs(active: str | None) -> None:
    """Saved investigations as coloured rows linking to their results."""
    saved = saved_results()
    st.sidebar.markdown(f'<div class="panel-title" style="margin-top:.6rem">Investigations'
                        f'<span class="count">{len(saved)}</span></div>', unsafe_allow_html=True)
    query = st.sidebar.text_input("Filter investigations", placeholder="Search", label_visibility="collapsed").strip().casefold()
    rows = ['<div class="run-list-head"><span>Name</span><span>Best score</span></div>']
    shown = 0
    for identifier, result in saved:
        record = ui_charts.run_record(result)
        if query and query not in f"{record['name']} {record['best_change']}".casefold():
            continue
        shown += 1
        if shown > 60:
            break
        state = "" if record["completed"] else " · incomplete"
        when = record["when"] or ""
        primary = record["name"].removesuffix(f" · {when}") if when else record["name"]
        secondary = when + (" · incomplete" if state else "")
        rows.append(
            f'<a class="run-row{" active" if identifier == active else ""}" href="?run={identifier}" target="_self" '
            f'title="{html.escape(record["name"])} · {html.escape(record["metric"])}{state} · ID {html.escape(identifier)}">'
            f'<span class="dot" style="background:{ui_charts.run_color(identifier)}"></span>'
            f'<span class="name">{html.escape(primary)}<small>{html.escape(secondary)}</small></span>'
            f'<span class="score">{score_text(record["best"], record["metric"])}</span></a>')
    if shown == 0:
        rows.append('<div class="meta-line" style="padding:.5rem .4rem">No saved investigations yet.</div>')
    st.sidebar.markdown("".join(rows), unsafe_allow_html=True)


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
        if run.get("name"):
            input_args.extend(["--name", run["name"]])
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
:root {--ink:#e7e7ea; --muted:#9a9ba3; --faint:#5c5e66; --panel:#202125; --panel-2:#26272c;
       --line:#34353b; --orange:#ef8a3c; --pink:#f2a3d6; --green:#2fae74; --red:#e8735f; --blue:#5aa9e6;}
html, body, [class*="css"] {font-feature-settings: "tnum" 1;}
.block-container {max-width: 1440px; padding-top: 3.6rem; padding-bottom: 4rem;}
[data-testid="stHeader"] {background: transparent;}
h1 {font-size: 1.55rem !important; font-weight: 600 !important; letter-spacing: -.01em; color: var(--ink);}
h2, h3 {font-weight: 600 !important; letter-spacing: -.005em; color: var(--ink);}
h3 {font-size: 1.02rem !important;}
h4 {font-size: .92rem !important; font-weight: 600 !important; color: var(--ink);}
p, li {color: #cfd0d5;}
[data-testid="stCaptionContainer"], .stCaption {color: var(--muted) !important;}
[data-testid="stSidebar"] {background: #131417; border-right: 1px solid var(--line);}
[data-testid="stSidebarContent"] {overflow-x: hidden;}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {color: var(--muted);}
[data-testid="stMetric"] {background: var(--panel); border: 1px solid var(--line); border-radius: 6px;
                          padding: .9rem 1rem; min-height: 96px;}
[data-testid="stMetricLabel"] p {color: var(--muted) !important; font-size: .78rem !important;
                                 text-transform: uppercase; letter-spacing: .06em;}
[data-testid="stMetricValue"] {font-weight: 500; color: var(--ink);}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"]) {border-radius: 6px;}
[data-testid="stVerticalBlockBorderWrapper"] {border-color: var(--line) !important; background: var(--panel);}
[data-testid="stTabs"] [role="tablist"] {gap: 1.6rem; border-bottom: 1px solid var(--line); margin: 1.1rem 0 1.3rem;}
[data-testid="stTabs"] [role="tab"] {padding: .55rem .1rem; color: var(--muted);}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {color: var(--ink);}
[data-testid="stExpander"] {border: 1px solid var(--line); border-radius: 6px; background: var(--panel);}
[data-testid="stExpander"] summary p {color: var(--ink); font-weight: 500;}
[data-testid="stDataFrame"] {border: 1px solid var(--line); border-radius: 6px;}
[data-testid="stAlert"] {border-radius: 6px;}
.stButton > button, .stDownloadButton > button, .stLinkButton > a {border-radius: 6px; border-color: var(--line);}
hr {border-color: var(--line) !important;}
.doctor-kicker {color: var(--muted); font-size: .72rem; font-weight: 600; letter-spacing: .14em;
                text-transform: uppercase; margin-bottom: .35rem;}
.doctor-intro {max-width: 720px; color: var(--muted); font-size: .98rem; line-height: 1.6; margin-bottom: 1rem;}
.doctor-brand {font-weight: 600; color: var(--ink); font-size: 1.02rem; padding: .4rem 0 .1rem;}
.doctor-brand small {display: block; color: var(--faint); font-weight: 500; font-size: .7rem; letter-spacing: .08em;
                     text-transform: uppercase; margin-top: .15rem;}
.panel-title {display: flex; align-items: center; gap: .55rem; color: var(--ink); font-size: .9rem; font-weight: 500;
              margin: 0 0 .5rem;}
.panel-title .count {background: var(--panel-2); border: 1px solid var(--line); color: var(--muted);
                     border-radius: 4px; padding: 0 .38rem; font-size: .72rem;}
.run-list-head {display: flex; justify-content: space-between; color: var(--muted); font-size: .74rem;
                padding: .35rem .4rem; border-bottom: 1px solid var(--line); margin-top: .3rem;}
.run-row {display: flex; align-items: center; gap: .55rem; padding: .34rem .4rem; border-radius: 4px;
          text-decoration: none !important; color: #d7d8dc !important; font-size: .84rem;}
.run-row:hover {background: #1d1e22;}
.run-row.active {background: #24252a;}
.run-row .dot {width: .62rem; height: .62rem; border-radius: 50%; flex: none;}
.run-row .name {flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;}
.run-row .name small {color: var(--faint); margin-left: .3rem;}
.run-row .score {color: var(--muted); font-variant-numeric: tabular-nums;}
.hero-card {background: var(--panel); border: 1px solid var(--line); border-radius: 6px; padding: 1.1rem 1.2rem;
            text-align: center; height: 100%;}
.hero-card .label {color: var(--ink); font-size: .8rem; font-weight: 600;}
.hero-card .who {color: var(--pink); font-size: .9rem; margin-top: .9rem;}
.hero-card .value {color: var(--ink); font-size: 3.6rem; font-weight: 300; line-height: 1.15; letter-spacing: -.02em;
                   font-variant-numeric: tabular-nums;}
.hero-card .sub {color: var(--muted); font-size: .8rem; margin-top: .2rem;}
.hero-card .up {color: var(--green);} .hero-card .down {color: var(--red);}
.pill {display: inline-block; border-radius: 999px; padding: .1rem .6rem; font-size: .74rem; font-weight: 600;
       border: 1px solid var(--line); margin-right: .4rem;}
.pill.ok {color: var(--green); border-color: #245c44; background: #15281f;}
.pill.warn {color: #e7b35a; border-color: #5e4a22; background: #2a2316;}
.pill.live {color: var(--blue); border-color: #234a66; background: #142333;}
.pill.muted {color: var(--muted);}
.meta-line {color: var(--muted); font-size: .82rem; margin: .1rem 0 .6rem;}

/* ---- polish layer ---- */
.stApp p, .stApp label, .stApp li, .stApp input, .stApp textarea, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.doctor-brand, .panel-title, .run-row, .hero-card, .meta-line, .doctor-kicker, .doctor-intro {
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", "Segoe UI", Roboto, sans-serif !important;}
[data-testid="stAppViewContainer"] {
  background: radial-gradient(1100px 420px at 18% -8%, rgba(239,138,60,.10), transparent 62%),
              radial-gradient(900px 380px at 92% -10%, rgba(242,163,214,.08), transparent 60%), #17181b;}
h1 {font-size: 1.75rem !important; font-weight: 650 !important; letter-spacing: -.02em;}
.doctor-brand {display: flex; align-items: center; gap: .65rem;}
.doctor-brand .logo {width: 1.9rem; height: 1.9rem; border-radius: .55rem; flex: none;
  background: conic-gradient(from 210deg, #ef8a3c, #f2a3d6, #b38be8, #ef8a3c);
  box-shadow: 0 0 18px rgba(239,138,60,.35); position: relative;}
.doctor-brand .logo::after {content: ""; position: absolute; inset: .42rem; border-radius: .3rem; background: #131417;}
/* sidebar menu: hide radio circles, show rows with icons and an active marker */
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {text-transform: uppercase; letter-spacing: .12em;
  font-size: .68rem !important; color: var(--faint) !important;}
[data-testid="stSidebar"] [role="radiogroup"] {gap: .1rem;}
[data-testid="stSidebar"] [data-testid="stRadioOption"] {width: 100%; padding: .42rem .6rem; border-radius: 6px;
  border-left: 2px solid transparent; transition: background .15s ease;}
[data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child {display: none;}
[data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {background: #1c1d21;}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {background: #222328; border-left-color: var(--orange);}
[data-testid="stSidebar"] [data-testid="stRadioOption"] p {color: #b9bac0 !important; font-size: .9rem !important;}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p {color: var(--ink) !important; font-weight: 550;}
[data-testid="stSidebar"] [role="radiogroup"] > div [data-testid="stRadioOption"] p::before {
  display: inline-block; width: 1.35rem; color: var(--faint); font-size: .85rem;}
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(1) p::before {content: "＋";}
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(2) p::before {content: "◎";}
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(3) p::before {content: "☰";}
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(4) p::before {content: "◇";}
[data-testid="stSidebar"] [role="radiogroup"] > div:nth-child(5) p::before {content: "▦";}
[data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p::before {color: var(--orange);}
/* alerts: dark panels with a coloured edge instead of solid blocks */
[data-testid="stAlertContainer"] {background: #1d1e22 !important; border: 1px solid var(--line);
  border-left: 3px solid var(--blue); border-radius: 6px; color: #cfd0d5;}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentWarning"]) {border-left-color: #e7b35a;}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentError"]) {border-left-color: var(--red);}
[data-testid="stAlertContainer"]:has([data-testid="stAlertContentSuccess"]) {border-left-color: var(--green);}
[data-testid="stAlertContainer"] p {font-size: .9rem !important;}
/* cards */
[data-testid="stMetric"] {background: linear-gradient(180deg, rgba(239,138,60,.07), rgba(239,138,60,0) 55%), var(--panel);
  box-shadow: 0 1px 0 rgba(255,255,255,.03) inset, 0 8px 24px rgba(0,0,0,.25);}
[data-testid="stMetricValue"] {font-weight: 300; font-size: 2.1rem;}
[data-testid="stVerticalBlockBorderWrapper"] {box-shadow: 0 8px 24px rgba(0,0,0,.22);}
.hero-card {background: radial-gradient(420px 180px at 50% 0%, rgba(242,163,214,.10), transparent 70%), var(--panel);
  box-shadow: 0 8px 24px rgba(0,0,0,.28); display: flex; flex-direction: column; justify-content: center; min-height: 230px;}
.hero-card .value {background: linear-gradient(95deg, #f6eef8 10%, #f2a3d6 55%, #ef8a3c 95%);
  -webkit-background-clip: text; background-clip: text; color: transparent; font-size: 4rem;}
.hero-card .label {letter-spacing: .02em;}
/* buttons */
[data-testid="stBaseButton-primary"] {background: linear-gradient(95deg, #ef8a3c, #e8789a) !important; border: 0 !important;
  color: #17181b !important; font-weight: 600; box-shadow: 0 6px 18px rgba(239,138,60,.25);}
[data-testid="stBaseButton-primary"]:hover {filter: brightness(1.07);}
[data-testid="stBaseButton-primary"] p {color: #17181b !important; font-weight: 600;}
[data-testid="stBaseButton-secondary"] {background: #1d1e22; border: 1px solid var(--line);}
[data-testid="stBaseButton-secondary"]:hover {border-color: var(--orange); color: var(--orange);}
/* expanders and tabs */
[data-testid="stExpander"] details summary:hover p {color: var(--orange);}
[data-testid="stTabs"] [role="tab"] p {font-size: .92rem !important;}
[data-baseweb="tab-highlight"] {background: linear-gradient(90deg, var(--orange), var(--pink)) !important; height: 2px !important;}
[data-testid="stSidebar"] [role="radiogroup"] {align-items: stretch !important; width: 100%;}
[data-testid="stSidebar"] [role="radiogroup"] > div, [data-testid="stSidebar"] [data-testid="stRadio"] > div {width: 100%;}
.stat-row .k {white-space: nowrap;}
.run-row {font-size: .8rem; padding-top: .3rem; padding-bottom: .3rem;}
.run-row .name small {display: block; margin-left: 0; font-size: .68rem; line-height: 1.25; color: var(--faint);}
[data-testid="stExpander"] details {border: none !important;}
.stat-card {background: var(--panel); border: 1px solid var(--line); border-radius: 6px; padding: .35rem 1rem;
  margin-top: .8rem; box-shadow: 0 8px 24px rgba(0,0,0,.22);}
.stat-row {display: flex; justify-content: space-between; gap: 1rem; padding: .55rem 0; border-bottom: 1px solid var(--line);
  font-size: .82rem;}
.stat-row:last-child {border-bottom: 0;}
.stat-row .k {color: var(--muted);} .stat-row .v {color: var(--ink); text-align: right; font-variant-numeric: tabular-nums;}
</style>""", unsafe_allow_html=True)
def navigate(destination: str, run_id: str | None = None) -> None:
    st.session_state.navigation = destination
    if run_id:
        st.query_params["run"] = run_id


if st.session_state.pop("show_results_after_start", False):
    st.session_state.navigation = "Investigation results"
if "navigation" not in st.session_state and st.query_params.get("run"):
    st.session_state.navigation = "Investigation results"
st.sidebar.markdown('<div class="doctor-brand"><span class="logo"></span><div>Neural Network Doctor'
                    '<small>Investigation workspace</small></div></div>', unsafe_allow_html=True)
st.sidebar.divider()
page = st.sidebar.radio("Navigate", ["New investigation", "Investigation results", "Saved investigations", "Knowledge base", "Dashboard"], key="navigation")
sidebar_runs(st.query_params.get("run"))
if page == "Dashboard":
    from neural_network_doctor.rag.documents import expanded_documents
    st.markdown('<div class="doctor-kicker">Workspace</div>', unsafe_allow_html=True)
    st.title("Neural Network Doctor")
    st.markdown('<div class="doctor-intro">Four agents diagnose a Keras classifier, research remedies, and propose '
                'experiments; Python trains every candidate and records what actually happened.</div>',
                unsafe_allow_html=True)
    documents = expanded_documents()
    saved = saved_results()
    cards = st.columns(4)
    cards[0].metric("AI agents", 4)
    cards[1].metric("Knowledge documents", len(documents))
    cards[2].metric("Saved investigations", len(saved))
    cards[3].metric("Experiments measured", sum(len(result.get("experiments") or []) for _, result in saved))
    objective = st.radio("Compare investigations by", ["validation_accuracy", "validation_loss"], horizontal=True,
                         format_func=lambda name: name.replace("_", " ").capitalize())
    higher = objective == "validation_accuracy"
    chosen = [(identifier, result) for identifier, result in saved
              if (result.get("objective") or {}).get("metric_name") == objective]
    records = [record for _, result in chosen
               if (record := ui_charts.run_record(result))["best"] is not None]
    if not records:
        st.info("No saved investigations use this objective yet. Start one to see it here.")
    else:
        with st.container(border=True):
            panel_title("Results across investigations", len(records))
            st.altair_chart(ui_charts.parallel_coordinates(
                records, [("source", "data"), ("epochs", "epochs"), ("attempts", "attempts"),
                          ("best_change", "best change"), ("baseline", "baseline"), ("best", "best")],
                label_field="id", name_field="name", color_field="best",
                color_title="best " + objective.replace("validation_", "val "), higher_is_better=higher,
                height=330), use_container_width=True)
            st.caption("Each line is one saved investigation. Axes use their own ranges; colour shows the best "
                       "measured score (orange is best).")
        left, right = st.columns([3, 2], gap="medium")
        with left.container(border=True):
            panel_title("Which changes helped")
            changes = ui_charts.change_type_rows([result for _, result in chosen], objective)
            if changes:
                scale = 100 if higher else 1
                st.dataframe(
                    [{**row, "Mean gain": row["Mean gain"] * scale, "Best gain": row["Best gain"] * scale} for row in changes],
                    hide_index=True, use_container_width=True,
                    column_config={
                        "Change": st.column_config.TextColumn("Change"),
                        "Tested": st.column_config.NumberColumn("Tested"),
                        "Improved share": st.column_config.ProgressColumn("Improved share", min_value=0, max_value=1, format="percent"),
                        "Mean gain": st.column_config.NumberColumn("Mean gain", format="%+.2f pp" if higher else "%+.4f"),
                        "Best gain": st.column_config.NumberColumn("Best gain", format="%+.2f pp" if higher else "%+.4f"),
                    })
                st.caption("Measured against each run's own baseline; single runs per configuration, so treat "
                           "small differences as possible noise.")
            else:
                st.caption("No completed experiments yet.")
        with right:
            best = (max if higher else min)(records, key=lambda record: record["best"])
            gain = best["gain"]
            sub = ""
            if gain is not None:
                sub = delta_html(gain * 100 if higher else -gain, gain > 0, higher) + " vs its baseline"
            hero_card(f"Best investigation by {objective.replace('_', ' ')}",
                      best["name"], f"{best['best']:.4f}" if higher else f"{best['best']:.3f}", sub)
            st.button("Open this investigation", on_click=navigate, args=("Investigation results", best["id"]),
                      use_container_width=True)
    st.markdown("### How an investigation works")
    steps = st.columns(4, gap="small")
    for column, (number, name, text) in zip(steps, (
            ("01", "Diagnosis", "Reads the architecture, curves and Python data checks; separates confirmed facts from suspicions."),
            ("02", "Research", "Writes its own query and retrieves grounded guidance from the local vector index."),
            ("03", "Modification", "Proposes supported single-change experiments and chooses one through a tool call."),
            ("04", "Evaluation", "Interprets the Python-measured comparison and recommends continuing or stopping."))):
        with column.container(border=True):
            st.markdown(f"#### {number} · {name}")
            st.caption(text)
    st.button("Start a new investigation", type="primary", on_click=navigate, args=("New investigation",))
    st.caption("Agent interpretations are hypotheses. Python validates executable changes and selects the best "
               "measured model. Improvement is not guaranteed.")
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
    if notice := st.session_state.pop("deleted_notice", None):
        st.success(notice)
    root = ROOT / "artifacts" / "live_doctor_runs"
    identifiers = sorted((item.name for item in root.iterdir() if item.is_dir() and re.fullmatch(r"[0-9a-f]{12,32}", item.name)), reverse=True) if root.is_dir() else []
    available = [identifier for identifier in identifiers if saved_run(identifier) is not None]
    if not available:
        st.info("No readable saved investigations are available yet.")
    else:
        with st.container(border=True):
            table = [ui_charts.run_record(result) for _, result in saved_results()]
            panel_title("All investigations", len(table))
            st.dataframe(
                [{"Name": record["name"],
                  "Objective": record["metric"].replace("validation_", ""), "Epochs": record["epochs"],
                  "Attempts": record["attempts"], "Baseline": record["baseline"], "Best": record["best"],
                  "Best change": record["best_change"], "Completed": record["completed"]} for record in table],
                hide_index=True, use_container_width=True, height=min(420, 38 + 35 * len(table)),
                column_config={
                    "Epochs": st.column_config.NumberColumn("Epochs", format="%d"),
                    "Baseline": st.column_config.NumberColumn("Baseline", format="%.4f"),
                    "Best": st.column_config.ProgressColumn("Best", min_value=0.0, max_value=1.0, format="%.4f",
                                                            help="Accuracy runs fill the bar; loss values above 1 show a full bar."),
                    "Completed": st.column_config.CheckboxColumn("Completed"),
                })
            st.caption("Click a run in the sidebar, or choose one below, to open its results.")
        names = {identifier: ui_charts.display_name(result) for identifier, result in saved_results()}

        def run_label(identifier: str) -> str:
            recovered = saved_run(identifier)
            name = names.get(identifier, "Saved investigation")
            if not recovered:
                return name
            return f"{name} · {'Completed' if recovered['exit_code'] == 0 else 'Incomplete'}"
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
    with st.expander("Delete investigations"):
        st.caption("Permanently removes the selected investigations' saved models, metadata and summaries from "
                   "artifacts/live_doctor_runs/. This cannot be undone. A running investigation cannot be deleted.")
        delete_names = {identifier: names.get(identifier, identifier) for identifier in available} if available else {}
        chosen = st.multiselect("Investigations to delete", list(delete_names), format_func=delete_names.get,
                                placeholder="Choose one or more investigations")
        leftovers = run_folders_without_summary()
        include_leftovers = bool(leftovers) and st.checkbox(
            f"Also remove {len(leftovers)} folder(s) left by runs that stopped before saving a summary")
        targets = chosen + (leftovers if include_leftovers else [])
        confirm = st.checkbox(f"Yes, permanently delete {len(targets)} item(s)", disabled=not targets,
                              key=f"confirm-delete-{len(targets)}-{'-'.join(targets)[:200]}")
        if st.button("Delete selected", type="primary", disabled=not (targets and confirm)):
            deleted = delete_runs(targets)
            if st.query_params.get("run") in deleted:
                del st.query_params["run"]
            st.session_state["deleted_notice"] = f"Deleted {len(deleted)} item(s)."
            st.rerun()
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
    with st.container(border=True):
        panel_title("1 · Model and data")
        input_mode = st.radio("Model and dataset", ["Digits CPU preset", "Upload supported template and data"], horizontal=True)
        model_upload = data_upload = None
        if input_mode == "Digits CPU preset":
            st.caption("A ready-to-use digits example: pick a starting scenario in step 2. Each baseline trains from scratch.")
        else:
            st.caption("Supported: built-in float32 Sequential Dense/Dropout .keras model and .npz containing numeric x and integer class-index y arrays. Custom code is not loaded. The uploaded model is a template: baseline and candidates are initialized and trained from scratch; uploaded weights are not used as the baseline.")
            upload_left, upload_right = st.columns(2, gap="medium")
            model_upload = upload_left.file_uploader("Model template (.keras)", type=["keras"])
            data_upload = upload_right.file_uploader("Dataset with x and y (.npz)", type=["npz"])
            if model_upload and model_upload.size > 64_000_000 or data_upload and data_upload.size > 64_000_000:
                st.warning("Each upload must be no larger than 64 MB.")
    with st.container(border=True):
        panel_title("2 · Objective and budget")
        settings = st.columns(3 if input_mode == "Digits CPU preset" else 2, gap="medium")
        objective = settings[0].selectbox("Optimization objective", ["validation_accuracy", "validation_loss"],
                                          format_func=lambda name: "Maximize validation accuracy" if name == "validation_accuracy" else "Minimize validation loss")
        max_experiments = int(settings[1].number_input("Maximum candidate experiments", min_value=1, max_value=3, value=1))
        preset = "slow"
        if input_mode == "Digits CPU preset":
            preset_names = {"slow": "Slow convergence · very low learning rate",
                            "unstable": "High learning rate · possible instability",
                            "narrow": "Narrow hidden layers · limited capacity",
                            "regularized": "High dropout · regularization",
                            "overfit": "Larger model · smaller development set",
                            "healthy": "Standard learning rate · comparison"}
            preset = settings[2].selectbox("Digits scenario", list(preset_names), format_func=preset_names.get)
        st.caption(f"Up to {max_experiments} candidate(s) and {6 * max_experiments} Gemini calls; the agents may stop earlier. "
                   "Scenarios are starting configurations, not diagnoses.")
        investigation_name = st.text_input(
            "Investigation name (optional)", max_chars=60,
            placeholder="e.g. Breast cancer, unscaled features — leave empty for an automatic name",
        ).strip()
        follow_up = st.text_input(
            "Optional follow-up question", max_chars=500, placeholder="e.g. Why was this change chosen, and how confident should I be?",
            help="Asked after the investigation on the same checkpointed LangGraph thread (one extra Gemini call).",
        ).strip()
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
                       "name": investigation_name or None,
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
    recorded = [line.removeprefix("Result JSON: ") for line in current["lines"] if line.startswith("Result JSON: ")]
    try:
        title = ui_charts.display_name(with_saved_time(json.loads(recorded[-1]), identifier)) if recorded else None
    except ValueError:
        title = None
    st.title(title or current.get("name") or "Your investigation")
    status = ("live", "Running") if current["running"] else ("warn", "Cancelled") if current.get("cancelled") \
        else ("ok", "Completed") if current["exit_code"] == 0 else ("warn", "Stopped early")
    pills = f'<span class="pill {status[0]}">{status[1]}</span>'
    if current.get("replay"):
        pills += '<span class="pill muted">Saved replay</span>'
    st.markdown(
        f'<div class="meta-line">{pills}<span style="color:{ui_charts.run_color(identifier)}">●</span> '
        f'seed {current["seed"]} · {current["epochs"]} epochs · '
        f'batch {current["batch_size"]} · {html.escape(str(current["objective"]))}</div>', unsafe_allow_html=True)
    if current.get("replay"):
        st.info("Read-only replay of a saved result. This does not resume training or call Gemini.")
    if current["running"]:
        st.info("Investigation is running. Events appear below as they become available.")
        st.button("Cancel investigation", key=f"cancel-{identifier}", on_click=cancel, args=(current,),
                  help="Stops the runner process. Completed models stay saved; no summary is written.")
    elif current.get("cancelled"):
        st.warning("This investigation was cancelled. Recorded events are shown below.")
    elif current["exit_code"] == 0:
        pass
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
        rows = [{"Model": "Baseline", "Status": "completed" if baseline is not None else "unavailable",
                 metric_label: baseline, change_label: 0.0 if baseline is not None else None,
                 "Validation accuracy": baseline_metrics.get("validation_accuracy", result.get("baseline_accuracy") if metric != "validation_accuracy" else baseline),
                 "Validation loss": baseline_metrics.get("validation_loss", baseline if metric == "validation_loss" else None),
                 "Parent": "—", "Modification": "—",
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
            higher = metric == "validation_accuracy"
            hero_left, hero_right = st.columns([2, 1], gap="medium")
            with hero_left.container(border=True):
                models = ui_charts.model_rows(result)
                panel_title("Models in this investigation", len(models))
                if len([row for row in models if row["score"] is not None]) >= 1:
                    st.altair_chart(ui_charts.parallel_coordinates(
                        models, [("change", "change"), ("learning_rate", "learning rate"),
                                 ("parameters", "parameters"), ("epochs_completed", "epochs run"),
                                 ("score", metric.replace("validation_", "val "))],
                        label_field="model", color_field="score", color_title=metric.replace("validation_", "val "),
                        higher_is_better=higher, height=290), use_container_width=True)
                    st.caption("One line per trained model (baseline and candidates); orange is the best measured score.")
            with hero_right:
                selected_label = labels_by_ref.get(result.get("best_model"), "Unavailable").replace("Experiment", "Candidate")
                selected_kind = next((row["Modification"] for row in rows if row["Model"] == selected_label), None)
                best_score = result.get("best_score")
                sub_parts = []
                if isinstance(best_score, (int, float)) and isinstance(baseline, (int, float)):
                    diff = (best_score - baseline) * (100 if higher else 1)
                    better = diff > 0 if higher else diff < 0
                    sub_parts.append(delta_html(diff, better, higher) + " vs baseline")
                test_metrics = result.get("final_test_metrics")
                if isinstance(test_metrics, dict) and isinstance(test_metrics.get("accuracy"), (int, float)):
                    sub_parts.append(f"held-out test accuracy {test_metrics['accuracy']:.2%}")
                hero_card(f"Selected model by {metric_label.lower()}",
                          selected_label + (f" · {selected_kind}" if selected_kind else ""),
                          score_text(best_score, metric), " · ".join(sub_parts))
                usage = result.get("token_usage") or {}
                stats = [("Stopped because", result.get("stop_reason") or "not recorded"),
                         ("Experiments", f"{len(result['experiments'])} completed · {len(result['failed_experiments'])} failed"),
                         ("Gemini calls", result.get("api_attempts", "—")),
                         ("Tokens", f"{usage['total_tokens']:,}" if isinstance(usage.get("total_tokens"), int) else "—")]
                st.markdown('<div class="stat-card">' + "".join(
                    f'<div class="stat-row"><span class="k">{html.escape(k)}</span><span class="v">{html.escape(str(v))}</span></div>'
                    for k, v in stats) + "</div>", unsafe_allow_html=True)
            with st.container(border=True):
                panel_title("Measured results")
                if result.get("baseline_learning_rate") is not None:
                    policy = ("Later candidates build on the best measured configuration"
                              if result.get("build_on_best", False) else
                              "Candidates start from the original baseline configuration")
                    st.caption(f"Original baseline learning rate: {result['baseline_learning_rate']:.6g}. {policy} and train from scratch.")
                change_format = "%+.2f pp" if higher else "%+.4f"
                st.dataframe(rows, hide_index=True, use_container_width=True, column_config={
                    metric_label: (st.column_config.ProgressColumn(metric_label, min_value=0.0, max_value=1.0, format="%.4f")
                                   if higher else st.column_config.NumberColumn(metric_label, format="%.4f")),
                    change_label: st.column_config.NumberColumn(change_label, format=change_format),
                    "Change from parent": st.column_config.NumberColumn("Change from parent", format=change_format),
                    **{name: st.column_config.NumberColumn(name, format="%.4f")
                       for name in ("Validation accuracy", "Validation loss") if name != metric_label},
                    "Seconds": st.column_config.NumberColumn("Seconds", format="%.1f"),
                })
            curve_sources = [("Baseline", baseline_details.get("training_history") or {})]
            curve_sources += [(f"Candidate {number}", details.get("training_history") or {})
                              for number, details in result["candidate_details"].items()]
            curve_left, curve_right = st.columns(2, gap="medium")
            for column, curve_metric, title in ((curve_left, "accuracy", "Accuracy by epoch"),
                                                (curve_right, "loss", "Loss by epoch")):
                chart = ui_charts.curves_chart(curve_sources, curve_metric)
                with column.container(border=True):
                    panel_title(title)
                    if chart is not None:
                        st.altair_chart(chart, use_container_width=True)
                        st.caption("Solid: validation · dashed: training.")
                    else:
                        st.caption(f"{title}: unavailable for this run.")
            with st.container(border=True):
                panel_title("Run facts")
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
                if isinstance(test_metrics, dict):
                    accuracy, loss = test_metrics.get("accuracy"), test_metrics.get("loss")
                    accuracy_text = f"{accuracy:.2%}" if isinstance(accuracy, (int, float)) else "Unavailable"
                    loss_text = f"{loss:.4f}" if isinstance(loss, (int, float)) else "Unavailable"
                    st.caption(f"Held-out test results for the selected model (not used to choose it): "
                               f"accuracy {accuracy_text} · loss {loss_text}")
                checks = result.get("data_checks")
                if isinstance(checks, dict) and (checks.get("baseline_predicts_single_class") or checks.get("features_look_unscaled")):
                    notes = []
                    if checks.get("baseline_predicts_single_class"):
                        notes.append("the baseline predicted a single class for every validation sample")
                    if checks.get("features_look_unscaled"):
                        notes.append("input features look unscaled; standardize them and re-run")
                    st.warning("Data check: " + "; ".join(notes) + ".")
            cost_left, cost_right = st.columns(2)
            for column, key, label in ((cost_left, "Parameters", "Parameter count"), (cost_right, "Seconds", "Training duration (seconds)")):
                available = [{"Model": row["Model"], label: row[key]} for row in rows if isinstance(row.get(key), (int, float))]
                if available:
                    with column.container(border=True):
                        panel_title(label)
                        st.bar_chart(available, x="Model", y=label, color="#ef8a3c")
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
            st.caption(f"Run ID: {identifier} · saved under artifacts/live_doctor_runs/{identifier}/")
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
