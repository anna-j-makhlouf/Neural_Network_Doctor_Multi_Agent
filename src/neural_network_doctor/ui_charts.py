"""Dark dashboard charts and tables built only from recorded run summaries.

Nothing here trains, calls Gemini or reads files: callers pass the parsed
``run_summary.json`` dictionaries. Charts are Altair specifications so the
Streamlit page can render them and tests can inspect them.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Sequence

import altair as alt
import pandas as pd

# Dark dashboard palette.
INK = "#e7e7ea"
MUTED = "#9a9ba3"
FAINT = "#5c5e66"
PANEL = "#202125"
GRID = "#34353b"
ORANGE = "#ef8a3c"
PINK = "#f2a3d6"
LAVENDER = "#ece6f5"
BLUE = "#5aa9e6"
GREEN = "#2fae74"
RED = "#e8735f"
# Score gradient: weakest = pale lavender, middle = pink, best = orange.
SCORE_GRADIENT = [LAVENDER, PINK, ORANGE]
RUN_COLORS = ["#ef8a3c", "#f2a3d6", "#4fb3c8", "#c96f9a", "#e7b35a", "#7c9cf0",
              "#3fae8c", "#e8735f", "#b38be8", "#8fbf5a", "#5aa9e6", "#d98a6c"]


def run_color(identifier: str) -> str:
    """Stable colour for a run id (same run, same dot, every page)."""
    digest = hashlib.sha256(identifier.encode("utf-8")).digest()
    return RUN_COLORS[digest[0] % len(RUN_COLORS)]


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _kind(details: dict) -> str | None:
    modification = details.get("modification")
    return modification.get("kind") if isinstance(modification, dict) else None


def dataset_label(result: dict) -> str:
    dataset = str(result.get("dataset_ref") or "")
    preset = (result.get("configuration") or {}).get("preset")
    if dataset.startswith("sklearn-digits"):
        return f"digits · {preset}" if preset else "digits"
    if dataset.startswith("user-npz"):
        checks = result.get("data_checks") or {}
        params = (result.get("baseline_details") or {}).get("parameter_count")
        parts = [f"{checks['class_count']} classes" if isinstance(checks.get("class_count"), int) else None,
                 f"{params:,} params" if isinstance(params, int) else None]
        detail = " · ".join(part for part in parts if part)
        return f"upload · {detail}" if detail else "uploaded data"
    return dataset or "unknown data"


def _when(result: dict) -> str | None:
    """Short local start time, e.g. 'Dec 4, 09:16', from created_at or the file time."""
    from datetime import datetime

    stamp = result.get("created_at")
    try:
        moment = datetime.fromisoformat(stamp) if isinstance(stamp, str) else (
            datetime.fromtimestamp(result["_saved_at"]) if isinstance(result.get("_saved_at"), (int, float)) else None)
    except (ValueError, OSError, OverflowError):
        moment = None
    return f"{moment:%b} {moment.day}, {moment:%H:%M}" if moment else None


def display_name(result: dict) -> str:
    """Readable name: the user's own, else 'what it is · when it ran'."""
    custom = result.get("run_name")
    if isinstance(custom, str) and custom.strip():
        return custom.strip()
    label = dataset_label(result)
    label = label[0].upper() + label[1:] if label else "Investigation"
    when = _when(result)
    return f"{label} · {when}" if when else label


def run_record(result: dict) -> dict:
    """One row per saved investigation for the workspace views."""
    metric = (result.get("objective") or {}).get("metric_name", "validation_accuracy")
    baseline = _finite(result.get("baseline_score", result.get("baseline_accuracy")))
    best = _finite(result.get("best_score"))
    config = result.get("configuration") or {}
    best_kind = "baseline kept"
    best_ref = result.get("best_model")
    for item in result.get("experiments") or []:
        if best_ref and item.get("model_ref") == best_ref:
            details = (result.get("candidate_details") or {}).get(str(item.get("experiment_number")), {})
            best_kind = _kind(details) or "candidate"
    gain = None
    if baseline is not None and best is not None:
        gain = (best - baseline) if metric == "validation_accuracy" else (baseline - best)
    return {
        "id": str(result.get("run_id", "")),
        "name": display_name(result),
        "when": _when(result),
        "source": "upload" if str(result.get("dataset_ref") or "").startswith("user-npz") else dataset_label(result),
        "metric": metric,
        "epochs": _finite(config.get("epochs")),
        "attempts": len(result.get("experiments") or []) + len(result.get("failed_experiments") or []),
        "baseline": baseline,
        "best": best,
        "gain": gain,
        "best_change": best_kind,
        "completed": result.get("workflow_completed") is True,
    }


def model_rows(result: dict) -> list[dict]:
    """Baseline and every completed candidate of one run, with recorded settings."""
    metric = (result.get("objective") or {}).get("metric_name", "validation_accuracy")
    baseline_details = result.get("baseline_details") or {}

    def settings(details: dict) -> tuple[float | None, int | None, int | None]:
        compilation = details.get("compilation") or {}
        return (_finite(compilation.get("learning_rate")) if isinstance(compilation, dict) else None,
                details.get("parameter_count"), details.get("epochs_completed"))

    rate, params, epochs = settings(baseline_details)
    rows = [{"model": "Baseline", "change": "none", "learning_rate": rate, "parameters": params,
             "epochs_completed": epochs, "score": _finite(result.get("baseline_score", result.get("baseline_accuracy")))}]
    for item in result.get("experiments") or []:
        number = item.get("experiment_number")
        details = (result.get("candidate_details") or {}).get(str(number), {})
        rate, params, epochs = settings(details)
        rows.append({"model": f"Candidate {number}", "change": _kind(details) or "unknown",
                     "learning_rate": rate, "parameters": params,
                     "epochs_completed": epochs if epochs is not None else item.get("epochs_completed"),
                     "score": _finite((item.get("validation_metrics") or {}).get(metric))})
    return rows


def change_type_rows(results: Iterable[dict], metric: str = "validation_accuracy") -> list[dict]:
    """How each change type fared against its run's baseline, for one objective.

    Gains are only comparable within one objective, so other runs are skipped.
    Positive gain means better (higher accuracy or lower loss).
    """
    stats: dict[str, dict[str, float]] = {}
    for result in results:
        if (result.get("objective") or {}).get("metric_name", "validation_accuracy") != metric:
            continue
        baseline = _finite(result.get("baseline_score", result.get("baseline_accuracy")))
        if baseline is None:
            continue
        for item in result.get("experiments") or []:
            details = (result.get("candidate_details") or {}).get(str(item.get("experiment_number")), {})
            kind = _kind(details)
            score = _finite((item.get("validation_metrics") or {}).get(metric))
            if kind is None or score is None:
                continue
            gain = (score - baseline) if metric == "validation_accuracy" else (baseline - score)
            entry = stats.setdefault(kind, {"tested": 0, "improved": 0, "gain_sum": 0.0, "best": -math.inf})
            entry["tested"] += 1
            entry["improved"] += gain > 0
            entry["gain_sum"] += gain
            entry["best"] = max(entry["best"], gain)
    rows = [{"Change": kind, "Tested": int(entry["tested"]),
             "Improved share": entry["improved"] / entry["tested"],
             "Mean gain": entry["gain_sum"] / entry["tested"], "Best gain": entry["best"]}
            for kind, entry in stats.items()]
    return sorted(rows, key=lambda row: (-row["Improved share"], -row["Mean gain"], row["Change"]))


def _format(value: float) -> str:
    if value == 0:
        return "0"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    if abs(value) < 0.001:
        return f"{value:.0e}"
    return f"{value:.4g}"


def _styled(chart: alt.TopLevelMixin, height: int) -> alt.TopLevelMixin:
    return (chart.properties(height=height, background="transparent")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domainColor=GRID,
                            tickColor=GRID, labelFont="Inter, sans-serif", titleFont="Inter, sans-serif")
            .configure_legend(labelColor=MUTED, titleColor=MUTED, labelFont="Inter, sans-serif",
                              titleFont="Inter, sans-serif", orient="right")
            .configure_text(font="Inter, sans-serif"))


def parallel_coordinates(rows: Sequence[dict], axes: Sequence[tuple[str, str]], *,
                         label_field: str, color_field: str, color_title: str,
                         higher_is_better: bool = True, height: int = 320,
                         name_field: str | None = None) -> alt.TopLevelMixin:
    """Curved parallel-coordinates lines; each axis is scaled to its own range.

    Numeric axes show their min and max; categorical axes show every category.
    Lines are coloured by ``color_field`` with the best value in orange.
    """
    titles = [title for _, title in axes]
    lines, ticks = [], []
    for index, (field, title) in enumerate(axes):
        values = [row.get(field) for row in rows]
        numbers = [_finite(value) for value in values if value is not None]
        if values and all(value is None or _finite(value) is not None for value in values) and numbers:
            low, high = min(numbers), max(numbers)
            span = high - low

            def position(value: object, low: float = low, span: float = span) -> float:
                number = _finite(value)
                return 0.5 if number is None or span == 0 else (number - low) / span
            ticks.extend([{"axis": title, "position": 0.0, "text": _format(low)},
                          {"axis": title, "position": 1.0, "text": _format(high)}] if span else
                         [{"axis": title, "position": 0.5, "text": _format(low)}])
        else:
            categories = sorted({str(value) for value in values})
            slots = {name: (0.5 if len(categories) == 1 else i / (len(categories) - 1))
                     for i, name in enumerate(categories)}

            def position(value: object, slots: dict = slots) -> float:
                return slots[str(value)]
            ticks.extend({"axis": title, "position": slot, "text": name} for name, slot in slots.items())
        for row in rows:
            lines.append({"axis": title, "order": index, "position": position(row.get(field)),
                          "label": str(row.get(label_field)), "score": _finite(row.get(color_field)),
                          "name": str(row.get(name_field or label_field)),
                          "value": _format(_finite(row.get(field))) if _finite(row.get(field)) is not None
                          else str(row.get(field))})
    x = alt.X("axis:N", sort=titles, title=None,
              axis=alt.Axis(orient="top", labelAngle=0, domain=False, ticks=False, labelColor=INK,
                            labelFontSize=11, labelPadding=10))
    y = alt.Y("position:Q", axis=None, scale=alt.Scale(domain=[-0.04, 1.04]))
    axis_rules = alt.Chart(pd.DataFrame({"axis": titles})).mark_rule(color=FAINT, strokeWidth=1).encode(x=x)
    curves = alt.Chart(pd.DataFrame(lines)).mark_line(interpolate="monotone", strokeWidth=2.2, opacity=0.88).encode(
        x=x, y=y, detail="label:N", order="order:Q",
        color=alt.Color("score:Q", title=color_title,
                        scale=alt.Scale(range=SCORE_GRADIENT, reverse=not higher_is_better),
                        legend=alt.Legend(gradientLength=220, gradientThickness=12)),
        tooltip=[alt.Tooltip("name:N", title="Name"), alt.Tooltip("axis:N", title="Axis"),
                 alt.Tooltip("value:N", title="Value"), alt.Tooltip("score:Q", title=color_title, format=".4f")],
    )
    tick_text = alt.Chart(pd.DataFrame(ticks)).mark_text(align="left", dx=6, dy=-8, color=MUTED, fontSize=10).encode(
        x=x, y=y, text="text:N")
    return _styled(alt.layer(axis_rules, curves, tick_text), height)


def curves_chart(histories: Sequence[tuple[str, dict]], metric: str, *, height: int = 260) -> alt.TopLevelMixin | None:
    """Training (dashed) and validation (solid) curves per model for one metric."""
    records = []
    for label, history in histories:
        for split, dash in (("validation", "validation"), ("training", "training")):
            values = (history or {}).get(f"{split}_{metric}")
            for epoch, value in enumerate(values or [], start=1):
                if _finite(value) is not None:
                    records.append({"epoch": epoch, "value": value, "model": label, "split": dash})
    if not records:
        return None
    labels = list(dict.fromkeys(label for label, _ in histories))
    chart = alt.Chart(pd.DataFrame(records)).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=18)).encode(
        x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(tickMinStep=1, grid=False)),
        y=alt.Y("value:Q", title=metric.replace("_", " "), scale=alt.Scale(zero=False)),
        color=alt.Color("model:N", title=None, sort=labels,
                        scale=alt.Scale(domain=labels, range=[ORANGE, PINK, "#4fb3c8", "#b38be8", "#e7b35a"])),
        strokeDash=alt.StrokeDash("split:N", title=None, sort=["validation", "training"],
                                  scale=alt.Scale(domain=["validation", "training"], range=[[1, 0], [4, 3]])),
        tooltip=["model:N", "split:N", "epoch:Q", alt.Tooltip("value:Q", format=".4f")],
    )
    return _styled(chart, height)
