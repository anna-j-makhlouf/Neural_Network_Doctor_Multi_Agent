"""Dashboard charts and tables built from recorded summaries only."""

from __future__ import annotations

from neural_network_doctor import ui_charts


def _result(run_id: str, *, metric: str = "validation_accuracy", baseline: float = 0.6,
            scores: tuple[float, ...] = (0.8,), kinds: tuple[str, ...] = ("learning_rate",),
            dataset: str = "sklearn-digits-v1", preset: str | None = "slow") -> dict:
    experiments = [{"experiment_number": n, "validation_metrics": {metric: score}, "model_ref": f"m{n}.keras"}
                   for n, score in enumerate(scores, start=1)]
    best = max(scores + (baseline,)) if metric == "validation_accuracy" else min(scores + (baseline,))
    best_ref = next((e["model_ref"] for e in experiments if e["validation_metrics"][metric] == best), "base.keras")
    return {
        "run_id": run_id, "dataset_ref": dataset, "configuration": {"epochs": 10, "preset": preset},
        "objective": {"metric_name": metric}, "baseline_score": baseline, "best_score": best,
        "best_model": best_ref, "experiments": experiments, "failed_experiments": [],
        "candidate_details": {str(n): {"modification": {"kind": kind}, "parameter_count": 100,
                                       "compilation": {"learning_rate": 0.01}, "epochs_completed": 10}
                              for n, kind in enumerate(kinds, start=1)},
        "baseline_details": {"parameter_count": 100, "compilation": {"learning_rate": 0.001},
                             "epochs_completed": 10,
                             "training_history": {"validation_accuracy": [0.5, 0.6], "training_accuracy": [0.55, 0.7]}},
        "workflow_completed": True,
    }


def test_run_record_names_best_change_and_gain() -> None:
    record = ui_charts.run_record(_result("aaaaaaaaaaaa"))
    assert record["name"] == "Digits · slow" and record["source"] == "digits · slow"
    assert record["best_change"] == "learning_rate"
    assert abs(record["gain"] - 0.2) < 1e-9
    loss = ui_charts.run_record(_result("bbbbbbbbbbbb", metric="validation_loss", baseline=1.0, scores=(0.4,)))
    assert abs(loss["gain"] - 0.6) < 1e-9          # lower loss counts as a positive gain
    upload = ui_charts.run_record(_result("cccccccccccc", dataset="user-npz-v1", preset=None))
    assert upload["source"] == "upload" and upload["name"].startswith("Upload")


def test_change_type_rows_compare_within_one_objective() -> None:
    results = [_result("a" * 12, scores=(0.8, 0.5), kinds=("learning_rate", "dropout")),
               _result("b" * 12, scores=(0.7,), kinds=("learning_rate",)),
               _result("c" * 12, metric="validation_loss", baseline=1.0, scores=(0.2,), kinds=("dropout",))]
    rows = {row["Change"]: row for row in ui_charts.change_type_rows(results)}
    assert rows["learning_rate"]["Tested"] == 2 and rows["learning_rate"]["Improved share"] == 1.0
    assert rows["dropout"]["Tested"] == 1 and rows["dropout"]["Improved share"] == 0.0   # loss run excluded
    loss_rows = ui_charts.change_type_rows(results, "validation_loss")
    assert [row["Change"] for row in loss_rows] == ["dropout"]


def test_charts_build_valid_specs() -> None:
    result = _result("d" * 12, scores=(0.8, 0.7), kinds=("learning_rate", "dropout"))
    rows = ui_charts.model_rows(result)
    assert [row["model"] for row in rows] == ["Baseline", "Candidate 1", "Candidate 2"]
    chart = ui_charts.parallel_coordinates(
        rows, [("change", "change"), ("learning_rate", "lr"), ("score", "score")],
        label_field="model", color_field="score", color_title="score", higher_is_better=False)
    spec = chart.to_dict()
    assert spec["background"] == "transparent"
    color = next(layer for layer in spec["layer"] if layer["mark"]["type"] == "line")["encoding"]["color"]
    assert color["scale"]["reverse"] is True        # lower-is-better metrics put orange on the minimum
    curves = ui_charts.curves_chart([("Baseline", result["baseline_details"]["training_history"])], "accuracy")
    assert curves is not None and curves.to_dict()
    assert ui_charts.curves_chart([("Baseline", {})], "loss") is None


def test_run_colours_are_stable_and_from_the_palette() -> None:
    assert ui_charts.run_color("abc") == ui_charts.run_color("abc")
    assert ui_charts.run_color("abc") in ui_charts.RUN_COLORS


def test_display_names_prefer_the_users_name_then_what_and_when() -> None:
    result = _result("e" * 12)
    assert ui_charts.display_name({**result, "run_name": "  Breast cancer test "}) == "Breast cancer test"
    timed = {**result, "created_at": "2026-12-04T09:16:30+02:00"}
    assert ui_charts.display_name(timed) == "Digits · slow · Dec 4, 09:16"
    upload = {**_result("f" * 12, dataset="user-npz-v1", preset=None),
              "data_checks": {"class_count": 10}, "created_at": "2026-12-04T10:31:00+02:00"}
    assert ui_charts.display_name(upload).startswith("Upload · 10 classes")
    assert ui_charts.display_name({**result, "created_at": "not a date"}) == "Digits · slow"
