"""Diagrams represent recorded layers and parent links without guessing."""
from neural_network_doctor.ui_visuals import architecture_dot, architecture_layers, lineage_dot


def test_architecture_diagram_supports_dense_and_dropout() -> None:
    summary = ("Built Sequential model; input shape (None, 64); output shape (None, 10); layers: "
               "Dense(index=0, units=32, activation=relu, params=2080) -> "
               "Dropout(index=1, rate=0.2, params=0) -> "
               "Dense(index=2, units=10, activation=softmax, params=330); "
               "parameters: total=2410, trainable=2410, non_trainable=0.")
    layers = architecture_layers(summary)
    assert len(layers) == 4
    assert "Dropout" in layers[2] and "0.2" in layers[2]
    assert "32 units" in architecture_dot(summary)
    assert architecture_dot(summary.replace("Dropout(index", "Unknown(index")) is None


def test_lineage_uses_actual_parent_and_does_not_assume_previous_candidate() -> None:
    result = {"objective": {"metric_name": "validation_accuracy"}, "baseline_score": 0.8,
              "best_model": "model1", "experiments": [
                  {"experiment_number": 1, "model_ref": "model1", "validation_metrics": {"validation_accuracy": 0.9}},
                  {"experiment_number": 2, "model_ref": "model2", "validation_metrics": {"validation_accuracy": 0.7}},
                  {"experiment_number": 3, "model_ref": "model3", "validation_metrics": {"validation_accuracy": 0.85}},
              ], "candidate_details": {
                  "1": {"parent_model_ref": "baseline", "modification": {"kind": "learning_rate"}},
                  "2": {"parent_model_ref": "baseline"},
                  "3": {"parent_model_ref": "model1"},
              }}
    graph = lineage_dot(result, "baseline")
    assert "baseline -> e1;" in graph and "baseline -> e2;" in graph
    assert "e1 -> e3;" in graph and "e2 -> e3;" not in graph
    assert "SELECTED BEST" in graph and "no improvement vs parent" in graph
