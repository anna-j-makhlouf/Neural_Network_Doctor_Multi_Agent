"""Apply five validated Task 13 changes to a tiny, untrained Keras model."""

from __future__ import annotations

import numpy as np
import tensorflow as tf

from neural_network_doctor.agents.modification import validate_modification_report
from neural_network_doctor.graph.state import (
    DiagnosisFinding,
    DoctorState,
    ModificationProposal,
    OptimizationObjective,
    ResearchEvidence,
)
from neural_network_doctor.tools.model_inspection import inspect_model
from neural_network_doctor.tools.model_modification import (
    ModelModificationError,
    apply_model_modification,
)


_EXAMPLES: tuple[tuple[str, dict[str, object], str], ...] = (
    ("learning_rate", {"value": 0.005}, "learning rate"),
    ("dropout", {"rate": 0.2}, "dropout"),
    ("l2", {"factor": 0.001}, "L2 regularization"),
    ("layer_width", {"target_layer_index": 0, "units": 64}, "layer width"),
    (
        "early_stopping",
        {"monitor": "val_loss", "patience": 2, "restore_best_weights": True},
        "early stopping",
    ),
)


def tiny_model() -> tf.keras.Sequential:
    """Build and compile a small model; do not fit or evaluate it."""
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(8,), dtype="float32"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ], name="untrained_task13_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def validated_example(
    kind: str, parameters: dict[str, object], action_name: str,
    architecture_summary: str,
) -> tuple[ModificationProposal, DoctorState]:
    """Check one proposal against the existing research and architecture rules."""
    state = DoctorState(
        model_ref="in-memory-demo-model",
        architecture_summary=architecture_summary,
        optimization_objective=OptimizationObjective(
            metric_name="validation_accuracy", direction="maximize",
        ),
        diagnosis_findings=[DiagnosisFinding(
            issue="Possible overfitting",
            evidence="The cause has not been confirmed in this local demonstration.",
            certainty="suspected",
        )],
        research_evidence=[ResearchEvidence(
            source="manual_demo | Synthetic supplied evidence | local example",
            recommendation=(
                f"For Possible overfitting: Consider testing {action_name} as an experiment. "
                "Supporting excerpt: Manually supplied demonstration text. "
                "Rationale: This is a local fixture, not a retrieved citation."
            ),
        )],
    )
    _, proposals = validate_modification_report({
        "proposals": [{
            "kind": kind,
            "parameters": parameters,
            "rationale": "Test this supported change as a controlled experiment.",
            "research_evidence_index": 0,
        }],
        "summary": "This proposes a change; its performance is unmeasured.",
    }, state)
    if len(proposals) != 1:
        raise AssertionError("The example proposal was not validated")
    proposal = proposals[0]
    return proposal, state.with_updates(proposed_modifications=[proposal])


def layer_chain(model: tf.keras.Model) -> str:
    """Show actual Keras layers in order, without implying a training result."""
    return " -> ".join(
        f"Dense({layer.units})" if type(layer) is tf.keras.layers.Dense else
        f"Dropout({layer.rate:g})" if type(layer) is tf.keras.layers.Dropout else
        type(layer).__name__
        for layer in model.layers
    )


def main() -> int:
    print("Task 13 real Keras modification demo; no Gemini or network calls.")
    print("Research evidence here is a manually supplied synthetic fixture, not RAG output.")
    original = tiny_model()
    inspection = inspect_model(original)
    original_config = original.get_config()
    original_weights = [weight.copy() for weight in original.get_weights()]
    original_optimizer = original.optimizer
    original_learning_rate = float(tf.keras.backend.get_value(original_optimizer.learning_rate))
    print(f"Original: {layer_chain(original)}")
    print(f"Original parameters: {inspection.total_parameters}")
    print(f"Original architecture: {inspection.architecture_summary}")

    dropout_state: DoctorState | None = None
    for kind, parameters, action_name in _EXAMPLES:
        proposal, state = validated_example(
            kind, parameters, action_name, inspection.architecture_summary,
        )
        if kind == "dropout":
            dropout_state = state
        result = apply_model_modification(original, proposal, state=state)
        candidate = result.model
        candidate_inspection = inspect_model(candidate)
        assert candidate is not original and candidate.built
        assert candidate.input_shape == original.input_shape
        assert candidate.output_shape == original.output_shape
        assert all(candidate_layer is not original_layer for candidate_layer, original_layer
                   in zip(candidate.layers, original.layers))
        assert result.kind == kind
        assert candidate_inspection.total_parameters == result.candidate_parameter_count
        if result.weight_policy == "copied_compatible_weights":
            assert all(np.array_equal(before, copied)
                       for before, copied in zip(original_weights, candidate.get_weights()))
        assert original.get_config() == original_config
        assert all(np.array_equal(before, after)
                   for before, after in zip(original_weights, original.get_weights()))
        assert original.optimizer is original_optimizer
        assert float(tf.keras.backend.get_value(original_optimizer.learning_rate)) == original_learning_rate

        print(f"\n{kind}: {result.change_description}")
        print(f"  Candidate: {layer_chain(candidate)}")
        print(f"  Parameters: {result.original_parameter_count} -> {result.candidate_parameter_count}")
        print(f"  Category: {result.change_category}")
        print(f"  Weight policy: {result.weight_policy}")
        print(f"  Compilation policy: {result.compilation_policy}")
        print(
            "  Actual compilation: "
            f"{result.compilation.optimizer}, {result.compilation.loss}, "
            f"metrics={result.compilation.metrics}, "
            f"learning_rate={result.compilation.learning_rate:g}"
        )
        if kind == "l2":
            factors = [
                float(layer.kernel_regularizer.l2)
                for layer in candidate.layers[:-1]
                if type(layer) is tf.keras.layers.Dense
            ]
            print(f"  Actual hidden Dense L2 factors: {factors}")
        if result.callbacks:
            for callback in result.callbacks:
                if type(callback) is tf.keras.callbacks.EarlyStopping:
                    print(
                        "  EarlyStopping callback: "
                        f"monitor={callback.monitor}, patience={callback.patience}, "
                        f"restore_best_weights={callback.restore_best_weights}"
                    )

    invalid = ModificationProposal(
        kind="dropout", parameters={"rate": 0.95},
        rationale="This rate must fail at the execution boundary.",
        research_evidence_index=0,
    )
    assert dropout_state is not None
    invalid_state = dropout_state.with_updates(proposed_modifications=[invalid])
    try:
        apply_model_modification(original, invalid, state=invalid_state)
    except ModelModificationError:
        print("\nInvalid dropout rate: rejected by the modification engine.")
    else:
        raise AssertionError("An invalid dropout rate was accepted")

    assert original.get_config() == original_config
    assert all(np.array_equal(before, after)
               for before, after in zip(original_weights, original.get_weights()))
    print("Original architecture, weights, optimizer, and learning rate remain unchanged.")
    print("Models were modified but NOT trained or evaluated.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
