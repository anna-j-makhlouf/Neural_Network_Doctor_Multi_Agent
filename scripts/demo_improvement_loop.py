"""Run the bounded Task 16 loop offline with real digits training.

The diagnosis, research text, proposals, tool selections, and Evaluation Agent
responses are local scripted fixtures. All model training, validation metrics,
artifact saving, best-model selection, and LangGraph routing execute for real.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import tensorflow as tf
from langchain_core.messages import AIMessage, ToolMessage
from sklearn.datasets import load_digits

from neural_network_doctor.agents.modification import validate_modification_report
from neural_network_doctor.graph.improvement_loop import invoke_improvement_loop
from neural_network_doctor.graph.state import (
    DiagnosisFinding, DoctorState, OptimizationObjective, ResearchEvidence,
)
from neural_network_doctor.tools.model_inspection import inspect_model
from neural_network_doctor.tools.model_training import TrainingConfig
from neural_network_doctor.tools.training_data import prepare_training_data


SEED = 42
OUTPUT_DIR = Path("artifacts/task16_demo")


def _source_model(*, weak_baseline: bool, seed: int = SEED) -> tf.keras.Sequential:
    tf.keras.utils.set_random_seed(seed)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(64,), dtype="float32"),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ], name="digits_loop_source")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.00001 if weak_baseline else 0.01),
        loss="sparse_categorical_crossentropy", metrics=["accuracy"],
    )
    return model


def _validated_local_plan(
    model: tf.keras.Sequential, objective: OptimizationObjective, dataset_ref: str,
    *, learning_rate: float = 0.003, dropout: float = 0.2,
) -> DoctorState:
    issue = "Possible optimization issue"
    state = DoctorState(
        model_ref="in-memory-digits-source",
        architecture_summary=inspect_model(model).architecture_summary,
        dataset_ref=dataset_ref, optimization_objective=objective, max_experiments=2,
        diagnosis_findings=[DiagnosisFinding(
            issue=issue,
            evidence="This is a manually supplied demonstration hypothesis, not a measured diagnosis.",
            certainty="suspected",
        )],
        research_evidence=[
            ResearchEvidence(
                source="manual_demo | learning-rate fixture | local example",
                recommendation=f"For {issue}: Consider testing a learning rate change in a controlled experiment.",
            ),
            ResearchEvidence(
                source="manual_demo | dropout fixture | local example",
                recommendation=f"For {issue}: Consider testing dropout in a controlled experiment.",
            ),
        ],
    )
    report, proposals = validate_modification_report({
        "proposals": [
            {
                "kind": "learning_rate", "parameters": {"value": learning_rate},
                "rationale": "Test one supported optimizer setting under a controlled protocol.",
                "research_evidence_index": 0,
            },
            {
                "kind": "dropout", "parameters": {"rate": dropout},
                "rationale": "Test one supported regularization setting under a controlled protocol.",
                "research_evidence_index": 1,
            },
        ],
        "summary": "Two local experiment options are proposed; their outcomes are unknown.",
    }, state)
    if len(proposals) != 2:
        raise AssertionError("The demonstration proposals were not validated")
    return state.with_updates(proposed_modifications=proposals, modification_summary=report.summary)


def _scripted_tool_client() -> MagicMock:
    client = MagicMock()
    client.bind_tools.return_value.invoke.side_effect = [AIMessage(
        content=[], tool_calls=[{
            "name": "run_verified_experiment", "args": {"proposal_index": index},
            "id": f"offline_loop_{index + 1}", "type": "tool_call",
        }],
    ) for index in (0, 1)]
    return client


def _scripted_evaluation_client() -> MagicMock:
    client = MagicMock()
    choices = iter(("continue", "stop"))

    def respond(messages, **kwargs):
        facts = json.loads(messages[1].content)
        decision = next(choices)
        return {
            "interpretation": facts["verified_interpretation"],
            "findings": [],
            "summary": "The verified validation outcome warrants cautious interpretation.",
            "recommended_decision": decision,
            "rationale": (
                "Another controlled trial may clarify the evidence."
                if decision == "continue" else "The available evidence supports stopping."
            ),
        }

    client.with_structured_output.return_value.invoke.side_effect = respond
    return client


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--weak-baseline", action="store_true",
        help="Intentionally start at a very low learning rate for an optional improvement example.",
    )
    parser.add_argument("--seed", type=int, default=SEED, help="Reproducible split and initialization seed.")
    parser.add_argument("--random-search", action="store_true", help="Sample two supported parameter values for an offline comparison.")
    args = parser.parse_args(argv)
    if not 0 <= args.seed <= 2**31 - 1:
        parser.error("seed must be between 0 and 2147483647")
    digits = load_digits()
    data = prepare_training_data(
        digits.data.astype("float32") / 16.0, digits.target.astype("int64"),
        seed=args.seed, validation_fraction=0.2, dataset_ref="sklearn-digits-v1",
    )
    objective = OptimizationObjective(metric_name="validation_accuracy", direction="maximize")
    original = _source_model(weak_baseline=args.weak_baseline, seed=args.seed)
    original_config = original.get_config()
    original_weights = [weight.copy() for weight in original.get_weights()]
    original_optimizer = original.optimizer
    generator = random.Random(args.seed)
    learning_rate = float(10 ** generator.uniform(-5, -2)) if args.random_search else 0.003
    dropout = float(generator.uniform(0.1, 0.5)) if args.random_search else 0.2
    state = _validated_local_plan(original, objective, data.dataset_ref,
                                  learning_rate=learning_rate, dropout=dropout)
    config = TrainingConfig(
        epochs=5 if args.weak_baseline else 2, batch_size=32, seed=args.seed,
        dataset_ref=data.dataset_ref, validation_split_ref=data.validation_split_ref,
        objective=objective, initialization="from_scratch", shuffle=False,
        deterministic=False,
    )
    tool_client = _scripted_tool_client()
    evaluation_client = _scripted_evaluation_client()
    result = invoke_improvement_loop(
        state, source_model=original, data=data, config=config,
        output_dir=OUTPUT_DIR, authorized=True,
        experiment_client_factory=lambda: tool_client,
        evaluation_client_factory=lambda: evaluation_client,
        run_agents=False,
    )
    final = result.state
    baseline = result.baseline_run
    if baseline is None or final.baseline_metrics is None or not Path(baseline.model_ref).is_file():
        raise AssertionError("The automatic loop did not save a measured baseline")
    if not final.experiment_history or not result.route_history:
        raise AssertionError("The automatic loop did not record experiments and routes")
    if final.current_experiment > 2 or len(final.experiment_history) > final.current_experiment:
        raise AssertionError("The loop exceeded its explicit attempt budget")
    if not all(item.model_ref and Path(item.model_ref).is_file() for item in final.experiment_history):
        raise AssertionError("A completed candidate model is missing")
    if (
        not final.best_model_ref or not Path(final.best_model_ref).is_file()
        or final.best_validation_score is None or not final.final_report
    ):
        raise AssertionError("Best-model selection or verified final report is incomplete")
    if not all(
        Path(reference).with_name("metadata.json").is_file()
        for reference in (baseline.model_ref, *(
            item.model_ref for item in final.experiment_history if item.model_ref
        ))
    ):
        raise AssertionError("Saved model metadata is missing")
    source_unchanged = (
        original.get_config() == original_config
        and original.optimizer is original_optimizer
        and all(np.array_equal(before, after)
                for before, after in zip(original_weights, original.get_weights(), strict=True))
    )
    if not source_unchanged:
        raise AssertionError("The original model was modified or trained")
    pairs = [
        (final.messages[index], final.messages[index + 1])
        for index in range(len(final.messages) - 1)
        if isinstance(final.messages[index], AIMessage)
        and isinstance(final.messages[index + 1], ToolMessage)
    ]
    if len(pairs) < final.current_experiment or any(
        request.tool_calls[0]["id"] != response.tool_call_id for request, response in pairs
    ):
        raise AssertionError("Matched LangChain experiment tool messages were not retained")

    print("TASK 16 — AUTOMATIC IMPROVEMENT LOOP")
    if args.random_search:
        print(f"Offline random-parameter comparison: learning rate={learning_rate:.8g}; dropout={dropout:.8g}.")
    print("LLM choices and research/diagnosis are scripted local fixtures; model training is real.")
    if args.weak_baseline:
        print("Weak-baseline mode: initial Adam learning rate intentionally set to 0.00001.")
    print(f"Dataset: sklearn digits; {len(data.x_train)} train / {len(data.x_val)} validation; seed={args.seed}")
    print(f"Objective: {objective.direction} {objective.metric_name}; maximum attempts={state.max_experiments}")
    print(f"Baseline: validation accuracy={baseline.metrics.validation_accuracy}; saved={baseline.model_ref}")
    baseline_score = baseline.metrics.validation_accuracy
    tested = {item.experiment_number: item.proposal.kind for item in final.attempted_modifications}
    for record in final.experiment_history:
        score = record.validation_metrics.validation_accuracy
        kind = tested[record.experiment_number]
        difference = score - baseline_score
        print(f"Experiment {record.experiment_number}: {kind}; validation accuracy={score}; delta={difference:+.6f}; saved={record.model_ref}")
    for route in result.route_history:
        print(f"Routing: {route}")
    print(f"Final: attempts={final.current_experiment}; completed={len(final.experiment_history)}; failed={len(final.failed_experiments)}")
    print(f"Best model: {final.best_model_ref}; best validation accuracy={final.best_validation_score}")
    print(f"Stop reason: {final.routing_reason}")
    print("Verified final report:", final.final_report)
    print(f"Original source model unchanged: {source_unchanged}")
    print("No live Gemini call or dataset download occurred.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
