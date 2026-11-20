"""Show one mocked Modification tool request executing a real Keras experiment.

The LLM's choice is scripted; the approved LangChain tool performs actual local
TensorFlow training, evaluation, and artifact persistence. No API call occurs.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
from langchain_core.messages import AIMessage, ToolMessage
from sklearn.datasets import load_digits

from neural_network_doctor.graph.experiment_tool_workflow import invoke_experiment_tool_session
from neural_network_doctor.graph.state import OptimizationObjective
from neural_network_doctor.tools.agent_tools import build_agent_tool_registry
from neural_network_doctor.tools.experiment_tool import ExperimentToolContext
from neural_network_doctor.tools.model_training import TrainingConfig
from neural_network_doctor.tools.training_data import prepare_training_data

if __package__:
    from scripts.demo_training import source_model, validated_state
else:
    from demo_training import source_model, validated_state


SEED = 42
OUTPUT_DIR = Path("artifacts/task14_5_demo")
CALL_ID = "offline_experiment_001"


def main() -> int:
    digits = load_digits()
    data = prepare_training_data(
        digits.data.astype("float32") / 16.0,
        digits.target.astype("int64"),
        seed=SEED, validation_fraction=0.2,
        dataset_ref="sklearn-digits-v1",
    )
    objective = OptimizationObjective(metric_name="validation_accuracy", direction="maximize")
    original = source_model()
    original_config = original.get_config()
    original_weights = [item.copy() for item in original.get_weights()]
    original_optimizer = original.optimizer
    state = validated_state(original, objective, data.dataset_ref)
    config = TrainingConfig(
        epochs=2, batch_size=32, seed=SEED,
        dataset_ref=data.dataset_ref,
        validation_split_ref=data.validation_split_ref,
        objective=objective, initialization="from_scratch",
        shuffle=False, deterministic=False,
    )
    context = ExperimentToolContext(
        state=state, source_model=original, data=data,
        config=config, output_dir=OUTPUT_DIR,
    )
    registry = build_agent_tool_registry(
        state, lambda _state: (), experiment_context=context,
    )
    modification_tools = [item.name for item in registry["modification"]]
    if modification_tools != ["run_verified_experiment"]:
        print("The Modification Agent did not receive the expected single tool.")
        return 1

    client = MagicMock()
    client.bind_tools.return_value.invoke.return_value = AIMessage(
        content=[],
        tool_calls=[{
            "name": "run_verified_experiment",
            "args": {"proposal_index": 0},
            "id": CALL_ID,
            "type": "tool_call",
        }],
    )
    session = invoke_experiment_tool_session(
        context, client_factory=lambda: client, enabled=True,
    )
    request = session.request
    tool_message = session.tool_message
    outcome = session.outcome
    if (
        not isinstance(request, AIMessage)
        or len(request.tool_calls) != 1
        or request.tool_calls[0]["id"] != CALL_ID
        or request.tool_calls[0]["args"] != {"proposal_index": 0}
        or not isinstance(tool_message, ToolMessage)
        or tool_message.tool_call_id != CALL_ID
        or tool_message.name != "run_verified_experiment"
        or outcome is None
        or outcome.candidate is None
        or outcome.assessment is None
        or outcome.error is not None
    ):
        print("The tool request or real training outcome was incomplete.")
        return 1
    if (
        len(session.state.experiment_history) != 1
        or session.state.current_experiment != 1
        or not any(message is request or message == request for message in session.state.messages)
        or not any(message is tool_message or message == tool_message for message in session.state.messages)
    ):
        print("The validated state did not record one matched tool exchange and experiment.")
        return 1
    try:
        payload = json.loads(tool_message.content)
    except (TypeError, ValueError):
        print("The LangChain tool did not return JSON.")
        return 1
    baseline = outcome.baseline
    candidate = outcome.candidate
    comparison = outcome.assessment.comparisons[0]
    if (
        payload.get("status") != "completed"
        or payload.get("experiment_number") != 1
        or payload.get("modification") != state.proposed_modifications[0].kind
        or payload.get("baseline_validation_accuracy") != baseline.metrics.validation_accuracy
        or payload.get("baseline_validation_loss") != baseline.metrics.validation_loss
        or payload.get("candidate_validation_accuracy") != candidate.metrics.validation_accuracy
        or payload.get("candidate_validation_loss") != candidate.metrics.validation_loss
        or payload.get("outcome") != comparison.outcome
        or payload.get("attempts_remaining") != state.max_experiments - 1
        or str(OUTPUT_DIR.resolve()) in tool_message.content
        or "model_ref" in payload
    ):
        print("The tool message did not match Python's measured result or leaked a path.")
        return 1
    saved_paths = (Path(baseline.model_ref), Path(candidate.model_ref))
    if not all(path.is_file() and path.with_name("metadata.json").is_file() for path in saved_paths):
        print("The real model or metadata artifacts were not saved.")
        return 1
    unchanged = (
        original.get_config() == original_config
        and original.optimizer is original_optimizer
        and len(original.get_weights()) == len(original_weights)
        and all(np.array_equal(before, after) for before, after in
                zip(original_weights, original.get_weights(), strict=True))
    )
    if not unchanged:
        print("The original source model changed.")
        return 1

    print("Task 14.5: controlled experiment LangChain tool")
    print("Mode: mocked Modification Agent request; real offline TensorFlow training")
    print("Modification tool permission:", modification_tools)
    print(f"AIMessage.tool_calls: {request.tool_calls[0]['name']} id={CALL_ID} args={{'proposal_index': 0}}")
    print(f"ToolMessage: {tool_message.name} tool_call_id={tool_message.tool_call_id}")
    print("ToolMessage JSON:", json.dumps(payload, sort_keys=True))
    print(f"Split: {len(data.x_train)} train / {len(data.x_val)} validation; seed={SEED}")
    print(f"Baseline actual epochs: {baseline.epochs_completed}; validation accuracy={baseline.metrics.validation_accuracy}; validation loss={baseline.metrics.validation_loss}")
    print(f"Candidate actual epochs: {candidate.epochs_completed}; validation accuracy={candidate.metrics.validation_accuracy}; validation loss={candidate.metrics.validation_loss}")
    print(f"Python-computed comparison: {comparison.outcome}; difference={comparison.difference_from_baseline}")
    print(f"Completed experiments: {len(session.state.experiment_history)}; attempts started: {session.state.current_experiment}")
    print(f"Baseline model: {baseline.model_ref}")
    print(f"Candidate model: {candidate.model_ref}")
    print("Original source model unchanged:", unchanged)
    print("No Gemini request or dataset download occurred.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
