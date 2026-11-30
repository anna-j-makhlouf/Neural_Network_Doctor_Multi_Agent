"""Controlled REAL four-agent + Keras experiments, using the existing project.

Run from the repository root with: python scripts/live_doctor_4_agents.py --live
Requires a cached Chroma index, cached local embeddings, and GOOGLE_API_KEY in .env.
Creates only local artifacts; does not modify production source files.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from pathlib import Path
from uuid import uuid4

import numpy as np
import tensorflow as tf
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from pydantic import BaseModel
from langgraph.checkpoint.memory import InMemorySaver
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from neural_network_doctor.graph.improvement_loop import invoke_improvement_loop
from neural_network_doctor.graph.experiments import blocking_errors
from neural_network_doctor.graph.message_inspection import _preview
from neural_network_doctor.graph.memory import thread_config
from neural_network_doctor.graph.state import DoctorState, OptimizationObjective
from neural_network_doctor.rag.embeddings import (
    DEFAULT_EMBEDDING_MODEL,
    LocalSentenceTransformerEmbeddings,
)
from neural_network_doctor.rag.retrieval import DiagnosisRetriever
from neural_network_doctor.rag.store import ResearchVectorStore
from neural_network_doctor.tools.model_inspection import inspect_model
from neural_network_doctor.tools.model_training import TrainingConfig
from neural_network_doctor.tools.training_data import TrainingDataError, prepare_training_data, verify_disjoint_feature_rows
from neural_network_doctor.tools.user_inputs import InputError, load_model_template, load_numpy_dataset
from neural_network_doctor.utils.gemini import create_gemini_client, load_gemini_config

SEED = 42
MAX_GEMINI_INVOCATIONS = 6


class InvocationMeter:
    """Count and cap direct model invocations across all agent factories."""

    def __init__(self, limit: int, *, inspect_execution: bool = False):
        self.limit = limit
        self.count = 0
        self.roles: list[str] = []
        self.failures: list[str] = []
        self.inspect_execution = inspect_execution
        self.messages: list[dict] = []
        self.attempts_used = 0

    def record(self, role: str, direction: str, value: object, *, iteration: int | str | None = None) -> None:
        if not self.inspect_execution:
            return
        values = value if isinstance(value, (list, tuple)) else [value]
        for item in values:
            if isinstance(item, BaseMessage):
                content, _, truncated = _preview(item.content, 4000)
                record = {"agent": role, "direction": direction, "type": type(item).__name__,
                          "id": item.id, "content": content, "truncated": truncated}
                if isinstance(item, AIMessage):
                    record["tool_calls"] = _preview(item.tool_calls, 4000)[0]
                if isinstance(item, ToolMessage):
                    record.update(tool_name=item.name, tool_call_id=item.tool_call_id)
            elif isinstance(item, BaseModel):
                record = {"agent": role, "direction": direction, "type": "parsed structured output",
                          "schema": type(item).__name__, "content": _preview(item.model_dump(mode="json"), 4000)[0],
                          "raw_message": "unavailable from existing structured-output interface"}
            else:
                continue
            record["iteration"] = iteration if iteration is not None else (self.attempts_used if role == "evaluation" else self.attempts_used + 1)
            self.messages.append(record)

    def invoke(self, runnable, role: str, *args, **kwargs):
        if self.count >= self.limit:
            raise RuntimeError("Gemini invocation budget exhausted; no further call was made.")
        self.count += 1
        self.roles.append(role)
        try:
            if args:
                self.record(role, "input", args[0])
            result = runnable.invoke(*args, **kwargs)
            self.record(role, "output", result)
            return result
        except Exception as error:
            self.failures.append(f"{role}: {type(error).__name__}")
            raise


class MeteredRunnable:
    def __init__(self, wrapped, meter: InvocationMeter, role: str):
        self.wrapped, self.meter, self.role = wrapped, meter, role

    def invoke(self, *args, **kwargs):
        return self.meter.invoke(self.wrapped, self.role, *args, **kwargs)


class MeteredClient:
    """Expose the exact methods used by our workflow nodes."""

    def __init__(self, inner, meter: InvocationMeter, role: str):
        self.inner, self.meter, self.role = inner, meter, role

    def with_structured_output(self, *args, **kwargs):
        return MeteredRunnable(
            self.inner.with_structured_output(*args, **kwargs), self.meter, self.role
        )

    def bind_tools(self, *args, **kwargs):
        return MeteredRunnable(self.inner.bind_tools(*args, **kwargs), self.meter, self.role)

    def invoke(self, *args, **kwargs):
        return self.meter.invoke(self.inner, self.role, *args, **kwargs)


def artifact_details(model_ref: str | None, output_dir: Path) -> dict:
    """Read bounded metadata only from this run's own artifact directory."""
    if not model_ref:
        return {}
    path = Path(model_ref).resolve()
    if not path.is_relative_to(output_dir.resolve()) or path.name != "model.keras":
        return {}
    try:
        metadata = path.with_name("metadata.json").resolve()
        if not metadata.is_relative_to(output_dir.resolve()) or metadata.stat().st_size > 100_000:
            return {}
        data = json.loads(metadata.read_text(encoding="utf-8"))
        return {key: data.get(key) for key in (
            "parameter_count", "elapsed_seconds", "training_history", "modification",
            "epochs_completed", "batch_size", "seed", "parent_model_ref", "active_early_stopping",
            "compilation", "trained_weights_reused",
        )}
    except (OSError, ValueError, TypeError, AttributeError, RuntimeError):
        return {}


def digits_split_indices(labels: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Hold out a deterministic test set before any training or selection."""
    development, held_out = train_test_split(
        np.arange(len(labels)), test_size=0.2, random_state=seed, stratify=labels,
    )
    return development, held_out


PRESETS = ("slow", "unstable", "narrow", "regularized", "overfit", "healthy")


def make_source_model(seed: int = SEED, preset: str = "slow") -> tf.keras.Sequential:
    configurations = {
        "slow": (32, 16, 0.00001, 0.0),
        "unstable": (32, 16, 0.09, 0.0),
        "narrow": (4, 4, 0.001, 0.0),
        "regularized": (32, 16, 0.001, 0.65),
        "overfit": (256, 128, 0.001, 0.0),
        "healthy": (32, 16, 0.001, 0.0),
    }
    if preset not in configurations:
        raise ValueError("Unknown digits preset")
    first, second, rate, dropout = configurations[preset]
    tf.keras.utils.set_random_seed(seed)
    layers = [tf.keras.Input(shape=(64,), dtype="float32"), tf.keras.layers.Dense(first, activation="relu")]
    if dropout:
        layers.append(tf.keras.layers.Dropout(dropout))
    layers.extend([tf.keras.layers.Dense(second, activation="relu"), tf.keras.layers.Dense(10, activation="softmax")])
    model = tf.keras.Sequential(layers, name="digits_live_doctor_source")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", help="Explicitly allow Gemini and the configured candidate budget"
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-experiments", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--preset", choices=PRESETS, default="slow", help="Digits model configuration; ignored for uploaded models.")
    parser.add_argument("--objective", choices=("validation_accuracy", "validation_loss"), default="validation_accuracy")
    parser.add_argument("--run-id", help="Unique lowercase hexadecimal run identifier")
    parser.add_argument("--model-file", type=Path, help="Supported .keras template")
    parser.add_argument("--dataset-file", type=Path, help="NPZ with numeric x and integer y")
    parser.add_argument("--inspect-execution", action="store_true", help="Save redacted message previews and checkpoint history; contains investigation context.")
    args = parser.parse_args()
    if not 0 <= args.seed <= 2**31 - 1 or not 1 <= args.epochs <= 20 or not 1 <= args.batch_size <= 256:
        parser.error("seed must be nonnegative, epochs 1–20, and batch size 1–256")
    if args.run_id is not None and not re.fullmatch(r"[0-9a-f]{12,32}", args.run_id):
        parser.error("run ID must contain 12–32 lowercase hexadecimal characters")
    if (args.model_file is None) != (args.dataset_file is None):
        parser.error("model and dataset files must be supplied together")
    if not args.live:
        print("No API calls or training. Re-run with --live to authorize one real test.")
        return 0

    output_dir = Path("artifacts/live_doctor_runs") / (args.run_id or uuid4().hex[:12])
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise RuntimeError("Run ID already exists; refusing to reuse its artifact directory.") from None

    # The installed Gemini adapter maps retry_count=0 to one SDK attempt.
    os.environ["GEMINI_MAX_RETRIES"] = "0"
    os.environ["DOCTOR_VALIDATION_DEBUG"] = "1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    # All failure-prone API/RAG configuration checks happen before training or calls.
    gemini_config = load_gemini_config()
    embeddings = LocalSentenceTransformerEmbeddings()
    # The expanded collection is built explicitly and does not overwrite the old index.
    store = ResearchVectorStore(
        embeddings,
        model_id=DEFAULT_EMBEDDING_MODEL,
        dimension=embeddings.dimension,
        collection_name="doctor_research_expanded",
    )
    if store.count() == 0:
        raise RuntimeError("Expanded RAG collection is empty. Run scripts/demo_rag.py --real-local --expanded first.")
    retriever = DiagnosisRetriever(store)
    print(f"Local RAG: {store.count()} cached chunks in doctor_research_expanded; no downloads requested")
    invocation_limit = MAX_GEMINI_INVOCATIONS * args.max_experiments
    print(f"Gemini model: {gemini_config.model}; retries: 0; max invocations: {invocation_limit}")

    if args.model_file is not None:
        try:
            source = load_model_template(args.model_file)
            features, labels = load_numpy_dataset(args.dataset_file)
        except InputError as error:
            print(f"Input error: {error}")
            return 2
        dataset_ref = "user-npz-v1"
        dataset_summary = "User-supplied numeric classification data; fixed validation and held-out test splits."
    else:
        digits = load_digits()
        features = digits.data.astype("float32") / 16.0
        labels = digits.target.astype("int64")
        source = make_source_model(args.seed, args.preset)
        dataset_ref = "sklearn-digits-v1"
        dataset_summary = ("scikit-learn digits, 10 handwritten-digit classes, 64 numerical features; "
                           "pixel intensities are divided by 16 to scale them to [0, 1]; "
                           "fixed validation split and separate held-out test set")
    try:
        dev_indices, test_indices = digits_split_indices(labels, args.seed)
    except ValueError:
        print("Input error: each class needs enough examples for a stratified test split.")
        return 2
    if args.model_file is None and args.preset == "overfit":
        dev_indices, _ = train_test_split(dev_indices, train_size=100, random_state=args.seed,
                                          stratify=labels[dev_indices])
    x_dev, x_test = features[dev_indices], features[test_indices]
    y_dev, y_test = labels[dev_indices], labels[test_indices]
    try:
        verify_disjoint_feature_rows(x_dev, x_test)
        data = prepare_training_data(
            x_dev, y_dev, seed=args.seed, validation_fraction=0.2, dataset_ref=dataset_ref,
        )
    except TrainingDataError as error:
        print(f"Input error: {error}")
        return 2
    objective = OptimizationObjective(
        metric_name=args.objective,
        direction="maximize" if args.objective == "validation_accuracy" else "minimize",
    )
    original_weights = [weight.copy() for weight in source.get_weights()]
    initial = DoctorState(
        model_ref="in-memory-digits-source",
        architecture_summary=inspect_model(source).architecture_summary,
        dataset_ref=data.dataset_ref,
        dataset_summary=dataset_summary,
        optimization_objective=objective,
        max_experiments=args.max_experiments,
    )
    training = TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        dataset_ref=data.dataset_ref,
        validation_split_ref=data.validation_split_ref,
        objective=objective,
        initialization="from_scratch",
        shuffle=False,
        deterministic=False,
    )
    meter = InvocationMeter(invocation_limit, inspect_execution=args.inspect_execution)

    def client(role: str):
        return MeteredClient(create_gemini_client(gemini_config), meter, role)

    print("Starting LIVE Diagnosis → Research/tool → Modification → Experiment/tool → Evaluation")
    print(f"No mocked agent decisions. At most {args.max_experiments} candidates. This test uses Gemini API quota.")
    def report_event(event: str) -> None:
        match = re.search(r"attempts used: (\d+)", event)
        if match:
            meter.attempts_used = int(match.group(1))
        print(f"Event: {event}", flush=True)

    outcome = invoke_improvement_loop(
        initial,
        source_model=source,
        data=data,
        config=training,
        output_dir=output_dir,
        authorized=True,
        run_agents=True,
        diagnosis_client_factory=lambda: client("diagnosis"),
        research_client_factory=lambda: client("research"),
        modification_client_factory=lambda: client("modification"),
        experiment_client_factory=lambda: client("experiment-tool-selection"),
        evaluation_client_factory=lambda: client("evaluation"),
        research_retriever=retriever,
        research_tool_calling=True,
        on_event=report_event,
        checkpointer=InMemorySaver(), thread_id=output_dir.name,
    )
    state = outcome.state
    if args.inspect_execution:
        for message in state.messages:
            if isinstance(message, ToolMessage) and message.name == "run_verified_experiment":
                try:
                    number = json.loads(message.content).get("experiment_number")
                except (TypeError, ValueError, AttributeError):
                    number = None
                meter.record("experiment-tool-selection", "tool response", message,
                             iteration=number if type(number) is int else "unavailable")
    checkpoint_history = []
    if args.inspect_execution and outcome.checkpoint_graph is not None:
        try:
            for snapshot in reversed(list(outcome.checkpoint_graph.get_state_history(thread_config(outcome.thread_id)))):
                values = snapshot.values
                if not isinstance(values, dict):
                    continue
                checkpoint_history.append({
                    "stage": values.get("stage"),
                    "diagnosis_count": len(values.get("diagnosis_findings") or []),
                    "research_count": len(values.get("research_evidence") or []),
                    "proposal_count": len(values.get("proposed_modifications") or []),
                    "attempted_count": len(values.get("attempted_modifications") or []),
                    "experiment_count": values.get("current_experiment", 0),
                    "completed_experiments": len(values.get("experiment_history") or []),
                    "remaining_budget": max(0, values.get("max_experiments", 0) - values.get("current_experiment", 0)),
                    "best_model_ref": values.get("best_model_ref"),
                    "best_score": values.get("best_validation_score"),
                    "routing_decision": values.get("routing_decision"),
                    "routing_reason": values.get("routing_reason"),
                })
        except Exception:
            print("Checkpoint history inspection was unavailable.")
        print(f"Recorded {len(meter.messages)} message previews and {len(checkpoint_history)} in-memory checkpoints.")
    final_test_metrics = None
    if state.best_model_ref and Path(state.best_model_ref).is_file():
        try:
            print("Event: final held-out evaluation started", flush=True)
            winning_model = tf.keras.models.load_model(state.best_model_ref)
            test_results = winning_model.evaluate(x_test, y_test, return_dict=True, verbose=0)
            final_test_metrics = {key: float(value) for key, value in test_results.items()}
            if not all(math.isfinite(value) for value in final_test_metrics.values()):
                raise ValueError("Nonfinite test metric")
            print("Event: final held-out evaluation finished", flush=True)
        except Exception:
            final_test_metrics = None
            print("Final held-out evaluation failed; no test score was recorded.")
    print("\n=== LIVE FOUR-AGENT RESULTS ===")
    print(f"Gemini invocation attempts: {meter.count}/{meter.limit}; roles: {meter.roles}")
    print(f"Invocation exception classes: {meter.failures}")
    print(f"Diagnosis findings: {len(state.diagnosis_findings)}")
    for item in state.diagnosis_findings:
        print(f"  Diagnosis: {item.issue} [{item.certainty}]")
    print(f"Research evidence records: {len(state.research_evidence)}")
    for item in state.research_evidence:
        print(f"  Research source: {item.source}")
    print(f"Validated modification proposals: {len(state.proposed_modifications)}")
    for item in state.proposed_modifications:
        print(f"  Proposal: {item.kind} {item.parameters}")
    print(f"Attempts started: {state.current_experiment}; completed: {len(state.experiment_history)}")
    print(f"Failed attempts: {len(state.failed_experiments)}")
    print(f"Actual experimental tool calls recorded: {len(outcome.attempts)}")
    print(f"Baseline validation accuracy: {getattr(state.baseline_metrics, 'validation_accuracy', None)}")
    for item in state.experiment_history:
        print(f"Candidate {item.experiment_number} validation accuracy: {item.validation_metrics.validation_accuracy}")
    print(f"Evaluation decision: {state.evaluation_decision}; summary: {state.evaluation_summary}")
    print(f"Final best model reference: {state.best_model_ref}")
    print(f"Final held-out test metrics: {final_test_metrics}")
    print(f"Routing: {state.routing_decision}; reason: {state.routing_reason}")
    print(f"Original source model unchanged: {all(np.array_equal(a, b) for a,b in zip(original_weights, source.get_weights(), strict=True))}")
    print(f"Saved output directory: {output_dir}")
    print("Checkpointing: in-memory for the lifetime of this runner process")
    print(f"Errors (sanitized): {state.errors}")
    print(f"Warnings (sanitized): {state.warnings}")
    evaluation_ok = (
        "evaluation" in meter.roles
        and state.evaluation_summary is not None
        and state.evaluation_summary != "Verified comparison recorded; Gemini interpretation unavailable."
        and not any(error.startswith("Evaluation:") for error in state.errors)
    )
    workflow_completed = bool(
        state.diagnosis_findings and state.research_evidence and state.proposed_modifications
        and state.experiment_history and evaluation_ok and not blocking_errors(state)
    )
    payload = {
        "run_id": output_dir.name,
        "workflow_completed": workflow_completed,
        "configuration": {"seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
                          "max_experiments": args.max_experiments, "max_invocations": invocation_limit,
                          "preset": args.preset if args.model_file is None else None},
        "baseline_accuracy": getattr(state.baseline_metrics, "validation_accuracy", None),
        "baseline_learning_rate": state.baseline_learning_rate,
        "dataset_ref": state.dataset_ref,
        "build_on_best": state.build_on_best,
        "objective": objective.model_dump(mode="json"),
        "baseline_score": getattr(state.baseline_metrics, objective.metric_name, None),
        "diagnoses": [item.model_dump(mode="json") for item in state.diagnosis_findings],
        "agent_history": outcome.agent_history,
        "inspected_messages": meter.messages,
        "checkpoint_history": checkpoint_history,
        "research": [item.model_dump(mode="json") for item in state.research_evidence],
        "proposals": [item.model_dump(mode="json") for item in state.proposed_modifications],
        "experiments": [item.model_dump(mode="json") for item in state.experiment_history],
        "failed_experiments": [item.model_dump(mode="json") for item in state.failed_experiments],
        "best_model": state.best_model_ref,
        "best_score": state.best_validation_score,
        "final_test_metrics": final_test_metrics,
        "decision": state.evaluation_decision,
        "evaluation_summary": state.evaluation_summary,
        "final_report": state.final_report,
        "evaluation_findings": state.evaluation_findings,
        "stop_reason": state.routing_reason,
        "errors": state.errors,
        "api_attempts": meter.count,
        "baseline_details": artifact_details(outcome.baseline_run.model_ref, output_dir)
        if outcome.baseline_run is not None else {},
        "candidate_details": {
            str(item.experiment_number): artifact_details(item.model_ref, output_dir)
            for item in state.experiment_history
        },
        "tool_trace": [
            {"type": "request", "calls": message.tool_calls}
            if isinstance(message, AIMessage) else
            {"type": "response", "tool": message.name, "call_id": message.tool_call_id,
             "content": message.content}
            for message in state.messages
            if (isinstance(message, AIMessage) and message.tool_calls)
            or isinstance(message, ToolMessage)
        ],
    }
    serialized = json.dumps(payload, allow_nan=False)
    try:
        if len(serialized.encode("utf-8")) > 1_000_000:
            raise ValueError("Summary too large")
        with (output_dir / "run_summary.json").open("x", encoding="utf-8") as summary_file:
            summary_file.write(serialized)
        print(f"Saved run summary: {output_dir / 'run_summary.json'}")
    except (OSError, ValueError):
        print("Run summary could not be saved; measurements remain in model artifacts.")
    print("Result JSON: " + serialized, flush=True)
    print("Final report:")
    print(state.final_report or "(no report)")
    if not state.diagnosis_findings or not state.research_evidence or not state.proposed_modifications or not state.experiment_history:
        print("INCOMPLETE: one or more live-agent stages did not yield a verified experiment.")
        return 2
    # The Evaluation node preserves verified Python comparisons and supplies a
    # fallback summary when Gemini fails. A nonempty fallback summary, or merely
    # appearing in meter.roles, does NOT prove successful live evaluation.
    if not evaluation_ok:
        print(
            "PARTIAL SUCCESS: Gemini-driven diagnosis, RAG, modification and real "
            "training completed, but live Evaluation did not return an accepted result."
        )
        return 2
    if blocking_errors(state):
        print("INCOMPLETE: workflow reported blocking errors despite a candidate measurement.")
        return 2
    print("COMPLETE: all four Gemini agents produced validated results and real candidate training completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
