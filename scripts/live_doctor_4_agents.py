"""Controlled REAL four-agent + Keras experiments, using the existing project.

Run from the repository root with: python scripts/live_doctor_4_agents.py --live
Requires a cached Chroma index, cached local embeddings, and GOOGLE_API_KEY in .env.
Creates only local artifacts; does not modify production source files.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
import logging
import math
import os
import re
import time
from pathlib import Path
from uuid import uuid4

import numpy as np
import tensorflow as tf
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from pydantic import BaseModel
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

from neural_network_doctor.graph.improvement_loop import invoke_improvement_loop
from neural_network_doctor.graph.experiments import blocking_errors
from neural_network_doctor.graph.message_inspection import _preview
from neural_network_doctor.graph.followup import FollowUpError, ask_followup, build_followup_graph
from neural_network_doctor.graph.memory import make_checkpointer, thread_config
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
from neural_network_doctor.utils.gemini import SDK_RETRY_LOGGER, create_gemini_client, load_gemini_config

SEED = 42
MAX_GEMINI_INVOCATIONS = 6
MAX_CLI_FOLLOWUPS = 3


CONSOLE_PREVIEW_CHARS = 240
RAW_KEYS = frozenset(("raw", "parsed", "parsing_error"))


def portable_paths(value: object, root: Path) -> object:
    """Rewrite absolute paths under ``root`` as root-relative (recursively).

    Artifacts are saved with absolute, canonical paths (required by the safe
    reload checks); outputs use repo-relative paths so summaries are portable
    and do not contain the local user's home directory.
    """
    prefix = str(root.resolve()) + os.sep
    if isinstance(value, str):
        return value.replace(prefix, "")
    if isinstance(value, dict):
        return {key: portable_paths(item, root) for key, item in value.items()}
    if isinstance(value, list):
        return [portable_paths(item, root) for item in value]
    return value


def message_text(item: BaseMessage) -> object:
    """Readable content: for AI messages, the text blocks rather than provider
    metadata such as Gemini thought signatures; other messages as stored."""
    if isinstance(item, AIMessage):
        text = item.text
        if not isinstance(text, str) and callable(text):
            text = text()
        if isinstance(text, str) and text:
            return text
    return item.content


def message_kind(item: BaseMessage) -> str:
    """Name the LangChain message type and, for AI messages, its role."""
    if isinstance(item, AIMessage):
        return "AIMessage[tool-call request]" if item.tool_calls else "AIMessage[response]"
    if isinstance(item, ToolMessage):
        return "ToolMessage[tool result]"
    return type(item).__name__


class EventLog:
    """Append-only typed JSON lines (``events.jsonl``) for one run.

    A machine-readable trace of stages, LLM calls, tool results and follow-ups.
    Content previews are never written here, only metadata. Logging failures
    are ignored: they must not change a measured run.
    """

    def __init__(self, path: Path | None = None):
        self.path = path
        self.started = time.monotonic()

    def write(self, event_kind: str, /, **fields: object) -> None:
        if self.path is None:
            return
        try:
            # Reserved keys last: a field can never overwrite the event type or time.
            record = {**fields, "t": round(time.monotonic() - self.started, 3), "kind": event_kind}
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, default=str) + "\n")
        except Exception:
            pass  # display/trace only: never affects the measured run


class InvocationMeter:
    """Count and cap direct model invocations across all agent factories.

    Every new message is printed to the console as it happens (unless
    ``print_messages=False``), so a run shows the actual System, Human,
    AI tool-call, AI response and Tool messages during execution. Saving the
    bounded previews to the run summary remains opt-in (``inspect_execution``).
    """

    def __init__(self, limit: int, *, inspect_execution: bool = False, print_messages: bool = False,
                 events: EventLog | None = None):
        self.events = events or EventLog()
        self.limit = limit
        self.count = 0
        self.roles: list[str] = []
        self.failures: list[str] = []
        self.inspect_execution = inspect_execution
        self.print_messages = print_messages
        self.messages: list[dict] = []
        self.attempts_used = 0
        self.token_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        self._shown: list[object] = []  # strong references: identity-based de-duplication

    def _iteration(self, role: str, iteration: int | str | None) -> int | str:
        if iteration is not None:
            return iteration
        if role == "explainer":
            return "follow-up"
        return self.attempts_used if role == "evaluation" else self.attempts_used + 1

    def _print(self, role: str, direction: str, item: object, iteration: int | str) -> None:
        if not self.print_messages or any(item is seen for seen in self._shown):
            return
        self._shown.append(item)
        if isinstance(item, BaseMessage):
            preview, chars, _ = _preview(message_text(item), CONSOLE_PREVIEW_CHARS)
            line = f"[MSG] {role} · iteration {iteration} · {direction} · {message_kind(item)}"
            if item.id:
                line += f" · id={item.id}"
            line += f" · {chars} chars · {preview!r}"
            if isinstance(item, AIMessage):
                for call in item.tool_calls:
                    args = _preview(call.get("args"), 200)[0]
                    line += f"\n      tool_call → {call.get('name')}({args}) call_id={call.get('id')}"
                if item.usage_metadata:
                    usage = item.usage_metadata
                    line += (f"\n      usage: input={usage.get('input_tokens')} "
                             f"output={usage.get('output_tokens')} total={usage.get('total_tokens')}")
            if isinstance(item, ToolMessage):
                line += f"\n      answers call_id={item.tool_call_id} from tool {item.name}"
        else:
            preview = _preview(item.model_dump(mode="json"), CONSOLE_PREVIEW_CHARS)[0]
            line = (f"[MSG] {role} · iteration {iteration} · {direction} · "
                    f"parsed {type(item).__name__} (Pydantic structured output) · {preview!r}")
        print(line, flush=True)

    def record(self, role: str, direction: str, value: object, *, iteration: int | str | None = None) -> None:
        values = value if isinstance(value, (list, tuple)) else [value]
        current = self._iteration(role, iteration)
        for item in values:
            if not isinstance(item, (BaseMessage, BaseModel)):
                continue
            self._print(role, direction, item, current)
            if not self.inspect_execution:
                continue
            if isinstance(item, BaseMessage):
                content, _, truncated = _preview(message_text(item), 4000)
                record = {"agent": role, "direction": direction, "type": type(item).__name__,
                          "kind": message_kind(item),
                          "id": item.id, "content": content, "truncated": truncated}
                if isinstance(item, AIMessage):
                    record["tool_calls"] = _preview(item.tool_calls, 4000)[0]
                    if item.usage_metadata:
                        record["usage"] = dict(item.usage_metadata)
                if isinstance(item, ToolMessage):
                    record.update(tool_name=item.name, tool_call_id=item.tool_call_id)
            else:
                record = {"agent": role, "direction": direction, "type": "parsed structured output",
                          "schema": type(item).__name__, "content": _preview(item.model_dump(mode="json"), 4000)[0]}
            record["iteration"] = current
            self.messages.append(record)

    def _count_tokens(self, message: object) -> None:
        usage = getattr(message, "usage_metadata", None)
        if isinstance(usage, dict):
            for key in self.token_usage:
                value = usage.get(key)
                if isinstance(value, int):
                    self.token_usage[key] += value

    def invoke(self, runnable, role: str, *args, unwrap_raw: bool = False, **kwargs):
        if self.count >= self.limit:
            raise RuntimeError("Gemini invocation budget exhausted; no further call was made.")
        self.count += 1
        self.roles.append(role)
        started = time.monotonic()
        tokens_before = self.token_usage["total_tokens"]

        def log_success(kind: str) -> None:
            self.events.write(
                "llm_call", role=role, call=self.count, ok=True, response=kind,
                duration_ms=round(1000 * (time.monotonic() - started)),
                total_tokens=self.token_usage["total_tokens"] - tokens_before,
            )

        try:
            if args:
                self.record(role, "input", args[0])
            result = runnable.invoke(*args, **kwargs)
            if unwrap_raw and isinstance(result, dict) and set(result) == RAW_KEYS:
                # include_raw=True: show the provider's actual AIMessage, then
                # return exactly what a plain structured call would have.
                raw, parsed, error = result["raw"], result["parsed"], result["parsing_error"]
                self._count_tokens(raw)
                self.record(role, "output (raw)", raw)
                if error is not None:
                    raise error
                self.record(role, "output", parsed)
                log_success("structured output")
                return parsed
            self._count_tokens(result)
            self.record(role, "output", result)
            log_success(message_kind(result) if isinstance(result, BaseMessage) else "structured output")
            return result
        except Exception as error:
            self.failures.append(f"{role}: {type(error).__name__}")
            self.events.write("llm_call", role=role, call=self.count,
                              duration_ms=round(1000 * (time.monotonic() - started)),
                              ok=False, error=type(error).__name__)
            raise


class RetryCounter(logging.Handler):
    """Count SDK retry sleeps. Only the count is kept; log text is discarded.

    The Google GenAI SDK logs one INFO record (via tenacity's before_sleep_log)
    each time it waits before retrying a transient 408/429/5xx or connection
    error. These retries happen inside one metered invoke, so they do not
    consume the invocation budget, but they are reported for transparency.
    """

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.count = 0

    def emit(self, record: logging.LogRecord) -> None:
        if isinstance(record.msg, str) and record.msg.startswith("Retrying"):
            self.count += 1


def install_retry_counter() -> RetryCounter:
    counter = RetryCounter()
    sdk_logger = logging.getLogger(SDK_RETRY_LOGGER)
    sdk_logger.addHandler(counter)
    if sdk_logger.getEffectiveLevel() > logging.INFO:
        sdk_logger.setLevel(logging.INFO)
    # Keep SDK log text off the console; the handler above only counts.
    sdk_logger.propagate = False
    return counter


class MeteredRunnable:
    def __init__(self, wrapped, meter: InvocationMeter, role: str, *, unwrap_raw: bool = False):
        self.wrapped, self.meter, self.role, self.unwrap_raw = wrapped, meter, role, unwrap_raw

    def invoke(self, *args, **kwargs):
        return self.meter.invoke(self.wrapped, self.role, *args, unwrap_raw=self.unwrap_raw, **kwargs)


class MeteredClient:
    """Expose the exact methods used by our workflow nodes."""

    def __init__(self, inner, meter: InvocationMeter, role: str):
        self.inner, self.meter, self.role = inner, meter, role

    def with_structured_output(self, *args, **kwargs):
        # Request the raw AIMessage alongside the parsed schema so message types
        # and token usage are observable; MeteredRunnable returns only `parsed`.
        if kwargs.get("include_raw"):
            return MeteredRunnable(self.inner.with_structured_output(*args, **kwargs), self.meter, self.role)
        return MeteredRunnable(
            self.inner.with_structured_output(*args, **{**kwargs, "include_raw": True}),
            self.meter, self.role, unwrap_raw=True,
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


def redacted(text: str, limit: int = 600) -> str:
    """Bounded text with credential-like patterns removed, for the event log."""
    return _preview(text, limit)[0]


def stages_produced_experiment(state: DoctorState) -> bool:
    """True when diagnosis, research and a proposal led to a measured experiment.

    The latest round may legitimately end with no proposals (the Modification
    agent found nothing worth testing), so earlier attempts count as well.
    """
    return bool(
        state.diagnosis_findings and state.research_evidence
        and (state.proposed_modifications or state.attempted_modifications)
        and state.experiment_history
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--live", action="store_true", help="Explicitly allow Gemini and the configured candidate budget"
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-experiments", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--preset", choices=PRESETS, default="slow", help="Digits model configuration; ignored for uploaded models.")
    parser.add_argument("--objective", choices=("validation_accuracy", "validation_loss"), default="validation_accuracy")
    parser.add_argument("--run-id", help="Unique lowercase hexadecimal run identifier")
    parser.add_argument("--model-file", type=Path, help="Supported .keras template")
    parser.add_argument("--dataset-file", type=Path, help="NPZ with numeric x and integer y")
    parser.add_argument("--inspect-execution", action="store_true", help="Save redacted message previews and checkpoint history; contains investigation context.")
    parser.add_argument("--quiet-messages", action="store_true", help="Do not print LangChain messages to the console during execution.")
    parser.add_argument("--follow-up", action="append", default=[], metavar="QUESTION",
                        help="After the investigation, ask a question on the same checkpointed thread "
                             f"(repeatable, at most {MAX_CLI_FOLLOWUPS}; one Gemini call each).")
    parser.add_argument("--name", help="Optional readable investigation name (at most 60 characters).")
    parser.add_argument("--max-wall-seconds", type=int, default=1200,
                        help="Stop starting new agent/training steps after this many seconds (60-7200).")
    args = parser.parse_args()
    if not 60 <= args.max_wall_seconds <= 7200:
        parser.error("--max-wall-seconds must be between 60 and 7200")
    if len(args.follow_up) > MAX_CLI_FOLLOWUPS:
        parser.error(f"at most {MAX_CLI_FOLLOWUPS} follow-up questions")
    if not 0 <= args.seed <= 2**31 - 1 or not 1 <= args.epochs <= 20 or not 1 <= args.batch_size <= 256:
        parser.error("seed must be nonnegative, epochs 1–20, and batch size 1–256")
    if args.run_id is not None and not re.fullmatch(r"[0-9a-f]{12,32}", args.run_id):
        parser.error("run ID must contain 12–32 lowercase hexadecimal characters")
    if args.name is not None:
        args.name = " ".join(args.name.split())[:60] or None
        if args.name is not None and any(ord(char) < 32 or ord(char) == 127 for char in args.name):
            parser.error("--name must not contain control characters")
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
    # Started before any check so an early stop leaves its reason in the run folder.
    events = EventLog(output_dir / "events.jsonl")

    def stopped_early(stage: str, reason: str) -> int:
        """Print and record why the run ended before baseline training; exit code 2."""
        print(f"Input error: {reason}" if stage == "input validation" else reason)
        events.write("run_stopped", stage=stage, reason=redacted(reason))
        return 2

    # Transient 408/429/5xx errors are retried inside the SDK according to
    # GEMINI_MAX_RETRIES (0-2). Retries stay within one metered invocation.
    os.environ["DOCTOR_VALIDATION_DEBUG"] = "1"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

    # All failure-prone API/RAG configuration checks happen before training or calls.
    try:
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
    except Exception as error:
        events.write("run_stopped", stage="setup", reason=redacted(f"{type(error).__name__}: {error}"))
        raise
    retriever = DiagnosisRetriever(store)
    print(f"Local RAG: {store.count()} cached chunks in doctor_research_expanded; no downloads requested")
    invocation_limit = MAX_GEMINI_INVOCATIONS * args.max_experiments + len(args.follow_up)
    retry_counter = install_retry_counter()
    print(f"Gemini model: {gemini_config.model}; transient-error retries per call: "
          f"{getattr(gemini_config, 'retry_count', 'unavailable')}; client-side pacing: "
          f"{getattr(gemini_config, 'requests_per_minute', 'unavailable')} requests/minute; "
          f"max invocations: {invocation_limit}")

    if args.model_file is not None:
        try:
            source = load_model_template(args.model_file)
            features, labels = load_numpy_dataset(args.dataset_file)
        except InputError as error:
            return stopped_early("input validation", str(error))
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
        return stopped_early("input validation", "each class needs enough examples for a stratified test split.")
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
        return stopped_early("input validation", str(error))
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
    events.write("run_started", run_id=output_dir.name, model=getattr(gemini_config, "model", None),
                 max_experiments=args.max_experiments, objective=args.objective,
                 preset=args.preset if args.model_file is None else None)
    meter = InvocationMeter(invocation_limit, inspect_execution=args.inspect_execution,
                            print_messages=not args.quiet_messages, events=events)

    def client(role: str):
        return MeteredClient(create_gemini_client(gemini_config), meter, role)

    # One allow-listed MemorySaver shared by the investigation and its follow-ups.
    checkpointer = make_checkpointer()

    started_at = time.monotonic()
    print("Starting LIVE Diagnosis → Research/tool → Modification → Experiment/tool → Evaluation")
    print(f"No mocked agent decisions. At most {args.max_experiments} candidates. This test uses Gemini API quota.")
    def report_event(event: str) -> None:
        match = re.search(r"attempts used: (\d+)", event)
        if match:
            meter.attempts_used = int(match.group(1))
        events.write("stage", event=event)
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
        # Printed/recorded as the experiment tool returns, not after the run.
        on_message=lambda message, number: (
            events.write("tool_result", tool=message.name, call_id=message.tool_call_id, experiment=number),
            meter.record("experiment-tool-selection", "tool result", message, iteration=number),
        ),
        checkpointer=checkpointer, thread_id=output_dir.name,
        deadline=started_at + args.max_wall_seconds,
    )
    state = outcome.state
    follow_ups = []
    if args.follow_up:
        print("\n=== FOLLOW-UP ON THE SAME CHECKPOINTED THREAD ===", flush=True)
        followup_graph = build_followup_graph(checkpointer, lambda: client("explainer"))
        for question in args.follow_up:
            try:
                answered = ask_followup(followup_graph, outcome.thread_id, question)
            except FollowUpError as error:
                print(f"Follow-up not asked: {error}")
                continue
            print(f"Thread {outcome.thread_id}: checkpoints {answered.checkpoints_before} → "
                  f"{answered.checkpoints_after}; messages now {answered.message_count}; "
                  f"follow-up history sent to the model: {answered.history_messages_sent} message(s)")
            print(f"Q: {answered.question}\nA: {answered.answer or '(no answer; see warnings)'}", flush=True)
            follow_ups.append(dict(vars(answered)))
            events.write("follow_up", answered=answered.answer is not None,
                         checkpoints_before=answered.checkpoints_before,
                         checkpoints_after=answered.checkpoints_after)
        # Later summary fields (warnings, messages) include the follow-up turns.
        state = DoctorState.model_validate(followup_graph.get_state(thread_config(outcome.thread_id)).values)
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
    print(f"SDK retries after transient errors (within those invocations): {retry_counter.count}")
    print(f"Gemini token usage (reported by the API): {meter.token_usage}")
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
    print(f"Final best model reference: {portable_paths(state.best_model_ref, Path.cwd())}")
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
        stages_produced_experiment(state) and evaluation_ok and not blocking_errors(state)
    )
    payload = {
        "run_id": output_dir.name,
        "run_name": args.name,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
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
        "warnings": state.warnings,
        "api_attempts": meter.count,
        "api_retries": retry_counter.count,
        "token_usage": meter.token_usage,
        "follow_ups": follow_ups,
        "data_checks": state.data_checks.model_dump(mode="json") if state.data_checks is not None else None,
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
    events.write("run_finished", workflow_completed=workflow_completed, api_calls=meter.count,
                 retries=retry_counter.count, tokens=meter.token_usage.get("total_tokens"),
                 errors=len(state.errors), warnings=len(state.warnings))
    serialized = json.dumps(portable_paths(payload, Path.cwd()), allow_nan=False)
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
    print(portable_paths(state.final_report, Path.cwd()) or "(no report)")
    if not stages_produced_experiment(state):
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
