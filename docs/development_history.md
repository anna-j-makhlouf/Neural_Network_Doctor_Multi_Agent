# Development history (archived README)

> This is the original task-by-task README kept for reference. It is not the
> setup guide: see the top-level README.md. Statements here describe the system
> at the time each task was written and may be superseded.

> **Cleanup (2026-12-04):** the early graphs `graph/workflow.py` placeholder,
> `graph/nodes.py`, `graph/gemini_workflow.py` and `graph/integrated_workflow.py`
> were removed from the application. The placeholder and one-pass pipeline now
> live in `tests/placeholder_graph.py` and `tests/agent_chain.py`; the scripts
> `demo_graph.py`, `demo_gemini.py`, `demo_integrated.py` and `demo_tool_calling.py`
> were deleted. The application graph is `graph/improvement_loop.py`.


# AI Neural Network Doctor

## Local application and expanded research index

The Streamlit application investigates supported Keras Sequential Dense/Dropout
classification templates using four Gemini agents, local vector retrieval and
real bounded training. Uploaded models are treated as architecture templates:
their trained weights are not reused. The selected model is determined from
measured validation results; improvement is not guaranteed.

With the environment and local embedding model already installed, build the
expanded index and start the interface:

```bash
.venv/bin/python scripts/demo_rag.py --real-local --expanded
.venv/bin/streamlit run app.py
```

For a new installation on macOS or Linux with Python 3.11 available:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
cp -n .env.example .env
```

Add your Gemini key to the local `.env` file; do not commit it. The embedding
model requires a separate one-time download, after which indexing and search
use its local cache:

```bash
python -c 'from sentence_transformers import SentenceTransformer; SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu", trust_remote_code=False)'
python scripts/demo_rag.py --real-local --expanded
streamlit run app.py
```

For an explicitly authorized CLI investigation with one candidate and
optional local technical previews:

```bash
python scripts/live_doctor_4_agents.py --live --max-experiments 1 --inspect-execution
```

This command calls Gemini and trains real models. Transient Gemini errors
(HTTP 408/429/5xx, connection timeouts) are retried inside the SDK up to
`GEMINI_MAX_RETRIES` times with exponential backoff; retries do not count
against the budget, which caps model invocations at six per allowed candidate,
and the run summary reports them as `api_retries`. The run may stop
earlier. Technical previews can contain investigation context even after
credential-pattern redaction.

The index command uses the cached `all-MiniLM-L6-v2` model and does not call
Gemini. It synchronizes the separate `doctor_research_expanded` collection;
the original `doctor_research_demo` collection is retained. Run it again after
adding, editing or removing bundled knowledge documents. The live application
requires this expanded collection. Files under `rag/knowledge_base/` contain
original local syntheses linked to their sources, not source quotations.
The corpus spans diagnosis, optimization, architecture, regularization,
initialization, data, experimentation and adaptive reasoning. Executable changes
include learning rate, dropout, L1, L2, hidden-layer width, activation,
initializer, optimizer selection, norm clipping, SGD momentum, Adam beta settings
and early stopping;
other techniques are advisory.

Choose New investigation to configure a digits preset or supported `.keras` template
and `.npz` dataset. Starting a run uses Gemini and may incur charges. Saved
investigations can be reopened without training or API calls. Their recorded
results include model downloads when the artifact is still available; the
Knowledge base page provides local browsing and links to source references.
The sidebar includes a dashboard, new-investigation controls, investigation
results, saved investigations and the knowledge-base explorer. Results include
agent cards, recorded layer diagrams, experiment lineage and training charts.
The results view separates its overview, agent insights, experiments and
technical details into tabs. Saved investigations that stopped early display
their recorded error in the overview.
Lineage arrows use saved parent references; when metadata is missing, the UI
shows it as unavailable. The architecture diagrams use recorded inspection
summaries and do not load arbitrary uploaded model code for display.
Later candidates build on the best recorded configuration but train from
scratch, without inheriting its weights. The final test set is not used for
selection. Local embedding retrieval can be assessed without Gemini using
`.venv/bin/python scripts/evaluate_retrieval.py`.

Compare the original and expanded corpora using the same local embedding model,
queries and retrieval settings with `.venv/bin/python scripts/compare_retrieval.py`.
It saves a JSON report under `artifacts/retrieval_evaluations/`; the shared
phrase-based labels are approximate. The Knowledge base page also provides
semantic search of the existing index without training or Gemini calls.

For a new live run, **Record technical execution details** (or the runner's
`--inspect-execution` flag) records bounded, redacted message previews and
checkpoint summaries in its local run summary. These may still contain
investigation context. Structured-output calls expose parsed Pydantic results;
raw provider messages may be unavailable. A saved summary is not restoration
of the process-local LangGraph checkpoint, and older runs lack these traces.

The digits selector offers six starting configurations: a very low learning
rate, a high learning rate, narrow layers, high dropout, a larger model with a
small development set, and a standard learning-rate comparison. Their names
describe experimental conditions, not verified diagnoses. The original low
learning-rate preset remains the default. Run the real, offline baseline checks
with `.venv/bin/python scripts/check_presets.py`; add `--preset overfit` (or
another listed scenario key) to check a subset. The separate test split is not
used to select or adjust these baselines.

Limitations: a single validation split and bounded search do not establish
general superiority. Some older saved results do not contain architecture or
parent metadata. The knowledge summaries are advisory, not guarantees; review
their cited sources and validate any unsupported intervention manually.

A multi-agent LLM application that investigates, modifies, retrains, and evaluates existing neural networks.

Built as a practical project for COE548 — Large Language Models.

## Overview

Neural networks can perform poorly for many reasons, including overfitting, underfitting, unsuitable architectures, and training configuration issues.

AI Neural Network Doctor aims to help users investigate these problems through a collaborative system of LLM agents.

The application will use LangGraph to coordinate diagnosis, research, modification, and evaluation.

## Planned Features

- TensorFlow/Keras model inspection
- Training metrics analysis
- Multi-agent diagnosis
- Vectorized RAG for troubleshooting
- Structured model modification proposals
- Automatic model retraining
- Experiment comparison
- Conditional improvement loop
- LangGraph memory
- Final diagnostic report
- Best-model preservation

## Agents

### Diagnosis Agent
Investigates model architecture, metrics, and potential problems.

### Research Agent
Retrieves relevant troubleshooting knowledge using RAG.

### Modification Agent
Proposes validated model and training changes.

### Evaluation Agent
Compares experiment results and determines whether to continue.

## Technology Stack

- Python
- LangGraph
- LangChain
- Gemini API
- TensorFlow/Keras
- Pydantic
- ChromaDB
- pytest

## Planned Workflow

1. Upload existing neural network and dataset.
2. Inspect model and training metrics.
3. Diagnose potential problems.
4. Retrieve relevant troubleshooting guidance.
5. Propose a modification.
6. Apply and validate the modification.
7. Retrain the model.
8. Evaluate the result.
9. Repeat if appropriate.
10. Produce a report and retain the best model.

## Project Status

Task 1, Tasks 2A–2D, the Task 3 Gemini integration, the isolated Task 4–7
Diagnosis, Research, Modification, and Evaluation Agents, the Task 8
four-agent workflow, Task 9 deterministic Keras inspection, Task 10 vectorized
research retrieval, Task 11 read-only LangChain tool calling, Task 12
structured-output consolidation, the Task 13 Keras modification engine, and
the Task 14 controlled training engine, the opt-in Task 14.5 experiment
tool, Task 15 conditional routing, Task 16's bounded improvement loop,
Task 17's in-memory LangGraph checkpoints, and Task 18's message inspector are
implemented. The repository
provides a validated Pydantic state, deterministic LangGraph demonstration, Keras metric
normalizers, experiment safety interfaces, and a separate Gemini demonstration
graph.

Checkpoint storage across process restarts remains planned.

## Read-only message inspection (Task 18)

`graph.message_inspection.inspect_messages(graph, thread_id)` reads the
validated Task 17 checkpoint for exactly one thread. It shows Human, AI,
System, and Tool messages in their original order with message IDs. AI tool
calls include their names, IDs, bounded argument previews, and matching
ToolMessage IDs; tool responses point back to the requesting AI message.
Optional `message_type`, `latest`, `max_content_chars`, and `include_trace`
settings filter the view and bound long text. `format_conversation` renders a
compact text view. Common credential patterns are redacted before previews are
cut; the tool is intended for trusted local inspection, not public log export.

Inspection calls only `restore_thread_state` and never updates a checkpoint,
executes a tool, trains a model, or calls Gemini. Missing threads raise a clear
error; a thread with no messages displays `(no messages)`. The checkpointer
remains process-local. Run the synthetic offline CLI demo:

```bash
.venv/bin/python scripts/demo_message_inspection.py
.venv/bin/python scripts/demo_message_inspection.py --type tool --latest 1 --trace
.venv/bin/python scripts/demo_message_inspection.py --thread session-B --all
```

## Thread-scoped LangGraph memory (Task 17)

`graph.memory` compiles a small, read-only `StateGraph(DoctorState)` with an
application-owned `InMemorySaver`. The application supplies a distinct, valid
thread ID for each session and reuses the same saver. `start_memory_thread`
creates the first checkpoint; `restore_thread_state` reads the latest one via
LangGraph `get_state`; `inspect_thread` returns bounded stage, experiment,
best-model, message-count, and checkpoint-history metadata. The restored
snapshot is validated as a serializable `DoctorState`. Different thread IDs
remain isolated.

`append_thread_messages` uses LangGraph `update_state` and the existing
`add_messages` reducer. It accepts new message IDs only and checks that added
tool responses match recorded AI tool-call IDs. The API bounds thread IDs,
state size, message count, and updates per thread. It stores state metadata,
metrics, references, messages, and experiment history; Keras models and raw
datasets remain outside checkpoints.

Checkpoint reads and message updates never call Gemini, invoke experiment
tools, or retrain a model. Starting an already checkpointed thread is rejected
to prevent accidental replay. Task 16's training graph remains unchanged;
automatic crash recovery or resumption of an interrupted training operation
is not supported. `InMemorySaver` lasts only for the current Python process,
so it does not persist through restarts. Task 18 provides a separate read-only
view of those saved messages.

```bash
.venv/bin/python scripts/demo_memory.py
.venv/bin/python -m pytest tests/test_memory.py -v
```

The demo uses synthetic experiment metadata and makes no live API call or
training run.

## Bounded Automatic Improvement Loop (Task 16)

The Task 16 loop coordinates the existing Diagnosis, Research, Modification,
training, Evaluation, and Python routing components. Applications explicitly
authorize the loop and supply a supported source Keras model, verified
`PreparedTrainingData`, strict `TrainingConfig`, and an output directory. The
model, arrays, seed, epoch budget, and artifact paths remain under Python
control. A model request may select only a previously validated proposal
index. The demo scripts its LLM decisions offline; Keras training, validation
measurements, persistence, and comparison are real.

With real agents enabled, the loop trains and saves the baseline before
Diagnosis and uses it for the first and later candidates. The scripted path
can still use Task 14's combined first baseline/candidate operation. Later
attempts reuse the measured baseline and, in real-agent mode, build on the
best measured configuration under the same verified split and protocol.
They never inherit a previous candidate's trained weights. A new, authorized
single-use tool context is required for each attempted candidate. The loop
records each attempted proposal deterministically and refuses repeats or
stale indices. At most three attempts are started, including failures, and a
smaller validated state budget takes precedence.

After each resolved candidate, Python's existing assessor compares available
measurements with the baseline and earlier candidates. A failed candidate has
no score; Evaluation can recommend a separate next attempt using the saved
baseline. The structured
Evaluation Agent may recommend continuing or stopping; Task 15's real
LangGraph conditional edges enforce budget, evidence, protocol, and error
checks. An untried proposal must still be available for another attempt.
Completion never depends on an LLM inventing numerical results. The best
model reference always points to a verified saved baseline or candidate,
selected using the objective's direction. The final report separates measured
facts from qualitative agent interpretation and records the stop reason.

Run the offline demonstration with bundled scikit-learn digits:

```bash
.venv/bin/python scripts/demo_improvement_loop.py
.venv/bin/python scripts/demo_improvement_loop.py --weak-baseline
```

The optional weak scenario intentionally begins with a very low learning
rate to illustrate whether the measured loop recognizes a real improvement.
It is a supplied demonstration fixture, not an independently discovered
solution. Results vary with execution environment; an unsuccessful candidate
remains a valid experiment. No live Gemini request or dataset download is
made. A single split and a few attempts do not establish general superiority;
the final test set remains outside iterative selection.

## Conditional LangGraph Routing (Task 15)

`graph/conditional_routing.py` attaches real LangGraph conditional edges to
terminal `routing_continue` and `routing_finish` nodes. Call
`invoke_conditional_routing_graph(state)` on an existing validated state, or
pass `conditional_routing=True` to the integrated graph. The integrated graph's
default sequence remains unchanged. Each branch records `routing_decision`, a
deterministic `routing_reason`, and a bounded routing trace; finish also sets
`stage="finished"`.

Python permits **continue** for a first experiment only when a grounded,
revalidated proposal and required model, dataset, objective, diagnosis, and
research context are present, no attempt has started, and no evaluation
decision or incompatible prior result is present. After a completed attempt,
continue additionally requires the structured Evaluation Agent decision
`continue`, comparable measured baseline and experiment protocols, a resolved
attempt history, a usable proposal, no blocking error, and remaining budget.
The attempt counter includes failures. An explicit `stop`, missing evidence or
decision, invalid proposal, unresolved attempt, incompatible protocol, or
exhausted budget routes to **finish**. A model's `continue` label alone cannot
override these Python checks.

Both branches end the current graph invocation. Routing preserves metrics,
model references, proposals, and experiment records, and never calls Keras,
Gemini, or the experiment tool. Task 16 uses the recorded readiness result to
coordinate a separately authorized next attempt.

```bash
.venv/bin/python scripts/demo_conditional_routing.py
```

The offline demonstration uses clearly labeled synthetic state fixtures to
show first readiness, evaluated continuation, explicit stop, budget
exhaustion, missing proposals, and an unresolved attempt. It measures no new
model performance.

## Real Keras Training and Evaluation (Task 14)

`src/neural_network_doctor/tools/training_data.py` takes one trusted, numeric
classification dataset and creates a deterministic train/validation split.
It stores detached arrays outside `DoctorState`, checks sparse integer labels,
finite features, shape and memory bounds, and binds the actual rows and ordered
split indices to SHA-256 fingerprints. Baseline and candidate receive those
same prepared arrays. This initial preparation path does not fit scalers or
encoders. The demo uses a fixed division by 16, which learns nothing from the
validation set. Future learned preprocessing will need a train-only fit before
it can be added to this comparison. The demo does not load a separate final
test set.

`run_controlled_experiment(...)` in `model_training.py` accepts a source model,
a state-backed validated proposal, prepared data, a strict `TrainingConfig`,
and an application-chosen artifact directory. It rebuilds an independent
**fresh** baseline from the source template, uses Task 13 to create one
candidate from that fresh starting point, then calls real Keras `fit()` and
`evaluate(return_dict=True)` for both. Compatible candidate layers start with
the same fresh weights as the baseline. A width change requires fresh weights
because its tensor shapes differ. The source model is neither trained nor
changed. Baseline and candidate share the dataset, validation rows, maximum
epoch and batch budgets, seed policy, objective, and split fingerprint.
The initial engine accepts only `from_scratch`; it rejects `continue_weights`
and any pre-existing experiment history. Seed and protocol metadata support
reproduction, but exact scores can vary across TensorFlow versions and
hardware.

Keras results pass the existing metric normalizers. The engine records actual
training history, completed epoch counts, training and validation metrics,
and a measured baseline in `DoctorState`. It increments the attempt count
only when the candidate attempt begins. A successful saved candidate produces
one `ExperimentResult`; a started failure produces a `FailedExperiment` and
no fabricated score. Baseline failure raises before an attempt starts. The
returned `EvaluationAssessment` uses the existing deterministic Python
comparison logic; Gemini never computes the scores or winner. The Task 13
`EarlyStopping` callback is attached to candidate training when selected, and
the actual epoch count remains distinct from the maximum budget. Since Keras
L2 penalties can change the meaning of total loss, an L2 proposal with a
`validation_loss` optimization objective is rejected in this initial engine.
Training accuracy and loss in a run's metric record describe its final logged
epoch; validation metrics come from a separate evaluation of the resulting
model, including any weights restored by EarlyStopping.

`TrainingConfig` bounds each run to 1–20 epochs and a batch size of 1–256.
Prepared datasets are limited to 5,000 samples, 4,096 features, 100 classes,
and 64 MB; models retain Task 13's 1,000,000-parameter cap. The engine runs
one baseline and one candidate per explicit call, with no automatic loop.
`training_persistence.py` saves each trained model in native `.keras` format
with bounded JSON metadata containing the protocol, measured metrics and
history, compilation settings, modification, and TensorFlow/Keras versions.
It creates unique run directories under a caller-controlled output root,
checks paths and metadata, reloads each saved model in Keras safe mode, and
publishes a model reference only after verification. Generated artifacts are
ignored by Git; neither raw dataset rows nor API keys enter metadata.

Run the **offline** real-training demonstration:

```bash
.venv/bin/python scripts/demo_training.py
```

It loads scikit-learn's bundled handwritten digits, scales pixels by a fixed
factor, and uses a seeded 1,437-row training / 360-row validation split. A
small `Dense(32) -> Dense(16) -> Dense(10)` softmax classifier and one
scientifically validated learning-rate proposal run for at most five epochs
each. The proposal's research text is an explicitly labeled local fixture,
not a retrieved citation. Output prints **measured** baseline and candidate
accuracy and loss, actual epoch counts, the score difference and outcome,
protocol, saved paths under ignored `artifacts/task14_demo/`, and source-model
preservation. Values may differ between runs; the candidate can perform
worse. This is one controlled validation comparison, not evidence of general
superiority. No dataset download or Gemini call occurs. Task 15 can route on
measured outcomes; Task 16 adds bounded repeated experiments and best-model
retention behavior.

## Controlled Experiment Tool Calling (Task 14.5)

Three distinct LangChain `@tool` functions are now registered when a trusted
experiment context is explicitly supplied. The permission map is:

| Agent | Available tools |
| --- | --- |
| Diagnosis | `get_verified_diagnostic_observations` |
| Research | `retrieve_neural_network_research`, `get_verified_diagnostic_observations` |
| Modification | `run_verified_experiment` only in an authorized session |
| Evaluation | None |

The first tool returns verified metrics and diagnosis findings already in
`DoctorState`. The second runs the existing bounded Chroma retrieval. The
third invokes Task 14's real baseline-versus-candidate Keras training engine;
it is useful for measuring a proposed change and recording an actual result.
Without a trusted experiment context, Modification retains no execution tool
and the existing read-only Research flow is unchanged.

An application must opt in to a single experiment-tool session and supply the
already-instantiated model, verified `PreparedTrainingData`, strict
`TrainingConfig`, validated state, and its own output directory. Gemini can
only select `proposal_index` into that state's validated proposals. A strict
Pydantic schema rejects extra keys, booleans, and out-of-range indices. It
cannot supply model or dataset paths, arrays, code, epochs, seeds, or output
locations. Python checks the agent permission, call ID, and the complete tool
request before executing the approved LangChain tool once. A repeated or
multi-tool training request is rejected. No failed training attempt is
automatically retried. The existing read-only tool executor explicitly rejects
the training tool; only the dedicated one-call experiment executor may run it.

The exchange preserves the actual `AIMessage.tool_calls` request and a
matching `ToolMessage` in the trace. The tool message contains bounded JSON
with measured baseline and candidate metrics, selected modification kind,
experiment number, outcome, and remaining attempt budget. Python computes all
numbers and outcomes; raw arrays, model weights, private artifact paths, and
training logs stay out of the tool message. Successful runs save real `.keras`
artifacts and add an `ExperimentResult` to the validated `DoctorState`.
Started candidate failures remain `FailedExperiment` records with no invented
candidate score. The source Keras model is preserved.

Run the offline demonstration (mocked model tool choice, real local training):

```bash
.venv/bin/python scripts/demo_experiment_tool.py
```

It uses the locally bundled scikit-learn digits dataset and prints the actual
request/result call IDs, measured validation scores, outcome, saved artifacts,
and state record count. It does not call Gemini or download data. This isolated
session does not add automatic improvement routing or multiple experiments;
one validation comparison does not establish general superiority.

## Keras Model Modification Engine (Task 13)

`src/neural_network_doctor/tools/model_modification.py` accepts an already
instantiated, built Keras model, a `ModificationProposal`, and its `DoctorState`.
It checks that the proposal is present in the state, revalidates the exact
kind-specific parameter schema and research-evidence reference, and requires
a nonempty model reference and architecture summary matching inspection of
the supplied model. This second validation boundary
matters because serialized state can outlive the agent response that created
it. The engine returns a typed result with an independent Keras candidate,
original and candidate architecture summaries and parameter counts, a change
description, and explicit weight and compilation policies. Keras objects and
callbacks stay outside serializable `DoctorState`.

The initial execution scope is built, single-input/output, float32
`Sequential` classification models made from built-in Dense and Dropout layers.
Dense activations and initializers must be allowlisted built-ins. Compilation
must use a supported built-in Adam, SGD, RMSprop or AdamW optimizer, a supported
cross-entropy loss, and at most one supported accuracy metric. An uncompiled
model requires an explicit `CompilationSpec` with those settings and a fixed
positive learning rate; a compiled model must use its own supported settings.
An accuracy optimization objective requires a compiled accuracy metric.
Binary cross-entropy requires a single sigmoid output; categorical or sparse
categorical cross-entropy requires at least two softmax outputs. Unbuilt models,
custom components, fully frozen models, unsupported graphs and configurations, and no-op requests
fail before a candidate is returned. Nonfinite original or candidate weights
are rejected. The engine caps inputs at 4,096 features,
models at 24 layers, and candidates at 1,000,000 parameters. The original
model and optimizer are read-only.
The initial scope excludes custom Dropout noise shapes, Dense bias or activity
regularizers and constraints, loss objects, metric objects, and learning-rate
schedules. A model reference is a caller-supplied provenance assertion; the
engine also checks the actual architecture, but does not open or verify a file.

| Proposal | Actual candidate change | Weight policy |
| --- | --- | --- |
| `learning_rate` | Reconstruct the model and set a new rate on an independent optimizer of the same supported type. | Copy compatible layer weights. |
| `dropout` | Change the first Dropout immediately after a hidden Dense layer, or insert one after the first hidden Dense layer. Never add one after the output. | Copy compatible layer weights. |
| `l2` | Put built-in L2 kernel regularization on every hidden Dense layer; leave the output and biases alone. Existing hidden kernel regularizers are rejected. | Copy compatible layer weights. |
| `layer_width` | Resize exactly the selected hidden Dense layer using its actual `model.layers` index; rebuild downstream dimensions and retain the output width. | Initialize the candidate from scratch because weight shapes change. |
| `early_stopping` | Return an independent `EarlyStopping` callback configuration; model architecture stays the same. | Copy compatible layer weights. |
| `activation` | Change one hidden Dense activation. | Copy compatible layer weights. |
| `initializer` | Change one hidden Dense kernel initializer. | Initialize the candidate from scratch. |
| `l1` | Add L1 to a hidden Dense kernel, preserving existing L2. | Copy compatible layer weights. |
| `optimizer` | Switch among Adam, SGD, RMSprop and AdamW, retaining the learning rate and using fresh defaults. | Copy compatible layer weights. |
| `gradient_clipping` | Change norm clipping on the current optimizer. | Copy compatible layer weights. |
| `momentum` | Change SGD momentum; requires SGD. | Copy compatible layer weights. |
| `adam_beta` | Change Adam or AdamW beta parameters. | Copy compatible layer weights. |

The original proposal parameter limits remain described in the Task 12 section below. The
updated inspection summary explicitly marks hidden Dense layers and their
actual indices for a supported dense-only Sequential model, so a
`layer_width` proposal can be checked against the real architecture. The
engine creates an independent compiled candidate by directly reconstructing
allowlisted built-in layers. It does not deserialize a model or call
`clone_model()`. Reconstruction alone does not copy weights or compilation,
so both are handled explicitly. The candidate always receives a new optimizer
with fresh optimizer state, even when compatible layer weights are copied.
Its result records
whether compilation came from the original model or an explicit spec.
[Keras model cloning](https://keras.io/api/models/model_saving_apis/model_config_serialization/)
documents why independent layer copies need separate weight and compilation
handling; the [Keras training API](https://keras.io/api/models/model_training_apis/)
documents compilation. The [Dropout layer](https://keras.io/api/layers/regularization_layers/dropout/),
[L2 regularizer](https://keras.io/api/layers/regularizers/), and
[EarlyStopping callback](https://keras.io/api/callbacks/early_stopping/)
describe the Keras components used here. A prepared callback has not stopped
training or restored weights; those effects require a Task 14 training run.

Run the local CPU-compatible demonstration:

```bash
.venv/bin/python scripts/demo_model_modification.py
```

It builds one tiny compiled `Dense(32) -> Dense(16) -> Dense(1)` model, passes
five example proposals through the existing Modification validator, and
applies each separately. It prints real candidate layer chains, parameter
counts, the weight and compilation policies, and an invalid-rate rejection.
It checks that the original architecture, weights, optimizer, and learning
rate remain unchanged. **Models were modified but NOT trained or evaluated.**
No Gemini call, dataset download, fit, or evaluation is performed by this
script. The separate Task 14 training engine supplies a compatible dataset
and baseline protocol, trains a candidate, and measures validation performance
before recording an experiment.

## Structured Output Contracts (Task 12)

Task 12 consolidates the Pydantic schemas developed
in Tasks 4–8. Each Gemini agent uses `with_structured_output(ReportSchema,
method="json_schema")`. The report must first pass its strict Pydantic schema
and applicable source and execution checks before its contents enter
`DoctorState`. Unknown fields, missing required fields, wrong types, and invalid
labels are rejected. Rejected output yields a sanitized stage error; it does
not become downstream evidence. The existing Task 11 tool-call trace stays
separate from the final structured Research report.

| Report | Required fields | Accepted state output |
| --- | --- | --- |
| `DiagnosisReport` | `findings` (issue, evidence, suspected/confirmed certainty), `summary` | Validated diagnosis findings and summary |
| `ResearchReport` | `recommendations` (supplied source ID, related issue, recommendation, exact supporting quote, rationale), `summary` | Source-attributed `ResearchEvidence` and summary |
| `ModificationReport` | `proposals` (kind, parameters, rationale, research evidence index), `summary` | Validated `ModificationProposal` objects and summary |
| `EvaluationReport` | `interpretation`, `findings`, `summary`, `recommended_decision`, `rationale` | Qualitative findings and a budget-checked decision |

An empty list is allowed where evidence cannot support findings,
recommendations, or proposals. Diagnosis output is bounded to five findings,
300 characters per issue, 1,200 per evidence text, and a 1,500 character
summary. These limits match Research's existing input limits. Research output
is bounded to three recommendations, a 1,000 character summary, and a 2,400
character composed evidence recommendation, matching Modification's existing
input limits. Oversized content is rejected explicitly; it is not silently
truncated.
Each Diagnosis finding requires issue and evidence text; its certainty defaults
to the conservative `suspected` label if omitted. The prompt asks Gemini to
supply the label explicitly.

Modification supports `learning_rate` (`value` > 0 and <= 0.1), `dropout`
(`rate` > 0 and < 0.7), `l2` (`factor` > 0 and <= 0.1), `layer_width`
(`target_layer_index` >= 0 and `units` 4–512 on a declared hidden Dense
layer), and `early_stopping` (`monitor` is `val_loss` or `val_accuracy`,
`patience` 1–10, and a Boolean `restore_best_weights`). Parameter schemas
reject extra keys, Boolean substitutes for numbers, NaN, and infinity. A
proposal must cite an existing research evidence index.
It is a proposal only: the Task 13 engine consumes these checked
`ModificationProposal` objects and validates them again at the execution
boundary before modifying a model.

Python owns measurements, experiment comparisons, outcomes, best-model
selection, and the attempt budget. The Evaluation report supplies only bounded
qualitative interpretation, and the exhausted budget always forces `stop`.
Agent prose is not fact-checked and may contain incorrect claims. Research
checks supplied source IDs and exact quotations; Modification checks indices
and safe parameters. Measured values and model selection remain Python-owned.

Run the fully offline contract demonstration with synthetic, pre-existing
experiment records:

```bash
.venv/bin/python scripts/demo_structured_outputs.py
```

Expected output includes one valid report per agent, a rejected malformed
Diagnosis report, preserved schema-valid agent reasoning, and a
successful `DoctorState` JSON round trip. No Gemini request or model training
occurs.

## Diagnosis Agent (Task 4)

`src/neural_network_doctor/agents/diagnosis.py` accepts the existing
`DoctorState` fields: architecture and dataset summaries, latest evaluation
metrics, baseline metrics, per-epoch history, and the optimization objective.
It computes paired accuracy and loss gaps only within one metric record or at
the same history epoch. It also reports history endpoints, validation-loss
change, best validation metric with a one-based epoch, and whether validation
loss rose across the last three epochs. These are descriptions, not automatic
diagnoses or universal thresholds. Baseline, latest evaluation, and history
remain separate because they may represent different runs or checkpoints.
For long histories, Gemini sees the first four and last twenty epochs, with
their original epoch numbers. Best values and other summary observations are
still calculated from the complete history. Architecture and dataset summaries
are limited to 1,500 characters each, and objective descriptions to 500
characters. The payload marks truncated text and omitted history epochs.
Unconfigured additional metrics are omitted because their diagnostic meaning
is unknown.

The isolated graph in `src/neural_network_doctor/graph/diagnosis_workflow.py`
uses the existing Gemini client factory and native JSON-schema structured
output with a 512-token response budget. The response is validated as a
`DiagnosisReport`, using the existing
`DiagnosisFinding` schema. It rejects malformed structured findings, not
scientific interpretations. Rejected output
becomes a safe error and clears stale findings. A successful retry replaces the
finding list, removes duplicates, and clears prior diagnosis errors while
preserving errors from other stages. `DoctorState.diagnosis_summary` stores the
short report summary. With no measured metrics or history, the graph records an
explicit insufficient-evidence summary and makes no API call.

For example, synthetic training accuracy `0.97` and validation accuracy `0.71`
could yield a finding shaped like:

```json
{"issue": "Possible overfitting", "evidence": "Training accuracy is 0.97 and validation accuracy is 0.71.", "certainty": "suspected"}
```

`suspected` means an interpretation consistent with the observations;
`confirmed` is reserved for directly observed facts, such as one measured
metric being below another. A gap alone does not prove a cause. These labels are
the agent's claims and are not independently verified. The caller must provide trustworthy metric
provenance. Truncated prose and omitted middle epochs may hide useful context;
the result should acknowledge that limitation. There are no model inspection,
dataset loading, training, or
improvement tools in Task 4.

Routine tests use mocked Gemini responses. To request a **live** diagnosis of
clearly synthetic example data, with a configured `GOOGLE_API_KEY`, run:

```bash
python scripts/demo_diagnosis.py
```

The script prints the report summary, each issue, evidence, and certainty. It
exits nonzero if the required live call fails. The original placeholder and
Task 3 Gemini demonstration graphs remain separate.

If a live diagnosis is rejected by validation, run the demo explicitly with
`python scripts/demo_diagnosis.py --debug-validation`. This opt-in mode still
makes a live Gemini request. It prints a rule code and safe reason for a schema
or parsing rejection, including Pydantic errors wrapped by LangChain's parser,
without printing the response, input data, or API key.
Ordinary runs keep a short sanitized error. This mode does not judge the
scientific correctness of prose.

## Research Agent (Task 5)

The isolated Research Agent accepts `DoctorState.diagnosis_findings`, the
optional diagnosis summary and optimization objective, and up to four caller
supplied `ResearchSource` records. Each source has a unique ID, title, original
reference, and excerpt of at most 1,800 characters. Sources stay outside the
graph state. Task 10 passes retrieved records through this same interface;
Task 5 itself performs no vector search, embeddings, or document ingestion.

Gemini receives the diagnosis and supplied excerpts in a bounded JSON payload.
The research input accepts at most five diagnosis findings, with at most 300
characters per issue and 1,200 per evidence text, plus a diagnosis summary of
at most 1,500 characters. If a limit is exceeded, research returns a clear
error before calling Gemini. It does not truncate the diagnosis or change the
original `DoctorState` findings and summary; shorten or summarize the input
explicitly before retrying.
Its structured `ResearchReport` can contain at most three recommendations.
Each one must name a supplied source ID and diagnosis issue, copy a short exact
supporting quote from that source excerpt, and explain why it is relevant.
The validator rejects unknown IDs and quotes absent from the supplied excerpt.
It does not judge recommendations or guarantees in the agent's prose. Validated
results become `DoctorState.research_evidence`; their `source` field is built
from the **original supplied** ID, title, and reference. For example, output
may recommend *consider testing dropout* with a supporting excerpt and the
original Keras Dropout documentation reference.
The graph stores a research summary, replaces prior findings on retries, and
clears its own stale errors while preserving unrelated errors. Missing diagnosis
or sources yields an explicit explanation and no Gemini call.

The live demo uses synthetic diagnosis data and manually written paraphrases
of the [Keras Dropout documentation](https://keras.io/api/layers/regularization_layers/dropout/)
and [Keras EarlyStopping documentation](https://keras.io/api/callbacks/early_stopping/).
These are supplied fixtures, not dynamically retrieved documents. Run it only
when a live Gemini request is intended:

```bash
python scripts/demo_research.py
```

Expected output includes a research summary and, when Gemini finds source
support, a recommendation with its supplied reference. The script exits
nonzero on an API or validation failure. Routine pytest tests use mocks.
Exact quote matching and source ID checks cannot prove that a recommendation
is scientifically sound or relevant; the caller must vet source provenance,
and later evaluation must measure any model-specific effect.

## Modification Agent (Task 6)

The isolated Modification Agent reads diagnosis findings and summary, research
evidence and summary, the optional architecture summary, and the optimization
objective from `DoctorState`. It sends bounded JSON to Gemini and requests a
structured `ModificationReport` with at most three `GroundedModification`
entries. Each entry has a supported kind, exact parameter set, rationale, and
index into the supplied research-evidence list. The validator checks that the
index exists; it does not judge whether the rationale supports the proposal.

| Kind | Exact parameters | Prototype limits |
|---|---|---|
| `learning_rate` | `value` | finite float, `0 < value <= 0.1` |
| `dropout` | `rate` | finite float, `0 < rate < 0.7` |
| `l2` | `factor` | finite float, `0 < factor <= 0.1` |
| `layer_width` | `target_layer_index`, `units` | nonnegative integer index; integer units `4..512` |
| `early_stopping` | `monitor`, `patience`, `restore_best_weights` | `val_loss` or `val_accuracy`; integer patience `1..10`; boolean restore flag |

Parameter validation rejects extra or missing keys, strings in numeric
fields, nonfinite values, booleans as integers, and unsupported kinds.
Explanatory prose is not executed. The model modification engine checks that
a `layer_width` target actually is a supported hidden Dense layer.

The input limits are five diagnosis findings (300 characters per issue and
1,200 per evidence text), 1,500 characters each for diagnosis and architecture
summaries, three research recommendations (2,400 characters each), 800
characters per source reference, 1,000 for the research summary, and 500 for
an objective description. Oversized input fails before Gemini without silent
truncation. Missing diagnosis or research evidence produces a warning and no
model call. A valid empty proposal list is accepted. Failures clear stale
proposals; successful retries replace the list and clear Modification errors
while preserving unrelated state. `DoctorState.modification_summary` stores the
report summary. Each `ModificationProposal.research_evidence_index` retains
its validated provenance for inspection; legacy proposals may omit it.

To run the **live** synthetic demonstration intentionally, with a configured
`GOOGLE_API_KEY`:

```bash
.venv/bin/python scripts/demo_modification.py
```

It prints the summary, each proposed kind, parameters, rationale, and its
supplied supporting recommendation. Expected output also says that no neural
network was modified or trained. Routine tests mock Gemini. Proposal values
are experimental choices, not known optima. The Task 13 engine checks the
real Keras model, layer index, optimizer, and callback configuration before
applying a proposal. Task 8 invalidates proposals if research evidence is replaced,
because saved indexes refer to the evidence list at proposal time.

## Evaluation Agent (Task 7)

The isolated Evaluation Agent reads measured `baseline_metrics`, completed
`experiment_history`, failed attempts, the optimization objective, and the
attempt budget. Python compares only the selected validation metric. Higher
`validation_accuracy` is better; lower `validation_loss` is better. It uses
decimal subtraction from the supplied finite values, so an accuracy change
from `0.72` to `0.79` is reported as `+0.07`, or `+7` percentage points.
Equal scores are ties. Candidate selection keeps the baseline or earliest
better experiment on a tie. Failed attempts have no comparison score and still
consume attempt budget. If every resolved attempt failed, the explicit
`no_completed_experiments` interpretation preserves the baseline and gives
Evaluation the option to recommend a different experiment.

`DoctorState.baseline_protocol` is an optional, backward-compatible
`ExperimentProtocol` assertion supplied by the caller. A comparison requires
both this assertion and `experiment_protocol`; `assert_compatible(...)` checks
the dataset, validation split, objective, epoch budget, seed, and initialization
policy. Each completed result must carry that same experiment protocol. The
application does not independently verify how the baseline was trained. If
the assertion is missing or mismatched, or a started attempt is unresolved,
the graph skips Gemini, records a clear warning, and does not name a winner.

Python identifies the best **measured** candidate among the baseline and
eligible completed experiments. It separately identifies the best candidate
with a supplied model reference. `best_validation_score` and `best_model_ref`
continue to describe that referenced candidate, as in the existing experiment
helper. If the best measured result has no model reference, findings say so;
an older referenced model is retained rather than assigning an invented path.
Existing best fields that conflict with the comparable records block the
evaluation. No model path is loaded or checked for existence.

When comparable results exist, Gemini receives only Python-calculated scores,
differences, outcome labels, the best measured candidate label, and attempt
counts. It does not receive model paths or raw failure messages. Its structured
`EvaluationReport` supplies a qualitative interpretation and a suggested
continue/stop decision. Python does not verify the agent's prose or its
interpretation label. Trusted numeric findings always come from
Python. If Gemini fails, the graph keeps fresh Python findings and a sanitized
error, while discarding stale or rejected Gemini text. At the attempt limit,
the final decision is always `stop`, even if Gemini suggests continuing. With
missing evidence and attempts remaining, the decision stays `None`; no
unsupported decision is invented. The isolated Evaluation graph does not
route on that decision; Task 15's opt-in integrated path does.

The initial evaluation accepts at most twelve recorded attempts in one
comparison. It uses the selected metric only, so it does not infer tradeoffs
from other metrics. A single result is a measured difference, not statistical
proof of general superiority. Task 14 supplies real controlled training
measurements; Task 15 can route on the decision, and Task 16 connects bounded
repeated experiments. No real model is evaluated in Task 7.

To run the **live** Gemini demo intentionally:

```bash
.venv/bin/python scripts/demo_evaluation.py
```

It prints clearly labeled synthetic baseline and experiment scores, verified
differences, the best measured candidate, findings, decision, and remaining
budget. Expected output identifies experiment 1 as the best measured candidate
for the synthetic accuracy example and states that no model was loaded,
modified, or trained. Automated tests use mocked Gemini responses.

If the live demo rejects a structured response, run it deliberately with
`.venv/bin/python scripts/demo_evaluation.py --debug-validation`. This makes
a live Gemini request and prints a safe validation rule and reason without the
raw response, input values, or credentials. Ordinary runs keep sanitized
errors. Diagnostics distinguish Pydantic schema failures and parser failures.
They do not establish whether natural-language claims are correct.

The Evaluation prompt now defines each `EvaluationReport` field, tells Gemini
to copy Python's `verified_interpretation`, and gives qualitative examples for
different verified outcomes. An optional `retry_invalid_response=True` (or
`--retry-invalid-response` in the Evaluation demo) permits **one** correction
call after a schema or parse failure. That call receives the
verified input again plus a fixed instruction for the failed validation rule;
it never receives the rejected response or provider error text. The default
remains one inference. Authentication, quota, service, and timeout failures do
not trigger this correction. Python still owns comparisons, best-model
selection, and the attempt limit. To opt in during one deliberate live demo:

```bash
.venv/bin/python scripts/demo_evaluation.py --retry-invalid-response --debug-validation
```

The integrated graph exposes the same option as
`evaluation_retry_invalid_response=True`.

## Integrated Four-Agent Workflow (Task 8)

`src/neural_network_doctor/graph/integrated_workflow.py` connects the existing
validated agent nodes in one fixed LangGraph sequence:

```text
START -> Diagnosis -> Research -> Modification -> Evaluation -> END
```

Each node receives the updated `DoctorState` from its predecessor. Diagnosis
findings and summary feed Research; Research's source-attributed evidence and
summary feed Modification. Validated proposals remain proposals. Evaluation
reads only baseline metrics and independently recorded, comparable experiment
history for numerical comparison. It never treats a new proposal as a trained
model, increments an attempt counter for a proposal, or invents a result.
The caller supplies `ResearchSource` records to the graph factory or invoke
function. They are checked by the existing Task 5 validation and are described
as supplied excerpts; Task 8 performs no vector retrieval. Each agent also
accepts its own optional Gemini client factory, allowing fully independent
offline mocks or deliberate use of the configured client.

The graph retains the existing agents' schema and evidence checks, sanitized
provider errors, and deterministic Python evaluation. A stage without required
input is skipped safely, and failures do not authorize downstream agents to
invent missing findings, citations, or proposals. `execution_trace` records
the four stage outcomes with compact `executed:`, `skipped:`, or `failed:`
notes. Evaluation skips Gemini if no compatible completed measurements exist;
with attempts remaining it leaves the decision unset. Existing unrelated
errors and supplied experiment records stay in the shared state. The trace
retains its latest 24 entries. The original
Task 2 placeholder graph and isolated agent demonstrations remain available.

Run the **offline** demonstration, which requires no API key and makes no live
Gemini requests:

```bash
.venv/bin/python scripts/demo_integrated.py
```

It runs a complete mocked chain with caller-supplied, synthetic **pre-existing**
baseline and experiment records, then a second chain with no experiment
history. The records are independent of the dropout proposal generated during
that invocation. The demo labels manually supplied research excerpts, prints
the execution trace and mock call counts, and verifies that Evaluation makes
no Gemini call in the second scenario. It does not load, modify, or train a
neural network. There is no integrated live-demo mode in Task 8; the isolated
agent demos remain the explicit live checks. Task 15 adds opt-in conditional
routing; Task 16 connects a separate authorized repeated experiment loop.

If an integrated or isolated Gemini call fails, `debug_api=True` on the graph
builder or invoke function adds a safe diagnostic to that agent's error. The
diagnostic includes its agent, exception class, numeric HTTP status when
available, an allowlisted provider category, and whether retrying appears
useful. Normal errors remain sanitized. This flag never prints credentials,
prompts, provider messages, or raw responses; the execution trace stays
generic. A `retryable=yes` result is an estimate and does not mean the SDK
has not already used its configured retries.

To make **one deliberate live diagnosis call** with this diagnostic, run:

```bash
.venv/bin/python scripts/demo_diagnosis.py --debug-api
```

The other isolated live demos also accept `--debug-api`, including
`scripts/demo_evaluation.py`. This diagnostic flag is independent of their
existing `--debug-validation` flag for rejected model outputs. No routine
test or offline demo makes a live Gemini request.

## Real Keras Inspection (Task 9)

`tools/model_inspection.py` inspects an already-instantiated, built-in Keras
Sequential model or a simple single-input, single-output Functional model.
It accepts Dense, Dropout, Flatten, BatchNormalization, Conv2D, and InputLayer
layers. It reports shapes when known, layer names/types/configuration, parameter
counts, and safe optimizer/loss names when compiled. Custom layers,
subclassed models, custom activations, unbuilt models, and unsupported graph
structures fail clearly. Inspection does not call the model, read weights, or
load files. Its agent-facing architecture summary omits user-defined names.

`tools/history_analysis.py` uses the existing Keras history normalizer. It
reports recorded epoch count, available series, initial/final values, best
validation epochs (one-based), and final paired gaps only from a single
supplied aligned history. `tools/dataset_inspection.py` accepts bounded
in-memory numeric arrays, reports shape, dtype, finite range, and missing or
nonfinite counts. With labels and an explicit `task="classification"`, it
reports anonymous class counts and imbalance ratio; without that task, it
does not infer class balance. Split labels are supplied explicitly.

`inspect_model_to_state(...)` writes a factual architecture summary and only
the dataset, history, evaluation, model reference, and objective information
the caller explicitly supplies. It reuses `normalize_keras_evaluation()` and
returns a validated, serializable `DoctorState` for the existing four-agent
graph. The caller is responsible for ensuring supplied measurements belong to
the inspected model; no model execution establishes that provenance here.
Unsupported custom metrics retain their existing limited semantics. No
training, prediction, evaluation, model modification, or Gemini call occurs.

Run the offline real-model demo:

```bash
.venv/bin/python scripts/demo_inspection.py
```

The demo builds a real **untrained** Keras model, inspects its 833 parameters,
and separately labels an illustrative history as synthetic. Task 9 does not
load model files; `.keras` files and arbitrary uploads are outside this API.
Inspection is metadata, not evidence that a model generalizes or improves.
Task 10 adds retrieval over bundled troubleshooting summaries using the validated state;
Task 16 provides bounded experiment management separately from this inspection
demo.

## Vectorized Research Retrieval (Task 10)

Task 10 adds a small, persistent ChromaDB index for the existing Research Agent.
The bundled corpus contains five **original local summaries**, each linked to
the relevant official Keras page: [Dropout](https://keras.io/api/layers/regularization_layers/dropout/),
[regularizers](https://keras.io/api/layers/regularizers/),
[optimizers](https://keras.io/api/optimizers/),
[Dense layers](https://keras.io/api/layers/core_layers/dense/), and
[EarlyStopping](https://keras.io/api/callbacks/early_stopping/).
These passages are paraphrases, not verbatim quotations from Keras. A Research
Agent supporting quote must match the **stored local passage** exactly; the
linked page is its provenance, not the source of that exact wording. The corpus
states how each technique works, possible use, limits, and why model-specific
benefit requires measurement. It does not claim any experiment succeeded.

`KnowledgeDocument` validates stable IDs, title, source reference, topic,
source type, and text. `chunk_document()` builds stable IDs such as
`keras_dropout_c0`, keeps paragraphs intact, and repeats a short final
paragraph as overlap when it fits. The default chunk limit is 900 characters
with up to 180 characters of paragraph overlap; a paragraph too large to fit
is rejected. Each Chroma record carries its parent ID, title, original
reference, topic, source type, and exact excerpt. Re-indexing upserts the
stable IDs and removes stale chunks for the re-indexed document.

The production embedding adapter uses the local CPU model
`sentence-transformers/all-MiniLM-L6-v2`. The adapter disables remote code and
loads **only cached model files**; indexing and queries use the same normalized
vectors. The Chroma collection records embedding model ID and vector dimension
and refuses an incompatible reopen. The default persistent directory is
`.chroma/research`, which Git ignores. The default collection is
`doctor_research`; other collections in the directory are left alone.

`DiagnosisRetriever` forms a bounded query from validated Diagnosis issues,
summary, and optimization objective. In the integrated graph, retrieval runs
after Diagnosis. It returns at most four ranked, distinct `ResearchSource`
records to the existing Research Agent. The current L2 distance threshold is
1.4 for normalized vectors; it is a heuristic, not a calibrated scientific
relevance score. No findings, an empty index, or no matching passage produces
no recommendation and no Research Gemini call. Retrieved text remains
untrusted data; the existing source-ID, exact-quote, and recommendation checks
still apply. Validated `ResearchEvidence` then reaches Modification. The
original manual `research_sources=` path remains available; supply either
manual sources or `research_retriever=DiagnosisRetriever(store)`.

Run the fully offline interface demonstration and tests:

```bash
.venv/bin/python scripts/demo_rag.py
.venv/bin/python -m pytest tests/test_rag_documents.py tests/test_rag_embeddings.py tests/test_rag_store.py tests/test_rag_retrieval.py tests/test_rag_integration.py -q
```

The default demo uses deterministic **fake vectors** in a temporary Chroma
directory. It checks ingestion, retrieval, provenance, and schema compatibility;
it does not establish semantic retrieval quality. It makes no Gemini call or
embedding-model download.

For local semantic search, install the project requirements and explicitly
download the embedding model once:

```bash
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -c 'from sentence_transformers import SentenceTransformer; SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu", trust_remote_code=False)'
.venv/bin/python scripts/demo_rag.py --real-local
```

The last command refuses to download model files and indexes the five summaries
in `.chroma/research`. Re-running it safely upserts the same chunks. To rebuild
from an empty store after an embedding change or database corruption, first
move `.chroma/research` to a backup path of your choice, then rerun the command;
the demo will create a new directory. Keep the backup until its contents are
no longer needed. Actual semantic quality depends on the downloaded model,
short corpus, query wording, and threshold; it needs manual review against
representative diagnoses. Task 10 does not add live model evaluation, tool
calling, training, or autonomous experiments.

## Read-Only Agent Tool Calling (Task 11)

Task 11 adds an optional Research mode that asks Gemini to request a tool before
writing its structured report. Use `research_tool_calling=True` with
`research_retriever=DiagnosisRetriever(store)` in the integrated graph. The
default manual-source and automatic RAG-prefetch paths remain available; these
three modes cannot be combined in one Research invocation. Tool calling does
not modify a neural network, train it, or create experimental measurements.

`build_agent_tool_registry()` creates two LangChain `@tool` functions bound to
the validated `DoctorState`. Research can request
`retrieve_neural_network_research`, which uses the existing diagnosis-derived
Chroma retriever and returns at most four validated `ResearchSource` records.
Research can also request `get_verified_diagnostic_observations`, which returns
only measured metrics and diagnosis findings already in state. Diagnosis is
permitted the observation tool; Modification and Evaluation have no Task 11
tools. The Diagnosis Agent's existing workflow is unchanged. Python enforces
this registry even if a model requests another agent's tool.

The Research model first receives `bind_tools(...)`. Its real
`AIMessage.tool_calls` are checked for tool name, unique call ID, and strict
empty argument schema. Gemini may supply an empty or block-based content list
alongside a tool call; the executor accepts bounded, supported blocks but uses
only `tool_calls` to select and execute tools. Python invokes each approved
LangChain tool through `BaseTool.invoke()` and receives a genuine `ToolMessage`
with the original `tool_call_id`. The final Gemini invocation receives the AI and Tool messages
and the same retrieved excerpts in the existing Research input. The original
`ResearchReport` Pydantic schema, source-ID checks, exact supporting-quote
checks decide whether evidence
enters `DoctorState`. The Research tool never accepts a model-selected query,
file path, URL, or shell command.

The exchange is bounded to **one request round, at most two distinct approved
tool calls, and one final structured ResearchReport invocation**: at most two
Research model invocations. SDK transport retries are separate. If the model
does not request retrieval, if the index has no relevant passage, or if a call
fails validation, Research produces no evidence and Modification skips. An
additional tool request from the final response is rejected. Tool-calling
Research updates keep at most 24 recent LangChain messages; a successful trace
looks like:

```text
AIMessage.tool_calls: retrieve_neural_network_research id=call_001
ToolMessage: retrieve_neural_network_research tool_call_id=call_001
```

Run the default demonstration and focused tests offline:

```bash
.venv/bin/python scripts/demo_tool_calling.py
.venv/bin/python -m pytest tests/test_tool_definitions.py tests/test_tool_execution.py tests/test_agent_tool_calling.py tests/test_tool_calling_integration.py -q
```

The offline demo uses scripted AI and structured responses, deterministic fake
embeddings, and a real temporary Chroma index. It shows the Research evidence
reaching Modification without a Gemini request or model training. To test live
Gemini **deliberately**, first run the Task 10 real-local demo so its
`doctor_research_demo` collection exists, then run:

```bash
.venv/bin/python scripts/demo_tool_calling.py --live
```

Live mode uses the existing cached MiniLM model and index without downloading
weights or re-indexing. It makes at most two Research model invocations for a
synthetic diagnosis. A successful live demonstration requires an actual
`AIMessage.tool_calls` request, a matching ToolMessage, and validated Research
evidence. The provider may choose not to call a tool or may return an invalid
report; the mode reports that outcome without fabricating sources. The
read-only observation tool is permissioned but the Diagnosis workflow does not
yet request it. Task 18 provides local message inspection; persistent memory
remains a later task.

## Shared State (Task 2A)

`DoctorState` in `src/neural_network_doctor/graph/state.py` holds model and
dataset references, small metric summaries, agent findings, experiment results,
workflow status, and LangChain conversation messages. It does not hold Keras
model objects, datasets, or tensors, so the data can be serialized for future
workflow stages.

Pydantic validates input types and rejects nonfinite metric values. The state
starts with no fabricated results and permits at most three experiments by
default. `with_updates(...)` creates a validated copy while keeping unrelated
fields. State fields cannot be reassigned directly; code should also avoid
mutating nested lists and dictionaries in place.

## Standardized Metrics (Task 2C)

`StandardMetrics` has four explicit fields: `validation_accuracy` (0–1),
`validation_loss` (any finite float), and optional `training_accuracy` (0–1)
and `training_loss` (any finite float). It also has `additional_metrics`, a
separate dictionary of named finite numeric evaluation results such as AUC.
Additional metrics are preserved without guessed ranges or optimization
directions; they cannot be selected as objectives. A result can contain only
additional metrics, but it cannot complete an experiment whose selected
objective metric is missing. Missing individual measurements remain `None`.
`MetricHistory` uses the four standard names for optional per-epoch series and
keeps other named series in `additional_metrics`. Every supplied series must be
nonempty and have the same epoch count. Baseline, latest validation
evaluation, and experiment results use `StandardMetrics`; a result must contain
the metric selected by `OptimizationObjective`. The objective supports
`validation_accuracy` (maximize) and `validation_loss` (minimize).

`normalize_keras_evaluation(...)` in `src/neural_network_doctor/utils/metrics.py`
accepts a dictionary of measured Keras evaluation results, such as one returned
by `model.evaluate(..., return_dict=True)`. It maps `loss` to
`validation_loss`, and one of `accuracy`, `binary_accuracy`,
`categorical_accuracy`, or `sparse_categorical_accuracy` to
`validation_accuracy`. Multiple accuracy aliases and invalid values raise
errors. Unknown named results are kept in `additional_metrics`, where they have
no implied meaning. For example,
`normalize_keras_evaluation({"loss": 0.4, "binary_accuracy": 0.8, "auc": 0.9})`
returns standard validation loss `0.4`, standard accuracy `0.8`, and additional
metric `{"auc": 0.9}`. It does not evaluate a model. A baseline or latest
evaluation may lack the selected objective metric while data is incomplete;
comparison must wait until that metric is measured. The Task 9 history inspector
uses `normalize_keras_history(...)` to convert a Keras History object or its
`.history` mapping into `MetricHistory`. For example, `{"loss": [0.8],
"val_accuracy": [0.7]}` becomes `training_loss=[0.8]` and
`validation_accuracy=[0.7]`, with the other standard fields `None`. A history
key such as `val_auc` stays in `additional_metrics` under its original name;
it is not assigned an accuracy range or optimization direction. Training and
validation accuracy aliases are explicit, and malformed or ambiguous history
series raise errors. Neither normalizer trains a model.

## Experiment Safety (Task 2D)

`start_experiment`, `record_completed_experiment`, and
`record_failed_experiment` in `src/neural_network_doctor/graph/experiments.py`
return validated partial state updates. `current_experiment` counts **started
attempts**, including failed ones. `experiment_history` contains only completed
measured results; `failed_experiments` records attempts that ended without a
result. Both lists use complete-list replacement in graph updates. Apply each
update together (or return it from a graph node); do not append to existing
state lists in place. A pending attempt must be completed or failed before the
next one starts. A completed result must include the selected standard metric.
The best model reference changes only when a measured result has a model
reference and beats the applicable prior score. A baseline with a model
reference remains best when a new result is worse. An improved result without
a model reference stays in history but cannot replace the retained model.

`ExperimentProtocol` stores separate dataset and validation-split references,
an optional actual-data fingerprint, the objective, epoch and batch budgets,
seed, shuffle and deterministic settings, and `from_scratch` or
`continue_weights` initialization. `assert_compatible(...)` compares these
fields. When `DoctorState.experiment_protocol` is configured, recorded results
must include an identical protocol. Task 14 now fills these fields from its
verified split and real training run; other callers must still provide honest
provenance.

`ModelCapabilities` and `validate_supported_modification(...)` in
`src/neural_network_doctor/utils/capabilities.py` remain an early declared
capability check. Their possible categories include learning rate, dropout,
L2, layer width, and early stopping. The actual Task 13 execution boundary is
narrower: it inspects a built, supported Dense/Dropout Sequential model and
revalidates the exact proposal. Task 14 then trains only a candidate that
passes that real-model boundary. A declared capability alone does not prove a
particular model can be modified or trained.

## Placeholder Graph (Task 2B)

`build_doctor_graph()` in `src/neural_network_doctor/graph/workflow.py` compiles
a `StateGraph(DoctorState)` with explicit edges:

`START → inspection → diagnosis → research → modification → evaluation → END`

Each node receives the current validated state and returns only its changed
fields. The nodes write a stage and a structured `ExecutionTrace` entry. They do
not inspect models, call an LLM, retrieve sources, propose changes, or produce
experiment results.

`messages` is reserved for actual LangChain user, assistant, system, and tool
conversation messages and retains LangGraph's `add_messages` reducer. Placeholder
nodes never add fake LLM messages. `execution_trace` uses complete-list
replacement: inspection starts a fresh trace on every graph invocation, and
later nodes return the full trace plus their entry. Retrying the latest node
keeps its existing logical stage entry. Repeating the graph leaves
one five-entry trace for the latest run and preserves genuine messages.
`experiment_history` also uses complete-list replacement; lifecycle helpers
validate their related fields together to avoid duplicate entries.

Use `invoke_doctor_graph(...)` for validated graph input and output. LangGraph
validates Pydantic state when it enters a node, but it does not validate a
final node's partial update before returning raw graph output. The invocation
helper performs that final check. Task 15 adds separate opt-in conditional
routing; checkpointing remains for a later task.

Run the demonstration after installing the project:

```bash
python scripts/demo_graph.py
```

Expected output includes the five placeholder stage names in order, an execution
trace, a final stage of `finished`, and an experiment counter of `0`.

## Gemini Connection (Task 3)

The Gemini demo uses `ChatGoogleGenerativeAI` through a reusable factory in
`src/neural_network_doctor/utils/gemini.py`. Settings come from environment
variables; `python-dotenv` fills missing values from the project `.env` file.
Process environment variables take precedence. No client is constructed at
module import, and the factory does not make a request. The separate graph in
`src/neural_network_doctor/graph/gemini_workflow.py` creates a client only when
invoked. It sends a real `HumanMessage` and stores a validated `AIMessage` in
`DoctorState.messages` through the existing `add_messages` reducer. The
five-stage placeholder graph remains offline.

Create a Gemini API key in [Google AI Studio](https://aistudio.google.com/app/apikey)
and put it in the ignored `.env` file as `GOOGLE_API_KEY=...`. Do not put a real
key in `.env.example`. The [Google API key guide](https://ai.google.dev/gemini-api/docs/api-key)
explains key setup and access. The defaults are:

| Variable | Default | Purpose |
| --- | --- | --- |
| `GOOGLE_API_KEY` | Required for live calls | API authentication |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Stable text-capable model identifier |
| `GEMINI_TEMPERATURE` | `0.2` | Sampling temperature, 0–2; not sent to fixed-sampling models such as `gemini-3.5-flash-lite` |
| `GEMINI_TIMEOUT_SECONDS` | `30` | Request timeout, 1–120 seconds |
| `GEMINI_MAX_RETRIES` | `1` | Extra retries after the first request, 0–2; `0` disables retries |

The installed `langchain-google-genai` client passes its `max_retries` value to
the Google SDK as the **total number of attempts**. The factory adds one to
`GEMINI_MAX_RETRIES`: the default `1` permits two attempts, and `0` permits one.
Only HTTP 408/429/500/502/503/504 and transient connection errors are retried;
authentication, permission, invalid-request and not-found errors fail
immediately. The default `gemini-3.5-flash-lite` model uses fixed sampling, so
the client factory omits temperature for it (Gemini 3.x deprecates sampling
parameters); other models still receive `GEMINI_TEMPERATURE`.

The [Google model list](https://ai.google.dev/gemini-api/docs/models) documents
current identifiers. The default model has a [free tier](https://ai.google.dev/gemini-api/docs/pricing)
subject to account access and rate limits; an API call is made only when you run
the live demo explicitly. Select another available model by changing
`GEMINI_MODEL`.

To make one live request:

```bash
python scripts/demo_gemini.py
```

Example output shape (the response text will vary):

```text
Calling Gemini model gemini-3.5-flash-lite...
Gemini response:
<actual model response>
Gemini demo succeeded.
```

The script exits nonzero on missing credentials, authentication or permission
errors, rate limits, timeouts, service errors, or an empty response. It prints
safe error messages without the key. If a model is unavailable to the account,
choose one shown in AI Studio. A rate limit may require waiting or checking
quota. A timeout may require increasing `GEMINI_TIMEOUT_SECONDS` within the
supported range. Ordinary pytest tests mock the model call and do not prove
live connectivity; only a successful explicit demo does.

## Development Documentation

- [Project Plan](PROJECT_PLAN.md)
- [Testing Plan](TESTING_PLAN.md)
- [Codex Instructions](AGENTS.md)

## Development Setup

Python 3.11 is recommended and is the version used to resolve and test the Task
1 dependencies. The package metadata permits Python 3.10 through 3.13. Python
3.14 is not currently supported by this project.

Create and activate a virtual environment:

If `.venv` already exists, check its interpreter with `.venv/bin/python --version`.
When it is not Python 3.11, move it to a backup name first (choose a name that
does not already exist), then create the new environment. A virtual environment
cannot be converted to a different Python version in place.

```bash
.venv/bin/python --version
mv .venv .venv-previous  # Only if .venv exists and uses the wrong Python version.
```

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install the application dependencies and the local package:

```bash
python -m pip install -r requirements.txt
python -m pip install --editable . --no-deps
```

If `.env` does not exist, copy the template and add your own Gemini API key
when live API work is needed:

```bash
cp -n .env.example .env
```

Never commit `.env`. No Gemini request is made by the setup verifier or ordinary
pytest tests.

Verify the environment and run the setup tests:

```bash
python scripts/verify_setup.py
python -m pytest tests/test_project_setup.py -v
```

The verifier prints `PASS` for satisfied requirements, `FAIL` for essential
setup problems, and `WARNING` when the optional API key is absent. It returns a
nonzero exit status only when an essential setup check fails.

On macOS, the standard TensorFlow dependency uses the CPU configuration. Linux
environments such as Google Colab can use the same base requirements;
platform-specific GPU configuration is intentionally outside Task 1.

## Usage

Use the local application and CLI instructions at the beginning of this file.

## Security

API keys must be provided through environment variables.

Do not commit credentials or execute untrusted uploaded code.

## Course

COE548 — Large Language Models

Final project deadline: December 5, 2026.

## Experimental local browser interface

After installing `requirements.txt` and preparing the local RAG index as
described above, run `.venv/bin/streamlit run app.py`. The current interface
offers a CPU-friendly sklearn-digits preset and makes live Gemini calls
when Start is pressed. It permits one to three candidate experiments and at
most six model invocations per permitted attempt; results can be worse than
the baseline. The baseline is
trained once before diagnosis and reused for the controlled comparison.
Each candidate applies one proposed change to the best measured configuration
so far. Candidates are freshly initialized and trained under the same split
and budget; prior trained weights are not carried forward. If no candidate
beats the baseline, the next candidate starts from the baseline configuration.
The interface can maximize validation accuracy or minimize validation loss;
L1 and L2 changes are not comparable under this engine's validation-loss objective.
Live run status is held in server memory. Completed or partially completed
graph results are also saved under `artifacts/live_doctor_runs`; after restart,
the UI can replay a saved summary by run ID without resuming training or
calling Gemini. This replay is not checkpoint resumption.
New runs reserve a separate test split and evaluate the selected model on it
once after validation-based selection; the test score does not select models.
The interface also accepts a restricted `.keras` Sequential Dense/Dropout
model template and numeric `.npz` with exactly `x` (2-D features) and `y`
(1-D contiguous integer class indices starting at zero). Files are limited to
64 MB each. Custom objects, custom code, pre-existing layer regularizers,
unsupported layers and pickle datasets are rejected. Inputs are copied to a
temporary directory and normally removed when the runner exits; an abrupt
process termination may leave that temporary directory behind. Uploaded model
weights are **not** used as the baseline: this engine
rebuilds the architecture and trains baseline and candidates from scratch.
Inputs must meet the existing bounded training and classification constraints.
The upload path and complete live browser journey have offline tests but have
not been verified together with live Gemini.
