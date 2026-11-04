
# AI Neural Network Doctor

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

Task 1 (project initialization) and Task 2 (shared state, graph foundation, and
metric standardization) are implemented. The repository provides a validated
Pydantic state, a deterministic LangGraph demonstration, and a Keras metric
normalizer.

Real neural-network inspection, LLM agents, RAG, model modification, training,
evaluation, conditional routing, and memory remain planned.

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
and `training_loss` (any finite float). At least one validation metric must be
measured. Missing individual measurements remain `None`. `MetricHistory` uses
the same field names for optional per-epoch series. Baseline, latest validation
evaluation, and experiment results use `StandardMetrics`; a result must contain
the metric selected by `OptimizationObjective`. The objective supports
`validation_accuracy` (maximize) and `validation_loss` (minimize).

`normalize_keras_evaluation(...)` in `src/neural_network_doctor/utils/metrics.py`
accepts a dictionary of measured Keras evaluation results, such as one returned
by `model.evaluate(..., return_dict=True)`. It maps `loss` to
`validation_loss`, and one of `accuracy`, `binary_accuracy`,
`categorical_accuracy`, or `sparse_categorical_accuracy` to
`validation_accuracy`. Multiple accuracy aliases, unknown custom metrics, and
invalid values raise errors. It does not evaluate a model. A baseline or latest
evaluation may lack the selected objective metric while data is incomplete;
comparison must wait until that metric is measured. Future inspection tools
must convert raw Keras training history into `MetricHistory` before putting it
in state; there is no training-history normalizer yet.

## Placeholder Graph (Task 2B)

`build_doctor_graph()` in `src/neural_network_doctor/graph/workflow.py` compiles
a `StateGraph(DoctorState)` with explicit edges:

`START → inspection → diagnosis → research → modification → evaluation → END`

Each node receives the current validated state and returns only its changed
fields. The nodes write a stage and a clearly labeled trace message. They do
not inspect models, call an LLM, retrieve sources, propose changes, or produce
experiment results.

The `messages` field uses LangGraph's `add_messages` reducer, so new messages
accumulate and repeated placeholder messages with the same ID replace their
previous copy. `experiment_history` uses complete-list replacement rather than
an append reducer. No placeholder node changes it; future experiment code must
validate the new list together with `current_experiment` before returning both
fields as an update. This avoids duplicate entries when a node runs again.

Use `invoke_doctor_graph(...)` for validated graph input and output. LangGraph
validates Pydantic state when it enters a node, but it does not validate a
final node's partial update before returning raw graph output. The invocation
helper performs that final check. Conditional routing and checkpointing remain
for later tasks.

Run the demonstration after installing the project:

```bash
python scripts/demo_graph.py
```

Expected output includes the five placeholder stage names in order, a final
stage of `finished`, and an experiment counter of `0`.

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

Copy the environment template and add your own Gemini API key when API work is
needed:

```bash
cp .env.example .env
```

Never commit `.env`. A key is optional for Task 1, and no Gemini request is made
by the setup verifier or tests.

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

Usage instructions will be added as features are completed.

## Security

API keys must be provided through environment variables.

Do not commit credentials or execute untrusted uploaded code.

## Course

COE548 — Large Language Models

Final project deadline: December 5, 2026.
