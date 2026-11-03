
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

Task 1 (project initialization) and Task 2A (shared state) are implemented.
The repository currently provides the Python package structure, dependency and
environment configuration, a setup verifier, and a validated Pydantic state.

The neural-network inspection, agents, LangGraph workflow, RAG, model
modification, training, evaluation, and memory features remain planned. Task 2B
will build and test the graph nodes and edges.

## Shared State (Task 2A)

`DoctorState` in `src/neural_network_doctor/graph/state.py` holds model and
dataset references, small metric summaries, agent findings, experiment results,
workflow status, and LangChain conversation messages. It does not hold Keras
model objects, datasets, or tensors, so the data can be serialized for future
workflow stages.

Pydantic validates input types and rejects nonfinite metric values. Accuracy,
precision, recall, F1, and AUC are represented on a 0–1 scale; an optimization
objective specifies whether its metric is minimized or maximized. The state
starts with no fabricated results and permits at most three experiments by
default. `with_updates(...)` creates a validated copy while keeping unrelated
fields. State fields cannot be reassigned directly; code should also avoid
mutating nested lists and dictionaries in place.

Task 2B must decide how graph updates accumulate `messages` and
`experiment_history`; without reducers, LangGraph replaces these fields when a
node updates them. Graph execution, routing, and checkpointing have not yet
been implemented or tested.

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
