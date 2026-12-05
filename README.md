# Neural Network Doctor

A multi-agent LLM application (LangGraph + LangChain + Gemini) that **diagnoses
a poorly performing Keras classifier, researches remedies with vector RAG,
proposes and runs controlled experiments, and evaluates the measured results**
within a fixed budget. COE548 final project.

What it is, precisely: LLM-guided **diagnosis and guided tuning** of
TensorFlow/Keras Sequential Dense/Dropout classifiers. Agents choose among 12
validated, single-operation changes (learning rate, optimizer, gradient
clipping, momentum, Adam betas, dropout, L1, L2, hidden-layer width,
activation, initializer, early stopping). It is **not** an open-ended
architecture search: it does not add or remove layers. Python trains every
candidate and owns all measurements; LLM output is treated as hypotheses, and
improvement is never guaranteed.

---

## How it works

```mermaid
flowchart LR
    S([START]) --> B[baseline<br/>Python: train + measure]
    B -- blocking error --> F
    B --> D[Diagnosis agent<br/>structured output]
    D --> R[Research agent<br/>tools: vector RAG + observations]
    R --> M[Modification agent<br/>structured output]
    M --> RT{route<br/>conditional}
    RT -- continue --> X[experiment<br/>LLM calls run_verified_experiment<br/>Python trains + measures]
    RT -- finish --> F[finalize<br/>verified report]
    X --> E[Evaluation agent<br/>structured output]
    E -- continue & budget left --> D
    E -- stop / budget spent --> RT
    F --> END([END])
    F -. same thread .-> Q[Explainer<br/>follow-up Q&A]
```

| Agent | Responsibility | Tools | Output |
|---|---|---|---|
| Diagnosis | Interprets architecture and training curves; separates *confirmed* observations from *suspected* causes | none | `DiagnosisReport` (Pydantic) |
| Research | Writes its own search query, retrieves from a local Chroma vector index, grounds each recommendation in a quoted excerpt | `retrieve_neural_network_research(query?)`, `get_verified_diagnostic_observations` | `ResearchReport` (Pydantic) |
| Modification | Proposes up to 3 single-operation experiments, each tied to research evidence; then **chooses which to run** via a tool call | `run_verified_experiment(proposal_index)` (custom) | `ModificationReport` (Pydantic) + tool call |
| Evaluation | Interprets Python-verified comparisons (vs baseline **and** vs parent configuration) and recommends continue/stop | none | `EvaluationReport` (Pydantic) |
| Explainer (optional) | Answers follow-up questions on the **same checkpointed thread** | none | chat answer |

Python, not the LLM, owns: training, metrics, comparisons (exact decimal
arithmetic), the 3-attempt budget, routing safety checks and best-model
selection. A held-out test set is split off before training and used once, on
the selected model only.

Main code paths: `scripts/live_doctor_4_agents.py` (runner) →
`src/neural_network_doctor/graph/improvement_loop.py` (LangGraph `StateGraph`).

## Course requirements map

| Requirement | Where |
|---|---|
| ≥3 distinct LLM agents | `agents/diagnosis.py`, `agents/research.py`, `agents/modification.py`, `agents/evaluation.py` |
| Graph, nodes, edges, conditional edges | `graph/improvement_loop.py` (`add_conditional_edges` after baseline, route, experiment, evaluation) |
| Shared Pydantic state (multiple types, Optional, partial updates) | `graph/state.py` (`DoctorState`); nodes return only changed fields |
| MemorySaver checkpointing + continuity | `graph/memory.py` (`make_checkpointer`), `graph/followup.py` (follow-up on the same thread) |
| ≥3 tools, vectorized RAG, custom tool, different toolsets | `tools/agent_tools.py`, `tools/experiment_tool.py`, `rag/` (MiniLM embeddings + Chroma) |
| Structured output (Pydantic) | each agent's `*Report` schema via `with_structured_output` |
| Message types and tool calls printed during execution | runner console `[MSG]` lines (System, Human, AI tool-call request, AI response, Tool result, parsed schema) |
| Prompting, conversation management | role prompts in `agents/*.py`; `trim_messages` in `graph/followup.py` |
| Error handling and safeguards | sanitized API errors (`utils/api_diagnostics.py`), retries + pacing (`utils/gemini.py`), labelled fallbacks, upload allowlist (`tools/user_inputs.py`) |

---

## Setup

Requirements: Python 3.10–3.13 (tested on 3.11), macOS or Linux, ~3 GB disk
(TensorFlow), and a Google Gemini API key ([Google AI Studio](https://aistudio.google.com/apikey)).

```bash
git clone https://github.com/anna-j-makhlouf/Neural_Network_Doctor_Multi_Agent.git
cd Neural_Network_Doctor_Multi_Agent
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
cp .env.example .env          # then put your key in .env (never commit it)
```

`.env` settings:

| Variable | Default | Meaning |
|---|---|---|
| `GOOGLE_API_KEY` | — (required) | Gemini Developer API key |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Model id |
| `GEMINI_TEMPERATURE` | `0.2` | Not sent to fixed-sampling models such as the default |
| `GEMINI_TIMEOUT_SECONDS` | `30` | Per-request timeout (1–120) |
| `GEMINI_MAX_RETRIES` | `1` | Extra attempts after HTTP 408/429/5xx or connection errors (0–2) |
| `GEMINI_REQUESTS_PER_MINUTE` | `10` | Client-side pacing shared by all agents; `0` disables |

One-time local RAG setup (no Gemini calls). Download the embedding model, then
build the vector index under `.chroma/`:

```bash
python -c 'from sentence_transformers import SentenceTransformer; SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")'
python scripts/demo_rag.py --real-local --expanded     # indexes 53 knowledge documents
python scripts/verify_setup.py                          # optional: checks packages, files, key presence
```

Re-run the index command after editing files in
`src/neural_network_doctor/rag/knowledge_base/`.

## Run

**Command line** (calls Gemini and trains small models on CPU):

```bash
python scripts/live_doctor_4_agents.py --live --max-experiments 1 --preset unstable \
    --follow-up "Why was this change chosen, and how confident should I be?"
```

Useful options: `--max-experiments 1|2|3`, `--preset slow|unstable|narrow|regularized|overfit|healthy`
(digits starting configurations), `--objective validation_accuracy|validation_loss`,
`--epochs`, `--seed`, `--inspect-execution` (save message previews and checkpoint
history in the run summary), `--quiet-messages`, `--model-file model.keras
--dataset-file data.npz` (your own Dense/Dropout template and numeric data).
Without `--live` nothing is called or trained.

The epoch budget (default 10) is the same for the baseline and every candidate,
so comparisons stay fair; agents cannot change it. Python checks whether the
baseline was still learning when training ended (or had stalled) and gives that
to the agents; if it had not converged, the final report recommends re-running
with more epochs. After baseline training Python also measures whether the
model predicts only one class (accuracy stuck at the most common class's share)
and whether the input features look unscaled; agents get these facts, and the
report tells you to standardize the features, which no agent change can do.

Each run writes `artifacts/live_doctor_runs/<run_id>/` (models, metadata,
`run_summary.json`). Abridged real output from live runs on 2026-12-04:

```text
Gemini model: gemini-3.5-flash-lite; transient-error retries per call: 2; client-side pacing: 10.0 requests/minute; max invocations: 7
[MSG] research · iteration 1 · output · AIMessage[tool-call request] · ...
      tool_call → retrieve_neural_network_research({"query": "Verify learning rate stability and robustness across multiple random seeds"}) ...
[MSG] research · iteration 1 · input · ToolMessage[tool result] · '{"sources": [...]}'
      answers call_id=call_1153... from tool retrieve_neural_network_research
[MSG] experiment-tool-selection · iteration 1 · output · AIMessage[tool-call request] · ...
      tool_call → run_verified_experiment({"proposal_index": 1}) call_id=call_1119...
[MSG] evaluation · iteration 1 · output · parsed EvaluationReport (Pydantic structured output) · ...
=== FOLLOW-UP ON THE SAME CHECKPOINTED THREAD ===
Thread 944dcd39fdca: checkpoints 11 → 14; messages now 6
Baseline validation accuracy: 0.7674   Candidate 1 validation accuracy: 0.9132
Final held-out test metrics: {'accuracy': 0.9111, 'loss': 0.2703}
COMPLETE: all four Gemini agents produced validated results and real candidate training completed.
```

**Ready-made test cases:** `test_cases/T01…T10` contain ten flawed (and one healthy)
models with datasets: low/high learning rate, underfitting, excessive dropout,
unscaled inputs, single-class collapse and more. Upload one in the browser or pass
`--model-file`/`--dataset-file`; see `test_cases/README.md` for expected issues
and recorded results.

**Browser interface** (same runner, started in the background):

```bash
streamlit run app.py      # http://127.0.0.1:8501
```

New investigation → choose a digits preset (or upload a template + data),
budget, objective and an optional follow-up question → Start. Saved
investigations can be reopened without training or API calls.

## Tests

```bash
python -m pytest -q          # 948 offline tests, ~2 minutes on CPU, no API calls
```

Routine tests use scripted LLM responses and tiny real Keras models. An opt-in
live smoke test runs the production agent nodes against real Gemini (about 5
calls, no training); it is skipped unless enabled:

```bash
RUN_LIVE_GEMINI=1 python -m pytest tests/live -m live -q
```

Full live runs were verified separately with the runner; recorded results for the
ten test cases are in [`test_cases/README.md`](test_cases/README.md).

## Cost and limits

- Gemini calls per run: at most 6 per experiment attempt (Research uses 2) plus
  1 per follow-up; a 3-attempt run with a follow-up used 19 calls and ~34k tokens.
  `gemini-3.5-flash-lite` has a free tier; paid usage is billed per token by Google.
- Training is bounded: ≤20 epochs, ≤5,000 samples, ≤1M parameters, CPU is enough
  (a 3-attempt digits run takes ~2–3 minutes including pacing).
- Rate limits apply per Google project. Keep `GEMINI_REQUESTS_PER_MINUTE`
  at or below your project's RPM shown in AI Studio.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `GOOGLE_API_KEY is missing` | Put the key in `.env` (no quotes needed) |
| `Gemini authentication/permission failed` (401/403) | Check the key and that the Gemini API is enabled for its project |
| `model not found` (404) | Check `GEMINI_MODEL`; see [Gemini models](https://ai.google.dev/gemini-api/docs/models) |
| `rate limit or quota reached` (429) | Lower `GEMINI_REQUESTS_PER_MINUTE`, wait a minute, or check the daily quota |
| `temporarily unavailable` (503) | Transient; retried automatically. Re-run if it persists |
| `Expanded RAG collection is empty` | Run `python scripts/demo_rag.py --real-local --expanded` |
| `EmbeddingSetupError` | Run the one-time embedding download command above |
| TensorFlow install fails | Use Python 3.10–3.13 and upgrade pip (`python -m pip install -U pip`) |

## Project structure

```text
app.py                      Streamlit interface (starts the runner, shows results)
scripts/live_doctor_4_agents.py   Live runner: metering, message printing, follow-ups, summary
scripts/demo_*.py           Small offline demonstrations of individual components
src/neural_network_doctor/
  agents/                   Prompts, Pydantic schemas and validation for each agent
  graph/                    State, improvement loop (the application graph), follow-up,
                            routing, memory, inspection; *_workflow.py hold each agent's node
  tools/                    LangChain tools, Keras inspection/modification/training, input safety
  rag/                      Documents, embeddings, Chroma store, retrieval; knowledge_base/*.json
  utils/                    Gemini client (retries, pacing), API error sanitizing, metrics
test_cases/                 T01–T10 upload test cases (model + data + expected issue, recorded results)
tests/                      Offline pytest suite (agent_chain.py and placeholder_graph.py
                            are test-only harness graphs)
docs/                       Development plan and testing plan
```

## Limitations and responsible use

- Each comparison is one training run per configuration on one validation
  split and seed; observed differences may be run-to-run variation.
- Supported models: float32 Sequential Dense/Dropout classifiers compiled with
  binary, categorical or sparse categorical cross-entropy and an `accuracy` metric. Uploaded weights are not reused;
  uploaded models are rebuilt from an allowlisted config, never executed as code.
- The knowledge base contains 53 short original syntheses linked to their
  sources; it is advisory.
- Checkpoints are in memory (LangGraph `MemorySaver`) for the life of one runner
  process; saved run summaries are replays, not restored checkpoints.
- If the LLM fails to call retrieval or to select an experiment, Python uses a
  clearly labelled fallback recorded in the run's warnings.

## Acknowledgements

LangChain, LangGraph, Google Gemini API, TensorFlow/Keras, scikit-learn
(digits, wine and breast-cancer datasets), MNIST (LeCun et al.), Chroma, sentence-transformers (`all-MiniLM-L6-v2`),
Streamlit. Course examples: [COE549 repository](https://github.com/samer-saabjr/COE549).
Knowledge-base entries are original summaries citing TensorFlow, Keras and
Google ML documentation.
