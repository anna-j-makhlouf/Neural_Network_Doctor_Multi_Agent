# Neural Network Doctor — Project Evidence

## Purpose

The application investigates whether collaborating language-model agents can
propose useful changes to an existing classifier and test them with controlled
experiments. It does not guarantee improvement or claim a novel or optimal
architecture-discovery method.

## System

The shared `DoctorState` is a Pydantic model containing model and dataset
descriptions, metrics, agent outputs, attempt history, messages and routing
decisions. The live improvement graph connects Diagnosis, Research,
Modification, an experiment tool, Evaluation and conditional routing. A
continuing evaluation can return to the first three agents with measured
experiment feedback; this adaptive path has offline mocked-agent coverage but
has not yet been tested with multiple live iterations. The existing separate
memory graph uses LangGraph `InMemorySaver` and provides thread isolation and
message inspection. The improvement graph also accepts an in-memory saver and
thread ID; the demo runner uses one for its process lifetime. The browser cannot
yet inspect or resume those runner checkpoints after the process exits.

Research uses a local Chroma vector index and sentence-transformer embeddings.
The Research Agent requests a retrieval tool and receives matching tool
messages. Modification chooses an allowlisted structured operation. The
experiment tool executes a single authorized request through Keras; Python
owns the training protocol, metrics, comparison and best-model selection.
Agents use Pydantic structured output. Their interpretations can be wrong;
source IDs and exact research quotations, parameter contracts and execution
limits remain checked. Messages and source excerpts are untrusted input.

```mermaid
flowchart LR
  D[Diagnosis] --> R[Research and retrieval tool]
  R --> M[Modification]
  M --> Q{Budget and routing}
  Q -->|continue| T[Experiment tool: baseline and candidate]
  T -->|completed or recorded failure| E[Evaluation]
  T -->|blocking error| Q
  E -->|continue| D
  E -->|stop| Q
  Q -->|finish| F[Measured report and best model]
```

The separate read-only memory graph is not part of these edges. The live
runner uses an in-memory checkpointer for the improvement graph while its
process is alive. Models and data remain outside the shared state.

## Observed live experiment

One authorized run, `53fe0a495e8a`, used local sklearn digits and six Gemini
model invocations. A separately trained diagnostic clone measured 10.56%
validation accuracy. The controlled baseline measured 15.00%; a candidate
with the Gemini-selected Adam learning rate of 0.001 measured 87.50% after
five epochs on the same validation split and protocol. Research retrieved local
Keras documentation summaries, and Gemini selected the experiment through a
tool call. The original source model remained unchanged. The candidate model
was retained. The run stopped because its one-candidate budget was exhausted.

The deliberately weak baseline used learning rate 0.00001. Gemini incorrectly
described 0.001 as a lower rate; this is an agent error, not a measured fact.
One seed and one candidate do not establish general superiority. The fixed
validation split was used for selection; no independent final test evaluation
was reported. No comparative random-search or single-agent study was run.
Since that run, the workflow was changed to train one baseline before diagnosis
and reuse it for comparison. Real Gemini runs subsequently verified that path,
including separate held-out test evaluation and a browser-started run.

| Live run | Seed | Baseline validation | Candidate validation | Selected model held-out test |
| --- | ---: | ---: | ---: | ---: |
| `b648b399a0b5` | 42 | 0.1458 | 0.9653 | 0.9500 |
| `b93af9837ace` | 7 | 0.1424 | 0.9514 | 0.9667 |
| `84342c27b3c2` | 42 | 0.1458 | 0.8819, 0.1458 | 0.8194 |
| `03fb1a3b0ccc` | 7 | 0.1424 | 0.8403, 0.1424 | 0.8278 |
| `f872a879c9fc` | 42 | 0.1458 | 0.8819, 0.1493 | 0.8194 |
| `891f860496a3` | 42 | 0.1458 | 0.8819, 0.1458 | 0.8194 |

These are small, deliberately weak-baseline examples. The two-attempt runs
used independent candidates, and the second proposed action did not preserve
the first candidate's successful learning-rate change. The agent still chose
that action after the protocol was explained; the system retained the best
measured model rather than assuming that the second candidate improved it.

For context, two offline scripted weak-baseline experiments used the same
learning-rate change of 0.003 (not an LLM choice): seed 42 changed validation
accuracy from 0.1500 to 0.9556, and seed 7 from 0.1194 to 0.9278. These
deliberately weak baselines show that the training and comparison pipeline can
measure improvement; they do not establish that the agents outperform another
method. A separate scripted normal-baseline run retained the baseline after
both candidates performed worse.

As a limited offline random-parameter comparison with the same two-attempt
training budgets, seed 42 sampled learning rate 0.0008285 and dropout 0.1100:
baseline 0.1500, best candidate 0.8556. Seed 7 sampled learning rate 0.00009365
and dropout 0.1603: baseline 0.1194, best candidate 0.1972. The operation
types were fixed and only their parameters were sampled; this is not a broad
random-search study or a statistically meaningful comparison with the live
agent run. Both use the older validation-only demo split.

After the independent-candidate runs above, the user authorized candidates
to build on the best measured configuration. In live run `9027b3aace5c`,
validation accuracy rose from 0.1458 baseline to 0.8819 and then 0.9583;
the last model measured 0.9222 on the held-out test set. In live run
`056ff811a0cd`, an early-stopping candidate inherited the first candidate's
learning rate and tied it at 0.8403 validation accuracy, so the first remained
the winner. In run `e193fee45855`, three candidates completed and the best
reached 0.8819 validation and 0.8861 held-out accuracy, but the last Gemini
Evaluation request was rate-limited. Python retained the measured winner;
no final AI interpretation was available. All candidates were initialized and
trained afresh, not continued from trained weights.

## Reproduction and limitations

Install `requirements.txt`, configure the Gemini key in `.env`, prepare the
cached local RAG index and run `.venv/bin/streamlit run app.py`. The current
interface offers a digits preset or a restricted uploaded architecture template
and numeric dataset, with one to three candidates and real Gemini calls after Start.
Uploaded weights are never read; baseline and candidates start from scratch.
Server memory is temporary; saved summaries can be replayed read-only after a
restart. Replay is not checkpoint resumption. Model and run artifacts are local.
See the README for full setup and index instructions. The supported model and
modification set is intentionally limited; the UI, upload path, and live multi-iteration
workflow have not yet received a complete browser-driven live verification.
Routine tests use mocks for provider calls. Team contributions were not supplied
and are not inferred here.

## Course evidence and remaining work

| Requirement | Evidence and status |
| --- | --- |
| Four distinct agents and structured output | Verified in the six-call live run; each agent uses a Pydantic report. |
| LangGraph state and conditional routing | Verified by the live one-attempt run and offline multi-attempt tests. |
| Three tools and distinct toolsets | Implemented in the agent tool registry and experiment tool; retrieval and experiment tools were used live. |
| Vector RAG | The live Research Agent used local embeddings and Chroma retrieval. |
| Memory and message inspection | Implemented and tested; improvement checkpoints are process-local and browser restoration is unfinished. |
| Iterative agent adaptation | Verified with two live iterations; candidate choices can still be poor or misunderstand the independent-run protocol. |
| Failure recovery | Injected candidate failure and later real training pass offline; live failure recovery remains unverified. |
| Browser experience | A real browser-started Gemini run completed; refresh preserved its run ID and the downloaded model matched and reloaded. Uploading a user model in a live run remains unverified. |
| Scientific comparison | One weak-baseline live result and scripted offline examples only; no matched multi-seed or search baselines. |

# Research corpus update

The application includes a separate expanded local Chroma collection with 50
technical summaries and syntheses. Retrieval uses local sentence-transformer
embeddings; adding knowledge does not itself guarantee better model outcomes.
Executable model changes remain limited to the existing supported operations.
