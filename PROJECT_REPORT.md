# Neural Network Doctor — Project Evidence

## Project overview

The application investigates whether collaborating language-model agents can
propose useful changes to an existing classifier and test them with controlled
experiments. It does not guarantee improvement or claim a novel or optimal
architecture-discovery method.

## System architecture

The shared `DoctorState` is a Pydantic model containing model and dataset
descriptions, metrics, agent outputs, attempt history, messages and routing
decisions. The live improvement graph connects Diagnosis, Research,
Modification, an experiment tool, Evaluation and conditional routing. A
continuing evaluation can return to the first three agents with measured
experiment feedback. Later live runs recorded multiple iterations, while
coverage of all possible failure and continuation paths remains incomplete. The existing separate
memory graph uses LangGraph `InMemorySaver` and provides thread isolation and
message inspection. The improvement graph also accepts an in-memory saver and
thread ID; the demo runner uses one for its process lifetime. The browser can
show summaries captured during an opted-in run, but cannot restore or resume
the runner's in-memory checkpoints after the process exits.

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
  B[Real baseline training] --> D[Diagnosis]
  D --> R[Research and retrieval tool]
  R --> M[Modification]
  M --> Q{Budget and routing}
  Q -->|continue| T[Experiment tool: candidate training]
  T -->|completed or recorded failure| E[Evaluation]
  T -->|blocking error| Q
  E -->|continue| D
  E -->|stop| Q
  Q -->|finish| F[Measured report and best model]
```

The separate read-only memory graph is not part of these edges. The live
runner uses an in-memory checkpointer for the improvement graph while its
process is alive. Models and data remain outside the shared state.

## State design and node descriptions

`DoctorState` contains optional model and dataset references, numerical metric
records and histories, lists of Pydantic findings and experiment records, a
bounded attempt counter, routing decisions and LangChain messages. Unavailable
observations remain absent rather than being fabricated. Nodes return partial
updates: baseline training records verified metrics and protocol; Diagnosis
records findings and a summary; Research records attributed evidence;
Modification records proposals; the experiment node records completed or
failed attempts; Evaluation records its interpretation and decision; routing
records whether to continue or finish and why. The message reducer preserves
message identity. Python enforces the experiment budget and selects the best
measured model.

## Tools, RAG, prompting and structured output

Toolsets differ by agent. Research binds `retrieve_neural_network_research`
(vector RAG) and `get_verified_diagnostic_observations`; it writes its own
retrieval `query` (one sentence, 3–300 characters), and its results are ranked
first and topped up with a diagnosis-derived query. Modification binds the
custom `run_verified_experiment` tool only in an authorized session.
Diagnosis and Evaluation receive their evidence in the prompt and use
structured output only (no tools). Tool calls use LangChain messages
and validated arguments. Diagnosis, Research, Modification and Evaluation use
Pydantic `DiagnosisReport`, `ResearchReport`, `ModificationReport` and
`EvaluationReport` outputs respectively. Prompts distinguish hypotheses from
measurements and provide the agent with the context it needs; Python owns
execution, numerical comparison and selection.

The current engine supports learning-rate, dropout, L1, L2, hidden-layer width,
hidden-layer activation, initializer, optimizer, gradient-clipping, SGD
momentum, Adam beta and early-stopping changes. Optimizer selection covers Adam,
SGD, RMSprop and AdamW. AdamW's decoupled weight decay is an optimizer setting,
distinct from an L2 kernel penalty. L1 and L2 changes are not compared using
total validation loss because their penalties change that loss. New optimizer
operations have local training and reconstruction checks, but were not selected
in the latest live demonstration.

## Message handling, checkpoints and conditional routing

During execution the runner prints every new LangChain message as a `[MSG]`
line classified as SystemMessage, HumanMessage, AIMessage[tool-call request]
(with tool name, arguments and call ID), AIMessage[response], or
ToolMessage[tool result] (with the call ID it answers). Structured-output calls
request `include_raw=True`, so the provider's actual AIMessage (with token
usage) is shown next to the parsed Pydantic object; agents still receive only
the parsed object. `--inspect-execution` additionally saves bounded, redacted
previews in the run summary. Previews can contain investigation context.

The improvement graph and an optional Explainer graph share one `MemorySaver`
(created by `make_checkpointer()`, which explicitly allow-lists the state's
Pydantic types for deserialization) and one thread ID. A follow-up question is
appended to the finished investigation's thread: LangGraph loads the
checkpointed state, the user's HumanMessage and the Explainer's AIMessage are
added by the message reducer, and earlier follow-up turns are replayed with
`trim_messages` under a token budget. The checkpoint history grows (for
example 11 → 14 checkpoints in run `944dcd39fdca`). Checkpoints live as long as
the runner process; a saved-summary replay in the browser is not a restore. Real routing records the decision, reason and attempt
count; the latest run terminated because its single-candidate budget was used.

## Live verification on 2026-12-04 (after reliability fixes)

All runs used `gemini-3.5-flash-lite`, local MiniLM/Chroma retrieval and real
Keras training on scikit-learn digits (seed 42).

| Run | Setup | Gemini calls | Outcome |
| --- | --- | ---: | --- |
| `944dcd39fdca` | `unstable` preset, 1 attempt, 1 follow-up | 7 | Complete. Early stopping selected; validation accuracy 0.7674 → 0.9132, held-out test 0.9111 (identical to the Nov 30 run `c0e54830112602`). Follow-up answered on the same thread (checkpoints 11 → 14). |
| `e5501cd1a4a6` | `slow` preset, loss objective, 3 attempts | 2 | Incomplete: after a prompt change the Research agent requested only the observations tool, so no evidence was produced and routing finished safely. Replaying the recorded input, the old prompt requested retrieval 1/3 times and the revised prompt 3/3; the revised prompt and a labelled Python retrieval fallback were then added. |
| `4c1dc5834b84` | same, 3 attempts | 18 | All three candidates trained. Research queries adapted each round (round 3: “regularization or learning rate schedule … after addressing the initial learning rate bottleneck”). Near the end Gemini returned rate-limit errors: the round-3 experiment selection fell back to Python (labelled warning) and the last Evaluation call failed, so the run was reported as PARTIAL. Client-side pacing (`GEMINI_REQUESTS_PER_MINUTE`) was then added. |
| `10d251e88983` | same, 3 attempts, 1 follow-up, pacing 10 RPM | 19 | Complete in 2 min 15 s with 1 SDK retry and no errors. Validation loss 2.3032 → 0.4191 (learning rate 0.001); the two later candidates, built on it, tied (early stopping, 0.4191) and slightly worsened (AdamW, 0.4199). Held-out test accuracy of the selected model 0.9000. ~34k tokens. |

The last run showed that the Evaluation agent judged later candidates only
against the baseline (“modifications are effective”). Evaluation facts now
include each candidate's parent configuration, `difference_from_parent` and
`outcome_vs_parent`, and the prompt asks the agent to judge an added operation
against its parent. Verified live in run `7fed024688d9` (2 attempts, 12 calls,
complete): the Evaluation agent reported that “Experiment 2 improved over
baseline but performed worse than its parent, experiment 1”.

## Earlier verified results

Two subsequent single-candidate live digits investigations used real Gemini
responses, local semantic retrieval and real Keras training. Both used six
Gemini invocations and recorded 11 in-memory checkpoint snapshots.

| Run | Starting condition | Change selected | Baseline validation accuracy | Candidate validation accuracy | Selected model held-out test accuracy |
| --- | --- | --- | ---: | ---: | ---: |
| `c0e54830112601` | Very low learning rate, 2 epochs | Learning rate to 0.001 | 0.1493 | 0.5625 | 0.5528 |
| `c0e54830112602` | High learning rate, 5 epochs | Early stopping | 0.7674 | 0.9132 | 0.9111 |

Both used one candidate and stopped at the attempt budget. The high-rate
baseline's validation loss increased late in training; the agent treated a
learning-rate explanation as suspected. These are small demonstrations, not a
matched study or proof that the system reliably improves arbitrary models.

## Observed live experiment

The following earlier run IDs and numbers are retained as historical project
records. Their artifacts are not all present in the current workspace; the two
`c0e548...` runs above have locally available summaries.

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

## Setup, reproducibility and limitations

Install `requirements.txt`, configure the Gemini key in `.env`, prepare the
cached local RAG index and run `.venv/bin/streamlit run app.py`. The current
interface offers a digits preset or a restricted uploaded architecture template
and numeric dataset, with one to three candidates and real Gemini calls after Start.
Uploaded weights are never read; baseline and candidates start from scratch.
Server memory is temporary; saved summaries can be replayed read-only after a
restart. Replay is not checkpoint resumption. Model and run artifacts are local.
See the README for full setup and index instructions. The supported model and
modification set is intentionally limited. The live multi-iteration workflow
was verified from the command line; the browser uses the same runner, but an
uploaded user model has not been verified in a live run.
Routine tests use mocks for provider calls. Team contributions were not supplied
and are not inferred here.

## Team contributions

**To be completed by the team:** list the actual members and their meaningful
contributions. No names or work assignments have been inferred. Confirm the
team-size requirement or any approved exception with the course staff.

## Course evidence and remaining work

| Requirement | Evidence and status |
| --- | --- |
| Four distinct agents and structured output | Verified in the six-call live run; each agent uses a Pydantic report. |
| LangGraph state and conditional routing | Verified by the live one-attempt run and offline multi-attempt tests. |
| Three tools and distinct toolsets | Implemented in the agent tool registry and experiment tool; retrieval and experiment tools were used live. |
| Vector RAG | The live Research Agent used local embeddings and Chroma retrieval. |
| Memory and message inspection | Verified live: all message types printed during execution, raw AIMessages captured, follow-up continued the same checkpointed thread. Checkpoints last for one runner process. |
| Iterative agent adaptation | Verified live over three iterations: diagnoses and agent-written retrieval queries changed with measured results. Choices can still be poor. |
| Failure recovery | Verified live: a rate-limited experiment selection fell back to a labelled Python choice and training continued; a failed Evaluation kept Python's verified comparison. Retries and pacing reduce such failures. |
| Browser experience | A real browser-started Gemini run completed; refresh preserved its run ID and the downloaded model matched and reloaded. Uploading a user model in a live run remains unverified. |
| Scientific comparison | One weak-baseline live result and scripted offline examples only; no matched multi-seed or search baselines. |

# Research corpus update

The application includes a separate expanded local Chroma collection with 53
technical summaries and syntheses. Retrieval uses local sentence-transformer
embeddings; adding knowledge does not itself guarantee better model outcomes.
Executable model changes remain limited to the existing supported operations.

The local comparison in `scripts/compare_retrieval.py` used the same local
embedding model, 15 queries, retrieval depth and phrase-based relevance rules
for both corpora. On the recorded run the original five-document corpus had
8/15 hits and the expanded 53-document corpus 15/15. These permissive automatic
phrase labels are approximate, are not a human relevance assessment, and do
not prove that either corpus improves a model.

Team member names, individual contributions, and the six-page final PDF still
need to be supplied and checked before submission.
