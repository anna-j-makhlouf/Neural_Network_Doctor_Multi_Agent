
# AI Neural Network Doctor — Testing Plan

> **Cleanup (2026-12-04):** the early graphs `graph/workflow.py` placeholder,
> `graph/nodes.py`, `graph/gemini_workflow.py` and `graph/integrated_workflow.py`
> were removed from the application. The placeholder and one-pass pipeline now
> live in `tests/placeholder_graph.py` and `tests/agent_chain.py`; the scripts
> `demo_graph.py`, `demo_gemini.py`, `demo_integrated.py` and `demo_tool_calling.py`
> were deleted. The application graph is `graph/improvement_loop.py`.

The local browser and restricted upload boundary can be checked without API
calls using `.venv/bin/python -m pytest tests/test_browser_app.py tests/test_user_inputs.py tests/test_live_runner.py -q`.
These tests use synthetic fixtures. The uploaded model is a template; baseline
and candidates are initialized from scratch.

## Objective

Verify each component independently before integrating it into the full multi-agent system.

Every Codex task must include appropriate tests.

Do not proceed to the next task until the current task passes its required tests.

## Testing Strategy

Use three levels of testing:

1. Unit tests: Test individual functions with controlled inputs.
2. Integration tests: Test interactions between components.
3. End-to-end tests: Test the complete application.

Use pytest.

Mock Gemini API calls in ordinary automated tests to minimize costs.

Use real Gemini calls only for explicitly requested integration tests.

Do not invent successful test results.

---

## Phase 1 — Foundation

### Task 1: Project Setup

Verify:
- Required folders exist.
- Dependencies can be installed.
- Python modules import correctly.
- Environment variables are handled safely.
- Basic test suite runs.

Expected result:
Project environment is ready.

### Task 2: LangGraph

Verify:
- Graph compiles.
- Nodes execute.
- Edges connect correctly.
- Shared Pydantic state updates.
- Invalid state is handled appropriately.

Expected result:
A working graph with observable state changes.

Task 2D regression checks also cover Keras history normalization with additional
named series, additional evaluation metrics, structured execution traces,
attempt/completion/failure lifecycle updates, dataset and validation-split
protocol compatibility, and declared model-support boundaries.
Run `python -m pytest tests/ -v` and `python scripts/demo_graph.py`.

### Task 3: Gemini

Verify:
- Configuration rejects missing keys and invalid model, temperature, timeout,
  and retry values without leaking credentials.
- The client factory passes validated options to a mocked LangChain client.
- Retry configuration reaches the installed Google SDK as one initial attempt
  plus the configured extra retries, without making an API request.
- A graph node invokes a mocked client with a real `HumanMessage`, accepts only
  a nonempty `AIMessage`, and preserves prior state and messages.
- Authentication, permission, rate limit, timeout, service, and malformed
  response failures are visible without fabricated answers.
- The existing placeholder graph and setup verifier still pass without a key.

Expected result:
All offline tests pass. Run `python scripts/demo_gemini.py` only for a deliberate
live connectivity check; report it as unverified until a real call succeeds.

---

## Phase 2 — Agents

### Task 4: Diagnosis Agent

Test:
- Paired accuracy and loss gaps, history endpoints, best validation epochs,
  recent loss increases, missing metrics, nonfinite input rejection, and
  bounded long-history payloads.
- Source separation among baseline, latest evaluation, and training history.
- Source-labelled measurements and computed gaps in the supplied evidence;
  agent interpretations may be inaccurate and are not treated as measurements.
- Native structured-output invocation, schema validation, duplicate collapse,
  and serialization.
- Optional safe debug output distinguishes schema and parser failures;
  production errors contain no response text or credentials.
- Schema-valid claims are retained without semantic fact-checking.
- No-model-call insufficient-evidence behavior, safe provider errors, retry
  cleanup of diagnosis errors and stale warnings, and preservation of unrelated
  `DoctorState` fields.
- Existing placeholder graph, Task 3 Gemini demo tests, state, metrics,
  experiment safety, setup verifier, and graph demonstration regressions.

Expected result:
Offline evidence-based diagnosis tests pass without a key. Run
`python -m pytest tests/ -v`, `python scripts/demo_graph.py`, and
`python scripts/verify_setup.py`. Run `python scripts/demo_diagnosis.py` only
when intentionally making a live Gemini call; mocked tests do not prove live
diagnosis connectivity or scientific correctness.

### Task 5: Research Agent

Test:
- Validated caller-supplied source IDs, metadata, excerpt lengths, duplicates,
  and obvious instruction attempts.
- Structured recommendations with known source IDs, exact supporting quotes,
  and original references; recommendation wording is not semantically policed.
- Diagnosis prompt limits for finding count, issue, evidence, and summary;
  verify exact-boundary content is preserved and oversized input fails before
  Gemini without changing the original diagnosis.
- Empty recommendations for irrelevant sources; no model call for missing
  diagnosis or sources.
- Safe Gemini failures, stale result clearing, duplicate collapse, retry
  cleanup, and preservation of unrelated state.
- Existing Task 1–4 tests, placeholder graph demo, and setup verifier.

Expected result:
Offline, source-grounded guidance without invented citations. Run
`python -m pytest tests/ -v`, `python scripts/demo_graph.py`, and
`python scripts/verify_setup.py`. Run `python scripts/demo_research.py` only
for a deliberate live call; mocked tests do not establish scientific validity.

### Task 6: Modification Agent

Test:
- All five exact parameter contracts, type and range boundaries, nonfinite
  values, unknown keys, and unsupported kinds. Prose is never executed.
- Research index validation, duplicate collapse, empty valid reports, and
  model compatibility checks at the execution boundary.
- Bounded prompt fields without truncation; untrusted text remains data.
- Isolated graph state replacement, retries, missing-input warnings, provider
  failures, credential-safe errors, and preservation of experiment state.
- Mocked demo output, installed Gemini JSON-schema preparation without an API
  call, and all Task 1–5 regressions.

Expected result:
Safe, validated experimental proposals without changing a model. Run
`.venv/bin/python -m pytest tests/ -v`, `.venv/bin/python scripts/demo_graph.py`,
and `.venv/bin/python scripts/verify_setup.py`. Run
`.venv/bin/python scripts/demo_modification.py` only for a deliberate live
Gemini call; offline tests do not establish model compatibility or improvement.

### Task 7: Evaluation Agent

Test:
- Exact accuracy and loss differences, direction, regressions, ties, multiple
  completed experiments, failed attempts, and stable best-candidate selection.
- Explicit baseline protocol assertion, matching dataset, split, objective,
  epoch budget, seed, and initialization; reject missing or mismatched evidence.
- Separate best measured candidate from best referenced model, including a
  winning result without a model reference and inconsistent prior best fields.
- No Gemini call for missing baseline, objective, resolved attempts, or
  comparable protocol; pending attempts and exhausted budgets.
- Structured interpretation parsing, deterministic stop override, provider failures, retries, stale-text
  clearing, and preservation of upstream and experiment state.
- Opt-in safe validation diagnostics for schema and parser failures without
  exposing response text; agent prose is not fact-checked.
- Field-specific prompt examples validated against the report schema; at most
  one opt-in correction call for rejected structured output, with a fixed
  rule-specific instruction and no retry for provider failures.
- Mocked demo and offline installed Gemini JSON-schema preparation; all Task
  1–6 regressions, placeholder graph demo, and setup verifier.

Expected result:
Python-verified comparisons and bounded Gemini interpretation without model
training. Run `.venv/bin/python -m pytest tests/ -v`,
`.venv/bin/python scripts/demo_graph.py`, and
`.venv/bin/python scripts/verify_setup.py`. Run
`.venv/bin/python scripts/demo_evaluation.py` only for a deliberate live call;
the demo numbers are synthetic.

### Task 8: Agent Integration

Test:
- The fixed `Diagnosis -> Research -> Modification -> Evaluation` LangGraph
  sequence uses each existing validated agent node, with one independent
  mocked Gemini client per eligible agent.
- Real diagnosis findings reach Research; validated source-attributed Research
  evidence reaches Modification; evidence indexes and source references remain
  intact. Caller-supplied `ResearchSource` records pass the Task 5 checks.
- Compatible caller-supplied baseline and **pre-existing** experiment history
  reach Evaluation. Python retains score comparisons, best-model selection,
  protocol checks, and the attempt limit. A proposal never becomes a result,
  model reference, or incremented attempt.
- Missing diagnosis, no supplied sources, invalid recommendations or proposals,
  absent/incompatible experiment measurements, and provider or schema failures
  skip dependent Gemini calls safely and clear stale stage output.
- Trace entries accurately mark executed, skipped, and failed stages; unrelated
  errors, experiment records, Pydantic serialization, and LangGraph message
  reducer behavior remain sound. Isolated workflows and the Task 2 placeholder
  graph still pass their tests.
- The offline demo runs both a complete four-mock scenario and a no-history
  scenario where Evaluation makes no mock call. It labels all metrics and
  model references as synthetic and research excerpts as manually supplied.
- Mocked provider failures verify that opt-in API diagnostics expose only the
  agent, exception class, numeric status, allowlisted category, and retry
  estimate; default errors and graph traces remain sanitized.

Expected result:
Successful, bounded multi-agent workflow without a training engine, RAG, or
live calls. Run `.venv/bin/python -m pytest tests/ -v`,
`.venv/bin/python scripts/demo_integrated.py`,
`.venv/bin/python scripts/demo_graph.py`, and
`.venv/bin/python scripts/verify_setup.py`. Task 8 provides no integrated
live-demo mode; the isolated agent demos remain deliberate live checks.

---

## Phase 3 — Tools and RAG

### Task 9: Inspection Tools

Test:
- Real tiny Sequential and Functional Keras models, exact layer configuration,
  shapes, total/trainable/non-trainable parameter counts, and compile metadata.
- Rejection of unbuilt, custom, subclassed, multi-input, or unsupported models.
- Supplied History objects and dictionaries, one-based best epochs, paired
  gaps, missing metrics, malformed or nonfinite series.
- Bounded arrays, finite ranges, missing/nonfinite values, anonymous class
  distributions with an explicit classification task, and invalid shapes.
- `DoctorState` adapter serialization, absence of invented metrics, preserved
  experiment fields, and unchanged diagnosis evidence and integrated workflow.

Expected result:
Correct factual inspection without model execution or Gemini. Run
`.venv/bin/python -m pytest tests/ -q` and
`.venv/bin/python scripts/demo_inspection.py` offline.

### Task 10: RAG

Test:
- Five original local summaries retain Keras source references and stable IDs;
  validation rejects invalid documents, metadata, and oversize paragraphs.
- Paragraph chunking is deterministic, bounded to the Research excerpt limit,
  and preserves parent metadata and exact passage text.
- Fake embeddings provide deterministic offline vectors; a mocked local adapter
  verifies CPU-only, cache-only, no-remote-code loading, stable dimensions, and
  a shared document/query model. No test downloads model weights.
- Chroma persists vectors and metadata, reopens with the same embedding identity,
  upserts repeated documents, removes stale chunks on re-index, and rejects
  incompatible models or dimensions and unrelated-collection mixing.
- Controlled vector rankings place relevant passages first, cap top-k at four,
  handle ties and duplicates, and return empty results for empty or irrelevant
  indexes. Invalid source metadata and database failures are sanitized.
- Diagnosis findings drive retrieval after Diagnosis; retrieved sources reach
  Research with original IDs and exact excerpts. Source-grounded Research
  evidence reaches Modification. Missing findings or retrieval failure skip
  downstream Gemini calls. The manual-source path still works.
- The offline demo uses fake vectors and temporary Chroma storage. The optional
  `--real-local` demo requires an explicitly installed and downloaded model;
  inspect its rankings manually to assess semantic relevance.

Expected result:
Working persistent vector retrieval with preserved research grounding. Run
`.venv/bin/python -m pytest tests/ -q`, `.venv/bin/python scripts/demo_rag.py`,
the existing integrated/inspection/graph demos, `scripts/verify_setup.py`, and
`git diff --check`. Real-local semantic retrieval remains unverified until the
optional model is available locally and its results are reviewed.

### Task 11: Tool Calling

Test:
- An actual model-interface `AIMessage.tool_calls` structure requests the
  Research retrieval tool; Python invokes the allowlisted LangChain tool and
  returns a `ToolMessage` with the same call ID.
- Gemini-style empty and structured-list content is accepted within a bounded
  serialized size; malformed, oversized, and executable content blocks are
  rejected. Only `tool_calls` can select a tool. The original AIMessage and
  matching ToolMessage serialize for the installed Gemini final-response path.
- The second read-only observation tool reports only supplied Python state.
  Research may access both tools, Diagnosis only observations, and Modification
  and Evaluation neither. Unauthorized names and unknown tools are rejected.
- Empty or malformed arguments, missing and duplicate IDs, repeated tools,
  more than two calls, tool exceptions, and oversized or invalid results fail
  safely before evidence reaches Research.
- Retrieval runs after Diagnosis through the Task 10 Chroma index. Its exact
  `ResearchSource` records reach the final structured Research invocation;
  original source-ID and quotation checks remain active.
- Missing diagnosis, empty index, no relevant results, no model tool request,
  invalid final report, timeout, and another final tool request cannot create
  evidence or trigger Modification.
- A successful interaction stores ordered AI and Tool messages, preserves
  matching IDs under serialization and LangGraph's message reducer, and keeps
  the message history bounded. Manual and automatic RAG paths still pass.
- The offline demo uses mocked Gemini and fake vectors with real Chroma tool
  execution. The `--live` demo is opt-in and uses only the cached local model
  and existing Chroma index; it is never run by pytest.

Expected result:
Real, bounded LangChain tool execution and source-grounded Research behavior.
Run `.venv/bin/python -m pytest tests/ -q`,
`.venv/bin/python scripts/demo_tool_calling.py`, the existing offline demos,
`scripts/verify_setup.py`, and `git diff --check`. Do not run `--live`
automatically.

### Task 12: Structured Output

Test:
- All four existing reports: required fields, strict types and labels, extra
  field rejection, nested records, JSON round trips, and explicit empty lists.
- Diagnosis and Research output limits against the next agent's input limits;
  oversize output is rejected without silent truncation.
- Pydantic-valid agent reasoning is retained; Research source IDs and exact
  quotes and Modification parameter contracts are checked.
- Five supported modification kinds with exact future-engine parameter types;
  reject unsupported kinds, extra keys, Boolean numeric values, NaN, infinity,
  out-of-range values, unsupported layers, and invalid evidence indices.
- Integrated graph failures: invalid Diagnosis cannot reach Research, invalid
  Research cannot reach Modification, and invalid Modification cannot become
  a proposal. Evaluation preserves Python-verified scores, history, and best
  model; the attempt budget overrides Gemini's continue recommendation.
- Existing manual-source Research, automatic RAG, Task 11 tool-message
  integrity, and Evaluation's opt-in bounded correction continue to pass.

Expected result:
Strict Pydantic and operational validation, sanitized stage errors, and
Python-owned measurements; agent reasoning can be wrong. Run `.venv/bin/python -m pytest tests/ -q` and
`.venv/bin/python scripts/demo_structured_outputs.py`; the demonstration uses
synthetic records and scripted responses only. Task 13 revalidates accepted
`ModificationProposal` objects before applying real Keras changes.

---

## Phase 4 — Model Improvement

### Task 13: Modification Engine

Test:
- A real tiny, built, compiled Dense/Dropout `Sequential` classifier with
  supported cross-entropy loss, accuracy metric, and built-in optimizer; an
  uncompiled model must provide an explicit supported `CompilationSpec`.
  Reject unsupported, custom, unbuilt, or excessive models safely, including
  incompatible output/loss pairings and candidates beyond 24 layers,
  4,096 input features, or 1,000,000 parameters.
- Every proposal is present in `DoctorState`, grounded in its indexed research
  evidence, and revalidated by the exact kind-specific parameter schema at
  the execution boundary. Invalid ranges, types, extra keys, unsupported
  kinds, stale evidence, and no-op requests never produce a candidate.
- Learning-rate changes keep the supported optimizer algorithm while creating
  an independent optimizer and applying the requested rate. Unsupported
  optimizer or learning-rate configurations are rejected.
- Dropout changes the first eligible existing hidden Dropout or inserts one
  after the first hidden Dense; it never changes the output position or more
  than one requested layer. L2 applies the requested factor to hidden Dense
  kernels only and rejects incompatible existing regularizers.
- Layer-width changes target actual hidden `model.layers` indices exposed by
  inspection, rebuild downstream shapes, retain output shape, and report
  fresh initialization. Output-layer and invalid indices are rejected.
- Early stopping returns a correctly configured Keras callback with validated
  monitor, patience, and restore setting, without implying that training ran.
- Original architecture, weights, optimizer, compilation, and learning rate
  remain unchanged after success and failure; candidates share no mutable
  layers, weights, or optimizer instances. Compatible layer weights are copied
  except for width changes, while optimizer state is always fresh. Input/output
  shape, parameter counts, requested change, and resource bounds are verified.
- The offline demo exercises all five kinds and one invalid proposal using
  real Keras objects; no fit, evaluate, Gemini request, or dataset download
  occurs. Tasks 1–12 and existing offline demonstrations still pass.

Expected result:
Valid independent Keras candidates or callback configurations, with explicit
weight and compilation policies and no performance claim. Run
`.venv/bin/python -m pytest tests/ -q`,
`.venv/bin/python scripts/demo_model_modification.py`,
`.venv/bin/python scripts/demo_structured_outputs.py`,
`.venv/bin/python scripts/demo_inspection.py`,
`.venv/bin/python scripts/demo_integrated.py`,
`.venv/bin/python scripts/demo_tool_calling.py`,
`.venv/bin/python scripts/demo_rag.py`,
`.venv/bin/python scripts/demo_graph.py`,
`.venv/bin/python scripts/verify_setup.py`, and `git diff --check`.

### Task 14: Training Engine

Test:
- `prepare_training_data` accepts bounded, finite numeric classification
  arrays with sparse contiguous integer labels, creates reproducible disjoint
  train/validation indices, and detects changed arrays, indices, or SHA-256
  fingerprints. Reject invalid shapes, labels, nonfinite values, and excess
  samples, features, classes, or bytes.
- `TrainingConfig` strictly bounds epochs, batch size, seed, split references,
  objective, initialization, shuffle, and optional deterministic execution.
  Protocols include the actual data fingerprint and settings needed to compare
  the two runs; mismatched configurations are rejected before training.
- A tiny real Keras baseline and Task 13 candidate both call `fit()` and
  `evaluate(return_dict=True)` on the **same** verified validation split.
  Check measured history, actual epoch count, normalized finite accuracy/loss,
  fresh optimizer state, source-model preservation, and supported label/loss
  compatibility. No production path supplies hardcoded metrics.
- Compatible candidates start from the baseline's fresh initial weights;
  width changes use explicit fresh initialization. Reject unsupported
  `continue_weights` and incompatible L2 total-loss comparisons. Attach only
  validated `EarlyStopping` callbacks and record actual epochs separately
  from the maximum budget.
- A successful baseline and candidate save distinct `.keras` files plus
  bounded metadata, verify safe reload, and produce exactly one measured
  `ExperimentResult`. Started candidate failures create a `FailedExperiment`
  and no completed score; baseline failures do not consume an attempt.
  Exhausted budgets block new training. Unsafe paths, symlinks, collisions,
  sensitive or raw-data metadata, and partial saves fail safely.
- The resulting `DoctorState` passes serialization and the existing Python
  `assess_evaluation()` comparison. Scores and outcome labels come from Python;
  no Gemini call or autonomous experiment loop is started.
- The offline demo loads bundled digits, uses fixed scaling and a verified
  1,437/360 split, trains a real baseline and one validated learning-rate
  candidate, prints actual measured differences (including a worse outcome
  when observed), and records real saved artifacts without any API call.

Expected result:
Real, reproducible local measurements and saved models with a comparable
protocol, without a guaranteed improvement. Run
`.venv/bin/python -m pytest tests/ -q`,
`.venv/bin/python scripts/demo_training.py`,
`.venv/bin/python scripts/demo_model_modification.py`,
`.venv/bin/python scripts/demo_structured_outputs.py`,
`.venv/bin/python scripts/demo_inspection.py`,
`.venv/bin/python scripts/demo_integrated.py`,
`.venv/bin/python scripts/demo_tool_calling.py`,
`.venv/bin/python scripts/demo_rag.py`,
`.venv/bin/python scripts/demo_graph.py`,
`.venv/bin/python scripts/verify_setup.py`, and `git diff --check`.

### Task 14.5: Controlled Experiment Tool Calling

Test:
- Default registry permissions remain unchanged: Diagnosis receives verified
  observations; Research receives retrieval and observations; Modification and
  Evaluation receive no execution tool. An explicitly supplied trusted
  experiment context registers exactly one additional `@tool`, named
  `run_verified_experiment`, for Modification only. The authorized registry
  contains exactly three distinct tool names.
- Its strict argument schema accepts only an integer `proposal_index` into
  validated state. Reject missing, boolean, out-of-range, or extra arguments;
  unknown tools, unauthorized agents, malformed or duplicate call IDs, and
  multiple training requests fail before training starts.
- A genuine `AIMessage.tool_calls` request invokes the approved LangChain tool
  once and produces one `ToolMessage` with the matching call ID. Repeated
  session use, a second request, or a failure must never trigger another run.
- The tool invokes Task 14's actual Keras fit/evaluate path on trusted arrays,
  configuration, and output directory. Metrics and comparison outcome come
  from Python execution; the original model remains unchanged. Saved `.keras`
  files and JSON metadata exist before a completed `ExperimentResult` is
  recorded. A started candidate failure records `FailedExperiment`, without
  a candidate score or automatic retry.
- Existing attempt budgets, proposal validation, Research tool calling, RAG,
  structured output, Task 13 modifications, Task 14 training, and the default
  integrated workflow continue working.

Expected result:
The default offline demonstration uses a mocked Modification Agent tool
request and real bundled digits training. It prints one matched
`AIMessage`/`ToolMessage` exchange and actual measured results, without a
Gemini request or dataset download. Run
`.venv/bin/python scripts/demo_experiment_tool.py`,
`.venv/bin/python scripts/demo_tool_calling.py`,
`.venv/bin/python scripts/demo_training.py`,
`.venv/bin/python -m pytest tests/ -q`,
`.venv/bin/python scripts/verify_setup.py`, and `git diff --check`.

### Task 15: Conditional Routing

Test:
- Run `tests/test_conditional_routing.py` using the standalone real LangGraph
  conditional-edge boundary. Both continue and finish terminal nodes must be
  reached, recorded in validated state and a bounded routing trace.
- First-experiment readiness requires a grounded, revalidated proposal and
  trusted context, without fabricating an Evaluation Agent decision.
- Evaluated continuation requires a measured, protocol-compatible completed
  experiment, a validated `continue` decision, remaining budget, no blocking
  errors or unresolved attempts, and a usable proposal.
- Explicit stop, exhausted budget, missing evidence or proposal, invalid
  proposal, absent decision, incompatible protocol, and unresolved/all-failed
  attempts finish safely. Preserve metrics, history, best model, and failures.
- The opt-in integrated edge runs after Evaluation; default integrated behavior
  remains unchanged. Neither branch calls Keras, Gemini, or the experiment
  tool, increments attempts, or creates experiment results.

Expected result:
`.venv/bin/python scripts/demo_conditional_routing.py` prints the actual
selected branch and reason for six synthetic, offline fixtures. Run
`.venv/bin/python -m pytest tests/test_conditional_routing.py -v`, the complete
suite, the integrated and experiment-tool demos, setup verification, and
`git diff --check`. No model training or Gemini request occurs in routing.

### Task 16: Improvement Loop

Test:
- Fast control-flow tests cover explicit authorization, a fresh first attempt,
  several distinct proposals, bounded selection, no stale proposal indices,
  one-use tool contexts, and the maximum of three started attempts.
- Real short Keras runs prove that baseline training happens once, subsequent
  candidates are independent from the source template, all runs use the same
  verified split and compatible protocol, and saved `.keras` artifacts exist.
- Test worse and tied outcomes, an earlier winner surviving a later worse
  result, a later winner replacing the earlier best, failed candidate and
  persistence attempts, invalid proposals, exhausted budget, no untried
  proposal, missing model/data evidence, unavailable Evaluation interpretation,
  unresolved attempts, and an explicit stop decision.
- Check the original source model remains unchanged, every attempt is counted
  once, failed attempts have no candidate metric, and final-report numbers and
  model references come only from measured state. Verify actual LangGraph
  continue and finish edges and JSON-serializable DoctorState.
- The offline digits demonstration uses scripted LLM decisions and real
  training/evaluation. Its optional `--weak-baseline` mode intentionally uses
  a low initial learning rate; no specific improvement amount is asserted.

Expected result:
`.venv/bin/python scripts/demo_improvement_loop.py` and its optional weak
scenario display actual experiments and the best verified artifact. Run the
focused `tests/test_improvement_loop.py`, complete suite, prior offline demos,
setup verification, and `git diff --check`. No live Gemini call or dataset
download occurs.

---

## Phase 5 — Reliability

### Task 17: Memory

Test:
- `InMemorySaver` checkpoints the real `DoctorState` graph under a validated
  application-supplied thread ID.
- Same-thread reads and message updates restore diagnosis, research, proposals,
  completed and failed attempts, best-model information, routing, and message
  IDs without replacing earlier messages.
- A second thread is isolated. Missing or malformed IDs, duplicate message
  IDs, unmatched tool responses, invalid restored state, and attempts to start
  an existing thread are rejected.
- Checkpoint reads and updates make no Gemini request or training call. The
  existing non-memory graphs and Task 16 loop remain compatible.

Expected result:
`tests/test_memory.py` and `scripts/demo_memory.py` pass offline. Memory lasts
only for the Python process; interrupted training is not automatically resumed.

### Task 18: Message Inspection

Verify:
- Human, AI, System, and Tool messages retain chronological positions and IDs
  from the requested Task 17 checkpoint.
- AI tool-call IDs, argument previews, and matching ToolMessage responses can
  be inspected without invoking tools. Recent execution traces are optional.
- Type filters and latest-N selection preserve original positions. Long text
  is visibly truncated and common credential patterns are redacted.
- Empty histories and missing threads are handled clearly; separate threads
  never mix messages.
- Repeated inspection leaves checkpoints and validated DoctorState unchanged
  and makes no training, experiment-tool, or Gemini call.

Expected result:
`tests/test_message_inspection.py` and the synthetic offline
`scripts/demo_message_inspection.py` pass alongside the full regression suite.

### Task 19: Error Handling

Test:
- Missing model.
- Unsupported model.
- Invalid dataset.
- API timeout or failure.
- Training exception.
- Invalid modification.
- Resource limit reached.

Expected result:
Controlled failures and informative messages.

### Task 20: End-to-End Testing

Test a complete investigation using a small Keras classification model.

Verify:
1. Model inspection.
2. Diagnosis.
3. RAG retrieval.
4. Modification proposal.
5. Validated modification.
6. Training.
7. Evaluation.
8. Conditional routing.
9. Memory.
10. Final report.

Expected result:
The complete workflow executes and produces real results.

Improvement is not guaranteed. The system must report unsuccessful experiments honestly.

---

## Phase 6 — Delivery

### Task 21: User Interface

Verify:
- Valid input upload.
- Invalid input handling.
- Investigation execution.
- Result display.
- Best-model access.

### Task 22: Repository

Verify:
- README is complete.
- Installation instructions work.
- No credentials are committed.
- Required files are present.

### Task 23: Report

Verify:
- All professor-required topics are addressed.
- Claims match implemented features.
- Results are real.
- Report does not exceed six pages.

### Task 24: Demo

Verify:
- Demo runs successfully.
- Required LangGraph features are visible.
- Agent and tool interactions are demonstrated.
- Video does not exceed four minutes.

---

## Required Codex Testing Report

After every task, provide:

### Implementation
What was built.

### Files
Files created or modified.

### Tests
Exact test commands.

### Results
Passed, failed, or not executed.

### Limitations
Known problems or incomplete functionality.

### Next Step
Recommended next task.

Never claim a test passed unless it was actually executed.

## Completion Rule

A task is complete only after its implementation has been tested and verified.
