# Final Development Progress

## 2026-11-29 — Subsequent live-testing continuation

- The user requested live testing instead of further offline tests. No pytest
  or other offline test suite was run during this continuation.
- Baseline-first CLI runs completed with real Gemini and one real candidate:
  `b648b399a0b5` (seed 42): baseline validation 0.145833, candidate 0.965278,
  held-out test 0.950000; `b93af9837ace` (seed 7): baseline 0.142361,
  candidate 0.951389, held-out test 0.966667. Each used six invocations.
- A browser-started live run `5fc75be64dec456d9b19c772f596c060` used six
  invocations and one candidate. Refresh retained the same run; its downloaded
  model matched the stored artifact by SHA-256 and reloaded successfully.
- Live two-attempt runs `84342c27b3c2`, `03fb1a3b0ccc`, and
  `f872a879c9fc` each used 12 invocations. The first candidate was retained
  in every case; the second was much worse or tied. All agent stages ran again
  between attempts. The latter two runs recorded eight per-iteration agent
  outputs in their saved summaries.
- A mismatch emerged: agents suggested changes as though prior modifications
  carried forward, but candidates are independent. The Modification and tool
  selection prompts now explicitly explain that protocol; selection also sees
  candidate parameters, rationales, baseline learning rate and prior results.
  A live run after this change still selected early stopping on the low-rate
  baseline, demonstrating that prompting does not ensure a useful choice.
- Seven live runs used 66 model invocations in this continuation: three one-attempt
  runs at six each and four two-attempt runs at 12 each. No SDK retries.
  No mock fallback was used. The originally trained weights of uploaded models
  remain unsupported; candidates are independent and from scratch.
- Live run `891f860496a3` verified that the actual baseline learning rate is
  passed to Diagnosis and Modification. The first candidate reached 0.881944
  validation accuracy; an independent dropout candidate tied the 0.145833
  baseline, and the first was retained. Held-out accuracy was 0.819444.

## Build-on-best continuation

- The user explicitly approved building later experiments on the best measured
  configuration. Candidates retain compatible architecture, optimizer settings
  and validated early-stopping configuration, while weights and optimizer
  state are freshly initialized for each comparable training run.
- Live run `9027b3aace5c`: baseline validation 0.145833; candidate 1 (learning
  rate 0.001) 0.881944; candidate 2 (rate 0.003, parent candidate 1) 0.958333;
  selected model held-out accuracy 0.922222. Twelve Gemini invocations.
- Live run `056ff811a0cd`: baseline 0.142361; first candidate 0.840278; second
  candidate inherited its 0.001 learning rate and added early stopping, tying
  at 0.840278. The first candidate remained the winner. Twelve invocations.
- Live run `e193fee45855`: three candidates measured 0.840278, 0.840278,
  0.881944; held-out accuracy 0.886111. Gemini's final Evaluation request hit
  a rate limit on invocation 18; Python retained the measured winner, but no
  final Gemini interpretation was available. No retry was attempted.
- These runs used real Gemini and real Keras training. No offline pytest suite
  was run because the user explicitly asked to stop offline tests; the earlier
  874-pass result predates the build-on-best implementation. Callback ancestry
  after an early-stopping candidate itself becomes the winner has not yet been
  exercised by a live run.
- Following these runs, minor reporting changes explicitly distinguish a
  parent configuration from reused trained weights. No additional Gemini
  requests were made after the final Evaluation rate-limit response.

## Mission

Connect and verify one primary Neural Network Doctor workflow with real Gemini
agents, vector retrieval, controlled Keras experiments, bounded iteration,
checkpointing, observable messages, and an instructor-facing local interface.
Agent reasoning is treated as hypothesis generation; deterministic Python remains
responsible for executable schemas, resource limits, measurements, comparison,
artifact selection, and credential safety.

## Session Window

- Started: `2026-11-28T08:38:32Z`
- Target end: `2026-11-28T15:38:32Z`
- Branch: `task18-restored`
- Preserved pre-existing change: uncommitted redesign of
  `src/neural_network_doctor/agents/diagnosis.py`

## Checkpoints

### 2026-11-28T08:42Z — Provider smoke test

- Command: `GEMINI_MAX_RETRIES=0 .venv/bin/python scripts/demo_gemini.py`
- Result: one real Gemini request succeeded using the configured
  `gemini-3.5-flash-lite` model.
- Retries: disabled (`GEMINI_MAX_RETRIES=0`).
- Secrets: not printed or copied.
- First integration gap: the Task 16 demo uses scripted agent decisions and the
  Task 18 branch has no browser application entry point.
- Next executable step: trace and connect the existing `run_agents=True` loop,
  real RAG index, trainer, artifacts, events, and memory into one primary run
  service before adding the thin browser view.

## Initial Assessment

- Implemented: four agent nodes, structured output, LangGraph routing, Keras
  inspection/modification/training, Chroma retrieval, controlled tool calls,
  bounded multi-experiment loop, in-memory checkpointing, message inspection.
- Verified live so far: provider connectivity only.
- Verified local artifacts exist from earlier Task 16 and diagnostic runs; they
  are preserved and are not treated as fresh evidence.
- Missing from this branch: one live end-to-end runner, a shared run service,
  browser UI, and browser-level state/event/download verification.
- Current known regression: the intentional Diagnosis semantic-validation
  redesign makes 14 legacy Diagnosis tests fail; those tests must be reassessed
  rather than restored blindly because the current mission explicitly removes
  semantic approval gates.

## Remaining Blockers

1. No primary application service or browser entry point.
2. Live `run_agents=True` path has not yet been exercised on this branch.
3. Existing Research, Modification, and Evaluation response validators still
   combine executable boundaries with semantic approval rules.
4. The improvement loop prepares agents only once; subsequent attempts choose
   from the initial proposal set rather than asking agents to revise hypotheses.
5. Task 17 memory is demonstrated separately rather than attached to the live
   improvement workflow.

## Validation redesign checkpoint

- Simplified the four agent response validators to preserve model reasoning while
  retaining schema, citation, executable parameter, protocol and budget checks.
- Focused regression group: 338 passed.
- Full regression rerun: 845 passed, 0 failed, 251 warnings in 89.39 seconds
  using `.venv/bin/python -m pytest tests/ -q`.
- Real Gemini so far: one smoke-test invocation; no end-to-end live run yet.
- The existing live runner on `main` has been inspected but not yet integrated;
  its separate diagnostic training and agent invocation budget need review.

### 2026-11-28T12:05Z — Live runner and connection failure

- Recovered `scripts/live_doctor_4_agents.py` from local `main`; it uses a
  separately trained diagnostic clone, local cached RAG, a six-call cap and
  at most one candidate. It does not retrain the original model.
- Two sandboxed runs each attempted Diagnosis once; both stopped with
  `ConnectError`, before any candidate or other agent call. Diagnostic clone
  accuracy was 0.1056 on validation. No experiment baseline was produced.
- An unrestricted rerun was rejected by automatic approval review as exceeding
  the earlier one-run authorization. No unrestricted rerun was made.
- Started a Streamlit interface using this same runner and stage callbacks.
  It is an initial slice, not yet browser-verified or feature-complete.
- Next: finish interface verification, improve run reporting and iteration,
  and resolve permission for a network-enabled live integration run.

### 2026-11-28T12:08Z — Offline loop verification

- `.venv/bin/python -m pytest tests/test_improvement_loop.py -q`: 14 passed.
- `.venv/bin/python scripts/demo_improvement_loop.py --weak-baseline`: real
  local digits training completed two candidates with scripted agent choices.
  Baseline accuracy 0.150000; learning-rate candidate 0.955556; dropout
  candidate 0.150000. The measured learning-rate candidate was retained.
  These are not live Gemini results.
- Added stage-event callbacks to the existing improvement loop, with no change
  to default caller behavior. Streamlit installation and browser testing remain
  in progress.

### 2026-11-28T12:15Z — Connected feedback and initial interface

- A continuing real-agent loop now returns through Diagnosis, Research and
  Modification; diagnosis and modification receive measured previous attempts.
  A mocked-agent, real-training regression verifies two iterations and the
  actual feedback in the second prompt. Duplicate and budget guards remain.
- Full suite after these changes: 852 passed, 0 failed, 259 warnings using
  `.venv/bin/python -m pytest tests/ -q`.
- Streamlit installed. Initial-page AppTest passes and the localhost server
  returned HTTP 200. The UI displays stage events, results, and a model download
  when present, but the complete browser/live journey is not yet verified.
- Offline demo winner reloaded and produced finite predictions for two samples.
- Live provider access remains blocked by the network sandbox and rejected
  automatic approval. No new live request was made after that rejection.

### 2026-11-28T12:20Z — Authorized network-enabled live run

- User explicitly authorized one additional run, and the network-enabled
  command `GEMINI_MAX_RETRIES=0 .venv/bin/python scripts/live_doctor_4_agents.py --live`
  completed. Run ID: `53fe0a495e8a`.
- Six Gemini invocations: Diagnosis, Research tool request, Research structured
  output, Modification, experiment-tool selection, Evaluation. No SDK retry.
- Diagnostic clone validation accuracy 0.105556; controlled baseline 0.150000;
  Gemini selected learning rate 0.001; candidate validation accuracy 0.875000.
  One candidate completed, no errors or warnings, stopped at the budget.
- Real local retrieval returned four excerpts; Research cited the optimizer
  excerpt. The original source model was unchanged. Selected model:
  `artifacts/live_doctor_runs/53fe0a495e8a/experiment-001-9218b5ea2860/model.keras`.
- Gemini incorrectly called 0.001 a lower rate than the original 0.00001;
  this unverified reasoning is retained, not a verified measurement. The
  deliberately weak baseline and one seed limit any general conclusion.
- Browser-started live workflow and real multi-iteration agent feedback remain
  unverified. No further live requests are authorized by this specific run.

### 2026-11-28T12:30Z — Interface and negative-result scenario

- The browser now exposes editable seed, epochs and batch size, a fixed
  one-candidate/six-invocation cap, stage events, actual metric comparisons,
  metadata, training curves, tool trace, and model/summary downloads.
- Offline AppTest checks initial render, one start, rerun without replay,
  and a labeled synthetic result. Local Streamlit server returned HTTP 200.
  Chrome reached the app shell, but the complete browser/live journey was not
  exercised. Model-selection and training remain in the existing backend.
- The improvement graph now accepts an `InMemorySaver` and isolated thread ID;
  duplicate starts are rejected. Checkpoint data disappears with the runner.
- `.venv/bin/python scripts/demo_improvement_loop.py` used real training and
  scripted choices: baseline 0.952778, candidates 0.855556 and 0.930556;
  the baseline artifact was retained. No live Gemini requests were made.
- New runs reserve an untouched final test split; this was not present in the
  earlier live run and its reported validation score is unchanged.

### 2026-11-28T12:48Z — Failure recovery

- A failed, resolved candidate can now be evaluated without inventing a score;
  `no_completed_experiments` is an explicit structured interpretation.
- Resolved experiment errors remain visible in state but do not block a later
  authorized attempt. Other errors still stop routing. The saved baseline is
  verified and reused; the attempt budget and duplicate controls remain.
- Injected-failure regression: the first candidate failed, the second completed,
  and baseline persistence was called once. Focused checks: 3 passed.
- A fresh complete suite is in progress. This recovery has not been live-tested.

### 2026-11-28T12:55Z — Baseline-first workflow

- The real-agent path now trains and persists one baseline before Diagnosis;
  Diagnosis receives its real metrics and candidates reuse that same saved
  baseline. The older manual/scripted Task 16 path remains available.
- Offline tests verify two agent iterations against one baseline, baseline
  retention when Diagnosis has no findings, and recorded unsupported model
  modifications. Invalid parameter contracts still fail before training.
- The revised baseline-first path has not been run live; the only authorized
  end-to-end live result remains the earlier clone-based run.
- Latest focused baseline/parameter tests: 3 passed. A complete regression
  run is required after these changes.
- Follow-up regression confirmed the full real-agent graph with mocked Gemini,
  two measured candidates and an `InMemorySaver`: exactly three fits occurred
  (one baseline and two candidates), with a valid final checkpoint. A rejected
  unsupported candidate is recorded as failed; unsafe parameters still stop
  before training. Three focused tests passed.
- A second scripted weak-baseline run with seed 7 measured baseline 0.119444,
  learning-rate candidate 0.927778, and dropout candidate 0.119444. This is
  real training with scripted decisions, not a live-agent experiment.

### 2026-11-28T15:19Z — Input and comparative checks

- Added restricted `.keras` architecture-template and numeric `.npz` input.
  Built-in layers are reconstructed explicitly; uploaded weight payloads and
  custom code are not read. The UI explains from-scratch training. Dataset
  and archive size checks reject object arrays and oversized headers.
- Supported template plus synthetic dataset completed real offline controlled
  training. Browser initial render, objective selection, duplicate-start and
  cross-run isolation are covered with explicitly mocked subprocesses.
- New held-out split rejects duplicate feature rows across development/test;
  the digits seed-42 split passed this check.
- Random-parameter offline comparison: seed 42 baseline 0.1500, best 0.8556;
  seed 7 baseline 0.1194, best 0.1972. Operation kinds were fixed. This is
  not a statistical comparison with the live system.
- Most recent complete suite before final input/objective changes: 868 passed.
  Final suite is running; the revised live path is not yet live-verified.

### 2026-11-28T15:30Z — Browser, replay and final regression

- Complete suite: 873 passed, 0 failed, 315 warnings. Restricted input and
  browser follow-up checks: 11 passed. Tests use mocked Gemini responses.
- A separate offline test ran the revised primary runner with scripted model
  responses, real baseline/candidate training, a checkpointer, a held-out
  test evaluation, and a saved summary. No API requests were made in that test.
- Real headless Chrome rendered the local app and both upload controls. Start
  was disabled with missing upload files; no browser Start action was taken.
- Saved run summaries can be replayed by ID without starting training or a
  Gemini call. Replay survives server restart; in-memory checkpoints do not.
- Remaining: the revised baseline-first runner and upload/browser path need a
  live end-to-end run if explicitly authorized; uploaded weights are ignored.

### 2026-11-28T15:33Z — Final interface concurrency check

- Browser Start now uses an application-wide lock and blocks a second local
  investigation while one is running. Six focused UI tests pass, including
  duplicate-start, separate-run isolation and read-only saved-result replay.
- A final complete regression run is in progress after this change. No more
  Gemini calls have been made since the authorized six-invocation live run.

### 2026-11-28T15:35Z — Final regression

- `.venv/bin/python -m pytest tests/ -q`: 874 passed, 0 failed, 315 dependency
  warnings. Subsequent result-path hardening and the added symlink regression
  passed 7 focused tests. `git diff --check` remains clean.
- `git diff --check`: passed. `.venv/bin/python -m pip check`: no broken
  requirements. Setup verification and the original placeholder graph passed.
- The revised browser/baseline-first/upload workflow has not been retested
  against live Gemini. Only the earlier six-call live run was authorized.
- Offline conditional-routing, integrated-agent, tool-calling, RAG, placeholder
  graph, setup and structured-output demonstrations passed. These use
  scripted responses or synthetic data where stated; they are not live evidence.
- A real browser rendered the upload form and disabled Start when files were
  absent. No browser-driven live run or download was performed.
- Final handoff inspection at `2026-11-28T15:37:17Z`: branch `task18-restored`,
  HEAD `1193ef5`; all work remains uncommitted. No commit or push was made.
  The target seven-hour wall-clock window began at `08:38:32Z`; the handoff
  is approximately one minute before its target end, without claiming
  uninterrupted productive work during any gaps in the session.

# Expanded local research and interface (in progress)

The expanded corpus has 50 documents across the original Keras summaries and
eight technical categories. The real local index contains 50 chunks in the
separate `doctor_research_expanded` collection. Original synthesized guidance
is linked to source documentation and distinguishes advisory from executable
operations. Rebuild with `scripts/demo_rag.py --real-local --expanded`.

The local labelled retrieval check reported 14/15 scenarios with at least one
pre-labelled relevant result among four, using cached sentence-transformer
embeddings. This small hit-rate check is not a general benchmark; the missed
scenario concerned a successful learning-rate change followed by dropout.
The UI adds knowledge browsing, saved-run navigation, readable agent results,
recorded parent information and available architecture metadata. Browser
checks covered navigation, knowledge browsing, saved-run replay, and a model
download whose SHA-256 matched the saved artifact. Some requested visualizations
and multi-experiment browser scenarios still need further work and verification.

On 2026-11-30 one browser-started live run used all four Gemini agents, the
expanded local index and one real candidate. Gemini selected a learning-rate
change from 0.00001 to 0.001 after Research retrieved `kb_low_learning_rate`.
Validation accuracy changed from 0.1458333 to 0.8819444; the selected model's
held-out test accuracy was 0.8194444. Six model invocations were used and no
errors were recorded. The digits preset deliberately starts with a weak
learning rate, so this result does not establish general superiority. Run ID:
`2fd2c01155294f75937e86bc789ea3ad`.

# Final development continuation (partial)

On branch `final-enhancements`, hidden-Dense activation and initializer
modifications and hidden-Dense L1 regularization were added to the existing
proposal and execution path. Local checks trained, saved, reloaded and
reconstructed candidates. L1 preserves an existing L2 penalty and, like L2,
is not used for an incomparable validation-loss objective. Inheritance via a
loaded model was checked; a multi-iteration live run exercising these new
operations remains unverified.

One live digits investigation on 2026-11-30 used six Gemini calls, one
candidate, and two training epochs. Validation accuracy was 0.14930555 at
baseline and 0.5625 for the selected candidate; held-out test accuracy was
0.55277777. The candidate changed learning rate, not a new operation. The run
recorded 11 in-memory checkpoints and actual system, human, tool-call and tool
response message previews. Structured outputs were recorded as parsed results;
ordinary raw provider messages were unavailable. Run ID: `c0e54830112601`.

Optimizer switching (Adam, SGD, RMSprop and AdamW), norm clipping, SGD momentum
and Adam/AdamW beta settings were subsequently added. New artifacts record the
optimizer configuration; best-model reconstruction reads the saved built-in
configuration, with a compatibility path for older artifacts. Local real-training,
save/load and subsequent-candidate checks cover these operations; live Gemini
selection of each remains unverified. The planner receives the current recorded
best optimizer and its settings. AdamW weight decay is an optimizer setting,
distinct from an L2 kernel penalty.

The expanded local knowledge collection now contains 53 documents. Using the
same 15 phrase-labelled queries and local embeddings, the recorded comparison
returned 8/15 scenario hits for the original corpus and 15/15 for the expanded
corpus. Phrase labels are approximate and do not prove improved reasoning.

On the subsequent optimizer implementation, the full automated suite reported
914 passed. Five focused continuation cases also passed, covering four recorded
optimizer settings and a legacy artifact without optimizer-configuration
metadata. Afterward one high-learning-rate digits investigation used six Gemini
calls and one candidate. Baseline validation accuracy was 0.76736, candidate
validation accuracy was 0.91319, and held-out test accuracy was 0.91111. The
agent selected early stopping; no new optimizer operation was selected, so the
new operations were not live verified by this run. Run ID: `c0e54830112602`.
The course requirements have not been fully verified against the official
guidelines, which were not found locally. A report PDF, video, team contributions,
and the user's submission actions remain outstanding.

Six digits starting configurations are available and were trained locally for
five epochs with seed 42. The original low-rate baseline reached 0.1458
validation accuracy; the narrow model 0.1076; high dropout 0.6597; and the
standard-rate model 0.8819. After a configuration adjustment, the high-rate
case reached 0.7674 and validation loss rose from 0.225 to 0.851 in its final
epoch. The smaller-development-set case reached 0.4000 validation accuracy
versus 0.7250 final training accuracy on a very small validation split. These
are observations, not proof of causes or generalization. Actual histories are
saved under `artifacts/preset_checks/`.

