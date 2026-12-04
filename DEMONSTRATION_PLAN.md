# Four-minute demonstration plan

Record from the terminal (for the technical evidence) and the browser (for the
results view). A fresh live 3-attempt run takes about 2–3 minutes and ~19 Gemini
calls; either record it live and cut waiting time (say so), or replay the
saved run `10d251e88983` in the browser and show its terminal log.

Command used for the reference run:

```bash
python scripts/live_doctor_4_agents.py --live --max-experiments 3 --preset slow \
  --objective validation_loss --epochs 8 --inspect-execution \
  --follow-up "Which experiment helped most, and should I trust that ranking?"
```

| Time | Show | Requirement evidenced |
| --- | --- | --- |
| 0:00–0:20 | Problem and scope: a weak Keras classifier (digits, learning rate 1e-5); agents diagnose and test single, validated changes; Python trains and measures. Improvement is not guaranteed. | Overview |
| 0:20–0:45 | README diagram: baseline → Diagnosis → Research (RAG) → Modification → route → experiment tool → Evaluation → back to Diagnosis or finish. Point at `DoctorState` fields in `graph/state.py`. | Multi-agent graph, shared Pydantic state |
| 0:45–1:30 | Terminal, iteration 1: `[MSG]` lines for SystemMessage and HumanMessage, the Research `AIMessage[tool-call request]` with its agent-written `query`, the `ToolMessage[tool result]` answering the same `call_id`, then `AIMessage[response]` (raw) and the parsed `DiagnosisReport`/`ResearchReport`. | Message types, tool calls, RAG, structured output |
| 1:30–2:05 | Modification proposals (parsed `ModificationReport`), then the `run_verified_experiment({"proposal_index": …})` tool call and its measured ToolMessage. | Custom tool, different toolsets |
| 2:05–2:40 | Evaluation recommends **continue** → the graph returns to Diagnosis (iteration 2); the new Research query differs because the learning rate was already fixed. After attempt 3 the route is **finish: experiment attempt budget exhausted**. | Conditional routing through two paths, adaptation |
| 2:40–3:15 | Follow-up block: "checkpoints 23 → 26" on the same thread, the question, and an answer grounded in the checkpointed facts that notes single-run uncertainty. | MemorySaver continuity, conversation management |
| 3:15–3:50 | Browser: results table (baseline 2.303 → 0.419 validation loss; later candidates tied/slightly worse), lineage, held-out test accuracy 0.900 for the selected model, recorded calls/tokens. | Results, reproducibility |
| 3:50–4:00 | Limits: one seed and split per comparison; supported changes are hyperparameter/regularization operations on Dense models; labelled fallbacks if the LLM fails. | Responsible AI |

Do not present a replay as a live run, and do not describe agent rationales as
measured facts. If a live run shows a fallback warning or a rate-limit error,
it is a legitimate demonstration of error handling; say what happened.
