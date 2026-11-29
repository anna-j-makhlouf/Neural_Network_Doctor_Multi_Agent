# Four-minute demonstration plan

1. Explain the task and the fixed digits preset; show the configured objective,
   seed, epochs and one-candidate budget. Starting a new run uses live Gemini.
2. Start the browser investigation and show real stage events. Training time
   may be edited out in a recording; do not present it as instantaneous.
3. Expand Diagnosis, retrieved sources, proposal, and tool calls. Explain that
   agent hypotheses are not independently fact-checked.
4. Compare actual baseline and candidate validation scores, show the stop
   reason and selected model, and download the model if the run completed.
5. Explain the separate in-memory checkpoint/message interface and its lifetime.
   Explain that runner checkpoints live only as long as the runner process.
6. Report the observed live run `53fe0a495e8a` only as one weak-baseline,
   one-seed result; mention the mistaken learning-rate rationale and avoid
   claims about general performance or an unseen test set.
