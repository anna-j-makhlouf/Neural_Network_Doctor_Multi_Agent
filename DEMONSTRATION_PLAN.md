# Four-minute demonstration plan

For a fresh live run, optionally select **Record technical execution details**
before starting. The local results then include redacted actual message previews
and in-process checkpoint summaries when available, without additional model
calls. Raw structured-output provider messages are not guaranteed to be
available. Replaying a saved summary does not restore its process-local graph.
Do not represent the synthetic message-inspection demo as a live conversation.

| Time | Show and explain |
| --- | --- |
| 0:00–0:25 | Introduce the classifier investigation and clarify that an unsuccessful candidate is a valid result. Show the supported Dense/Dropout template scope. |
| 0:25–0:50 | Show the four-agent workflow, shared state, local RAG, tool permissions and conditional return to Diagnosis. Explain that Python controls training, the attempt budget and best-model selection. |
| 0:50–1:35 | Open saved run `c0e54830112602` and explicitly call it a **replay**. Show Diagnosis, the retrieved source, the early-stopping proposal and the actual experiment. If demonstrating a new live run instead, disclose Gemini usage and edit waiting time honestly. |
| 1:35–2:10 | Expand technical execution and show the actual SystemMessage, HumanMessage, AI tool-call request, matching ToolMessage and parsed Pydantic output. Explain that the raw ordinary AI message for structured output was not exposed; do not claim otherwise. |
| 2:10–2:40 | Show the 11 checkpoint summaries recorded while that run's in-memory thread was alive. Point out the changes in finding, research and experiment counts and the final routing reason. Explain that replay does not restore the process-local checkpointer. |
| 2:40–3:30 | Show the recorded baseline validation accuracy of 76.74%, candidate accuracy of 91.32%, objective-aware selection, architecture, lineage and selected model download. Explain that candidates inherit configurations, not trained weights. |
| 3:30–4:00 | Show the selected model's 91.11% held-out test accuracy and the one-attempt budget stop. State the limits: one dataset and split, no general performance guarantee, and no live selection of every new modification. |

The earlier run `53fe0a495e8a` remains historical evidence, including a Gemini
statement that incorrectly described the selected learning rate as lower. Do
not present that statement as a measured fact or imply that run had a held-out
test result. Confirm the maximum video duration and any submission rules against
the official course materials before recording.
