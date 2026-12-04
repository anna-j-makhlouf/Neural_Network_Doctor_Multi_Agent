
# AI Neural Network Doctor — Development Plan

## Project Goal

Develop a LangGraph-based multi-agent application that investigates existing TensorFlow/Keras neural networks, identifies potential performance problems, proposes modifications, retrains models, and evaluates improvements.

The system will use four LLM agents:
1. Diagnosis Agent
2. Research Agent
3. Modification Agent
4. Evaluation Agent

## Development Rules

- Implement tasks in numerical order.
- Each task receives its own Codex prompt.
- Test every task before moving forward.
- Preserve previously working functionality.
- Prioritize the COE548 requirements.
- Do not introduce unnecessary complexity.
- Streamlit is optional.

---

## Phase 1 — Foundation

### Task 1: Initialize the Project
- Create the project folder structure.
- Configure Python dependencies.
- Create .gitignore and .env.example.
- Create tests/ directory.
- Add a basic verification script.

### Task 2: Build LangGraph Foundation
- Create StateGraph.
- Define shared state using Pydantic BaseModel.
- Implement simple nodes and edges.
- Verify state updates and graph execution.

### Task 3: Connect Gemini
- Configure langchain-google-genai.
- Load credentials securely.
- Invoke Gemini from a graph node.
- Test API connectivity and error handling.

---

## Phase 2 — LLM Agents

### Task 4: Diagnosis Agent
- Create specialized system prompt.
- Accept model architecture and metrics.
- Identify potential performance problems.
- Produce evidence-based diagnoses.
- Add mocked and live tests.

### Task 5: Research Agent
- Create research-oriented system prompt.
- Accept diagnosis findings.
- Prepare retrieval integration.
- Return troubleshooting recommendations.
- Add tests.

### Task 6: Modification Agent
- Create modification system prompt.
- Define supported modification types.
- Generate structured modification proposals.
- Validate proposals.
- Add tests.

### Task 7: Evaluation Agent
- Create evaluation system prompt.
- Compare baseline and experiment results.
- Recommend continue or stop.
- Add tests.

### Task 8: Connect the Agents
- Add all four agents to LangGraph.
- Connect their nodes.
- Pass outputs through shared state.
- Verify complete agent sequence.
- Use mock results before real training.

---

## Phase 3 — Tools and RAG

### Task 9: Model Inspection Tools
- Inspect Keras model architecture.
- Analyze training history.
- Calculate relevant metrics.
- Analyze basic dataset statistics.
- Add unit tests.

### Task 10: Vectorized RAG
- Create troubleshooting knowledge base.
- Chunk documents.
- Generate embeddings.
- Store vectors in ChromaDB.
- Implement similarity retrieval.
- Test retrieval relevance.

### Task 11: Agent Tool Calling
- Expose custom tools using LangChain.
- Connect RAG retrieval tool.
- Assign different toolsets to agents.
- Implement actual tool-call execution.
- Verify AIMessage tool_calls and ToolMessage.

### Task 12: Structured Outputs
- Create Pydantic schemas.
- Implement structured output for relevant agents.
- Validate generated diagnoses and modifications.
- Handle malformed or invalid outputs.
- Add tests.

---

## Phase 4 — Automatic Model Improvement

### Task 13: Model Modification Engine
- Implement supported Keras modifications.
- Validate modification parameters.
- Handle model rebuilding where required.
- Preserve the original model.
- Test modified model validity.

### Task 14: Training and Evaluation Engine
- Train modified models.
- Use reproducible experiment settings.
- Record validation metrics.
- Save trained models and configurations.
- Handle training failures.
- Test on a small dataset.

### Task 15: Conditional Routing
- Implement LangGraph conditional edges.
- Route between continue and finish.
- Enforce experiment limits.
- Test multiple routing scenarios.

### Task 16: Automatic Improvement Loop
- Connect diagnosis, research, modification, training, and evaluation.
- Run up to three experiments.
- Compare results against the baseline.
- Retain the best model.
- Generate an experiment summary.
- Test the complete loop.

---

## Phase 5 — Memory and Reliability

### Task 17: LangGraph Memory
- Integrate MemorySaver.
- Use thread IDs.
- Preserve workflow state.
- Test checkpoint restoration.
- Verify state across repeated invocations.

### Task 18: Message Inspection
- Inspect HumanMessage.
- Inspect AIMessage.
- Inspect tool_calls.
- Inspect ToolMessage.
- Display meaningful execution traces.
- Test message inspection.

### Task 19: Error Handling
- Handle invalid files.
- Handle unsupported architectures.
- Handle failed training.
- Handle API failures.
- Handle invalid agent proposals.
- Add safety and resource limits.

### Task 20: End-to-End Testing
- Test overfitting scenarios.
- Test underfitting scenarios.
- Test successful improvements.
- Test unsuccessful improvements.
- Test conditional routing.
- Test memory and tool calling.
- Run the complete test suite.

---

## Phase 6 — Presentation and Delivery

### Task 21: User Interface (Optional)
- Build a simple Streamlit interface.
- Accept supported model and dataset inputs.
- Display diagnosis and experiment results.
- Provide access to the best model.

### Task 22: GitHub Repository
- Finalize README.
- Document installation and usage.
- Document environment variables.
- Provide reproducibility instructions.
- Remove secrets and generated clutter.

### Task 23: Project Report
- Follow COE548 report requirements.
- Explain architecture and agent roles.
- Explain LangGraph state and routing.
- Document RAG, tools, memory, and structured output.
- Include real test results and limitations.
- Respect the six-page maximum.

### Task 24: Demonstration
- Prepare a complete working demonstration.
- Show agent collaboration.
- Show tool calling and message inspection.
- Show RAG retrieval.
- Show conditional routing.
- Show model modification and evaluation.
- Respect the four-minute video maximum.

---

## Completion Criteria

The project is complete when:

- All mandatory course requirements are implemented.
- All four agents collaborate successfully.
- RAG and custom tools work.
- LangGraph memory and conditional routing work.
- A model can be inspected and diagnosed.
- A supported modification can be applied.
- A modified model can be retrained and evaluated.
- The best-performing model is retained.
- Tests pass.
- GitHub repository, report, and demonstration are ready.

## Submission Deadline

December 5, 2026, 11:59 PM.
