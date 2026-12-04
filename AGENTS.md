
# Codex Instructions — AI Neural Network Doctor

## Project Objective

Build a multi-agent LLM application that diagnoses, modifies, retrains, and evaluates existing neural networks.

The system should help users understand why a neural network performs poorly and automatically test potential improvements.

This is a practical LLMs course project, NOT a research project.

The project must demonstrate LangGraph orchestration, multiple collaborating LLM agents, tool calling, vectorized RAG, structured output, and memory.

## Project Scope

Initially support TensorFlow/Keras classification models.

The user provides:
- A trained neural network.
- Training history and evaluation metrics.
- A dataset or supported dataset reference.
- An optimization objective.

The system:
1. Inspects the neural network.
2. Diagnoses potential performance problems.
3. Retrieves relevant troubleshooting information.
4. Proposes modifications.
5. Applies validated modifications.
6. Retrains and evaluates the model.
7. Compares results against the baseline.
8. Repeats within a fixed experiment budget.
9. Produces a report and retains the best model.

Do not guarantee that modifications improve performance.

## Four LLM Agents

### 1. Diagnosis Agent

Responsibilities:
- Analyze architecture and training metrics.
- Identify possible overfitting, underfitting, unstable training, and other issues.
- Use model inspection tools.
- Support findings with evidence.
- Distinguish suspected causes from confirmed facts.

### 2. Research Agent

Responsibilities:
- Retrieve relevant neural network troubleshooting knowledge.
- Use vectorized RAG.
- Provide grounded recommendations.
- Preserve source information for retrieved evidence.

### 3. Modification Agent

Responsibilities:
- Propose changes based on the diagnosis and retrieved information.
- Produce structured Pydantic outputs.
- Choose from supported modifications.
- Avoid arbitrary or unsafe code execution.

Initially support:
- Learning rate changes.
- Dropout.
- L2 regularization.
- Layer width changes.
- Early stopping.

### 4. Evaluation Agent

Responsibilities:
- Compare baseline and modified models.
- Interpret validation metrics.
- Identify unsuccessful experiments.
- Decide whether another experiment is worthwhile.
- Recommend stopping when the experiment budget is exhausted.

## LangGraph Architecture

Use LangGraph StateGraph.

The workflow should eventually include:

Input
-> Model Inspection
-> Diagnosis Agent
-> Research Agent
-> Modification Agent
-> Modification Tool
-> Training and Evaluation Tool
-> Evaluation Agent
-> Conditional Decision
-> Repeat or Finish

Use conditional edges for iteration.

Keep Python tool execution separate from LLM reasoning.

## COE548 Course Requirements

Follow the official COE548 Final Project Guidelines.

Mandatory requirements:
- At least three distinct LLM agents.
- LangGraph nodes and edges.
- Shared state using a Pydantic BaseModel.
- At least one conditional edge.
- MemorySaver checkpointing.
- At least three tools.
- Vectorized RAG.
- At least one custom tool.
- Different toolsets for at least two agents.
- Pydantic structured output.
- LangChain message and tool-call inspection.
- Conversation management.
- Error handling.

Use genuine tool calling rather than simulating tool results.

## Technology Stack

- Python
- LangGraph
- LangChain
- Gemini API through langchain-google-genai
- TensorFlow/Keras
- Pydantic
- ChromaDB
- scikit-learn
- pytest
- Streamlit (optional)

Prefer minimal dependencies.

## Coding Guidelines

- Keep code modular, readable, and maintainable.
- Use separate modules for agents, tools, graph, RAG, and tests.
- Follow the existing project structure.
- Do not overwrite working implementations unnecessarily.
- Do not introduce unrelated features.
- Do not hardcode API keys.
- Use environment variables for credentials.
- Use Pydantic for validation.
- Include type hints where appropriate.
- Explain important implementation decisions.
- Ask before making major architectural changes.

## Experiment Rules

- Establish a reproducible baseline.
- Use consistent train, validation, and test splits.
- Use the same evaluation metrics across experiments.
- Record random seeds and hyperparameters.
- Use comparable computational budgets.
- Save experiment configurations and results.
- Keep the final test set separate from iterative optimization.
- Retain the best-performing model.
- Never fabricate metrics or results.
- Limit initial improvement attempts to three.

## Security and Safety

- Never commit .env or credentials.
- Do not execute arbitrary uploaded Python code.
- Validate proposed model modifications.
- Restrict supported file formats.
- Handle invalid models and datasets gracefully.
- Set reasonable training and resource limits.
- Do not run destructive commands without approval.

## Development Workflow

Implement the project incrementally according to docs/PROJECT_PLAN.md.

Work on one numbered task at a time.

Do not implement future tasks unless explicitly requested.

Every completed task must include:
1. Implementation.
2. Automated tests.
3. A runnable demonstration when applicable.
4. Expected output.
5. Regression testing.
6. A summary of limitations.

Use mocked LLM responses for routine automated tests whenever possible.

Run real Gemini API tests only when needed.

## Testing Requirements

Follow docs/TESTING_PLAN.md.

Do not mark a task complete merely because code was generated.

A task is complete only when:
- Relevant tests pass.
- The feature works as intended.
- Existing functionality remains working.
- Any limitations are documented.

## After Every Codex Task

Report:

1. Files created or modified.
2. Features implemented.
3. Tests executed.
4. Test results.
5. Exact commands to reproduce the tests.
6. Errors or limitations.
7. Suggested next step.

Do not proceed automatically to the next numbered task.
