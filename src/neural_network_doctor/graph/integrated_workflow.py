"""Fixed four-agent Task 8 workflow over validated shared state.

Each stage reuses the isolated agent's node factory. The wrapper adds one
compact trace entry to that node's partial update; it never returns a full
state snapshot to LangGraph's reducers. Experiment records are only inputs to
the existing Evaluation Agent and are never synthesized from proposals.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from neural_network_doctor.agents.research import ResearchSource
from neural_network_doctor.graph.diagnosis_workflow import (
    DIAGNOSIS_ERROR_PREFIX, INSUFFICIENT_EVIDENCE, make_diagnosis_node,
)
from neural_network_doctor.graph.conditional_routing import add_routing_branches
from neural_network_doctor.graph.evaluation_workflow import (
    ERROR_PREFIX as EVALUATION_ERROR_PREFIX,
    WARNING_PREFIX as EVALUATION_WARNING_PREFIX,
    make_evaluation_node,
)
from neural_network_doctor.graph.modification_workflow import (
    ERROR_PREFIX as MODIFICATION_ERROR_PREFIX,
    NO_DIAGNOSIS as MODIFICATION_NO_DIAGNOSIS,
    NO_RESEARCH as MODIFICATION_NO_RESEARCH,
    make_modification_node,
)
from neural_network_doctor.graph.research_workflow import (
    ERROR_PREFIX as RESEARCH_ERROR_PREFIX,
    NO_DIAGNOSIS as RESEARCH_NO_DIAGNOSIS,
    NO_SOURCES as RESEARCH_NO_SOURCES,
    NO_RETRIEVED_SOURCES,
    NO_TOOL_CALL, NO_RETRIEVAL_TOOL,
    make_research_node,
)
from neural_network_doctor.graph.state import DoctorState, ExecutionTrace
from neural_network_doctor.graph.workflow import invoke_doctor_graph
from neural_network_doctor.utils.gemini import create_gemini_client


AgentName = Literal["diagnosis", "research", "modification", "evaluation"]
AgentNode = Callable[[DoctorState], dict[str, object]]
ClientFactory = Callable[[], BaseChatModel]
MAX_INTEGRATED_TRACE_ENTRIES = 24


def _has_value(update: dict[str, object], key: str, value: str) -> bool:
    entries = update.get(key, ())
    return isinstance(entries, (list, tuple)) and value in entries


def _has_prefix(update: dict[str, object], key: str, prefix: str) -> bool:
    entries = update.get(key, ())
    return isinstance(entries, (list, tuple)) and any(
        isinstance(entry, str) and entry.startswith(prefix) for entry in entries
    )


def _outcome(name: AgentName, update: dict[str, object]) -> tuple[str, str]:
    """Classify the actual isolated-node result without recording its contents."""
    error_prefix = {
        "diagnosis": DIAGNOSIS_ERROR_PREFIX,
        "research": RESEARCH_ERROR_PREFIX,
        "modification": MODIFICATION_ERROR_PREFIX,
        "evaluation": EVALUATION_ERROR_PREFIX,
    }[name]
    if _has_prefix(update, "errors", error_prefix):
        return "failed", "sanitized stage error recorded"
    if name == "diagnosis" and _has_value(update, "warnings", INSUFFICIENT_EVIDENCE):
        return "skipped", "no measured diagnostic evidence"
    if name == "research":
        if _has_value(update, "warnings", RESEARCH_NO_DIAGNOSIS):
            return "skipped", "no diagnosis findings"
        if _has_value(update, "warnings", RESEARCH_NO_SOURCES):
            return "skipped", "no supplied research sources"
        if _has_value(update, "warnings", NO_RETRIEVED_SOURCES):
            return "skipped", "no relevant retrieved research sources"
        if _has_value(update, "warnings", NO_TOOL_CALL):
            return "skipped", "research did not request a tool"
        if _has_value(update, "warnings", NO_RETRIEVAL_TOOL):
            return "skipped", "research did not request retrieval"
    if name == "modification":
        if _has_value(update, "warnings", MODIFICATION_NO_DIAGNOSIS):
            return "skipped", "no diagnosis findings"
        if _has_value(update, "warnings", MODIFICATION_NO_RESEARCH):
            return "skipped", "no validated research evidence"
    if name == "evaluation" and _has_prefix(
        update, "warnings", EVALUATION_WARNING_PREFIX
    ):
        return "skipped", "no comparable completed measurements"
    return "executed", "validated stage output recorded"


def _traced(name: AgentName, node: AgentNode) -> AgentNode:
    def run(state: DoctorState) -> dict[str, object]:
        # The isolated node validates its own partial update against DoctorState.
        update = node(state)
        status, reason = _outcome(name, update)
        next_stage = update.get("stage", state.stage)
        entry = ExecutionTrace(
            node=name,
            received_stage=state.stage,
            note=f"{status}: {reason}; stage {state.stage} -> {next_stage}.",
        )
        traced_update = {
            **update,
            "execution_trace": [
                *state.execution_trace,
                entry,
            ][-MAX_INTEGRATED_TRACE_ENTRIES:],
        }
        state.with_updates(**traced_update)
        return traced_update

    return run


def build_integrated_graph(
    research_sources: Sequence[ResearchSource] = (),
    *,
    research_retriever: Callable[[DoctorState], Sequence[ResearchSource]] | None = None,
    research_tool_calling: bool = False,
    diagnosis_client_factory: ClientFactory = create_gemini_client,
    research_client_factory: ClientFactory = create_gemini_client,
    modification_client_factory: ClientFactory = create_gemini_client,
    evaluation_client_factory: ClientFactory = create_gemini_client,
    diagnosis_debug_validation: bool = False,
    evaluation_debug_validation: bool = False,
    debug_api: bool = False,
    evaluation_retry_invalid_response: bool = False,
    conditional_routing: bool = False,
) -> CompiledStateGraph:
    """Compile the four existing agents in a fixed, guarded sequence.

    ``research_sources`` are validated by Task 5's source validator when its
    node is constructed. Each client factory is called only if that stage has
    the evidence needed to invoke Gemini.
    """
    builder = StateGraph(DoctorState)
    builder.add_node(
        "diagnosis",
        _traced("diagnosis", make_diagnosis_node(
            diagnosis_client_factory, debug_validation=diagnosis_debug_validation,
            debug_api=debug_api,
        )),
    )
    builder.add_node(
        "research",
        _traced("research", make_research_node(
            research_sources, research_client_factory, debug_api=debug_api,
            source_provider=None if research_tool_calling else research_retriever,
            tool_calling=research_tool_calling,
            tool_retriever=research_retriever if research_tool_calling else None,
        )),
    )
    builder.add_node(
        "modification",
        _traced("modification", make_modification_node(modification_client_factory, debug_api=debug_api)),
    )
    builder.add_node(
        "evaluation",
        _traced("evaluation", make_evaluation_node(
            evaluation_client_factory, debug_validation=evaluation_debug_validation,
            debug_api=debug_api,
            retry_invalid_response=evaluation_retry_invalid_response,
        )),
    )
    builder.add_edge(START, "diagnosis")
    builder.add_edge("diagnosis", "research")
    builder.add_edge("research", "modification")
    builder.add_edge("modification", "evaluation")
    if conditional_routing:
        add_routing_branches(builder, "evaluation")
    else:
        builder.add_edge("evaluation", END)
    return builder.compile()


def invoke_integrated_graph(
    initial_state: DoctorState | dict[str, object],
    research_sources: Sequence[ResearchSource] = (),
    *,
    research_retriever: Callable[[DoctorState], Sequence[ResearchSource]] | None = None,
    research_tool_calling: bool = False,
    diagnosis_client_factory: ClientFactory = create_gemini_client,
    research_client_factory: ClientFactory = create_gemini_client,
    modification_client_factory: ClientFactory = create_gemini_client,
    evaluation_client_factory: ClientFactory = create_gemini_client,
    diagnosis_debug_validation: bool = False,
    evaluation_debug_validation: bool = False,
    debug_api: bool = False,
    evaluation_retry_invalid_response: bool = False,
    conditional_routing: bool = False,
) -> DoctorState:
    """Run the fixed graph and validate both state boundaries."""
    graph = build_integrated_graph(
        research_sources,
        research_retriever=research_retriever,
        research_tool_calling=research_tool_calling,
        diagnosis_client_factory=diagnosis_client_factory,
        research_client_factory=research_client_factory,
        modification_client_factory=modification_client_factory,
        evaluation_client_factory=evaluation_client_factory,
        diagnosis_debug_validation=diagnosis_debug_validation,
        evaluation_debug_validation=evaluation_debug_validation,
        debug_api=debug_api,
        evaluation_retry_invalid_response=evaluation_retry_invalid_response,
        conditional_routing=conditional_routing,
    )
    return invoke_doctor_graph(initial_state, graph)
