"""Test harness: the four agent nodes chained once, without training.

Formerly ``graph/integrated_workflow.py`` (an early one-pass pipeline). The
application now runs ``graph/improvement_loop.py``; this harness stays in the
test suite because it exercises the same agent nodes and their hand-off
contracts (sanitized errors, skipped stages, no fabricated evidence) with
scripted LLM clients.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from langchain_core.language_models import BaseChatModel
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from neural_network_doctor.agents.research import ResearchSource
from neural_network_doctor.graph.conditional_routing import add_routing_branches
from neural_network_doctor.graph.diagnosis_workflow import make_diagnosis_node
from neural_network_doctor.graph.evaluation_workflow import make_evaluation_node
from neural_network_doctor.graph.modification_workflow import make_modification_node
from neural_network_doctor.graph.research_workflow import make_research_node
from neural_network_doctor.graph.state import DoctorState
from neural_network_doctor.graph.tracing import MAX_TRACE_ENTRIES, traced_agent_node as _traced
from neural_network_doctor.graph.workflow import invoke_doctor_graph
from neural_network_doctor.utils.gemini import create_gemini_client


ClientFactory = Callable[[], BaseChatModel]
MAX_INTEGRATED_TRACE_ENTRIES = MAX_TRACE_ENTRIES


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
