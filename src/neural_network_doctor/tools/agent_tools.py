"""Agent-scoped LangChain tool registry; experiment execution is opt-in."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Literal

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict, Field

from neural_network_doctor.agents.research import ResearchSource, validate_sources
from neural_network_doctor.graph.state import DoctorState


AgentName = Literal["diagnosis", "research", "modification", "evaluation"]
ResearchRetriever = Callable[[DoctorState], Sequence[ResearchSource]]
RETRIEVAL_TOOL = "retrieve_neural_network_research"
OBSERVATION_TOOL = "get_verified_diagnostic_observations"
MAX_AGENT_QUERY_CHARS = 300

if TYPE_CHECKING:
    from neural_network_doctor.tools.experiment_tool import ExperimentToolContext


class NoToolArguments(BaseModel):
    """The model cannot choose files, URLs, or settings for this tool."""

    model_config = ConfigDict(extra="forbid", strict=True)


class RetrievalArguments(BaseModel):
    """The Research Agent may phrase its own search; settings stay in Python."""

    model_config = ConfigDict(extra="forbid", strict=True)
    query: str | None = Field(
        default=None, min_length=3, max_length=MAX_AGENT_QUERY_CHARS,
        description=(
            "Optional natural-language search phrased by the Research Agent, e.g. the "
            "specific symptom or technique to look up now. Omit to search with the "
            "diagnosis-derived query."
        ),
    )


def retrieve_for_agent(
    retriever: ResearchRetriever, state: DoctorState, query: str | None,
) -> tuple[tuple[ResearchSource, ...], str]:
    """Agent-query results first, topped up with the diagnosis-derived query.

    Returns the validated sources and which query produced them ("agent",
    "agent+state" or "state"). Retrievers without a query interface keep the
    original state-only behaviour.
    """
    with_query = getattr(retriever, "retrieve", None)
    if query is None or not callable(with_query):
        return validate_sources(retriever(state)), "state"
    agent_sources = list(validate_sources(with_query(state, query)))
    limit = getattr(retriever, "top_k", 4)
    used = "agent"
    if len(agent_sources) < limit:
        seen = {source.source_id for source in agent_sources}
        extra = [source for source in validate_sources(retriever(state)) if source.source_id not in seen]
        if extra:
            used = "agent+state"
        agent_sources.extend(extra[: limit - len(agent_sources)])
    return validate_sources(agent_sources), used


def build_agent_tool_registry(
    state: DoctorState, retriever: ResearchRetriever,
    *, experiment_context: ExperimentToolContext | None = None,
) -> dict[AgentName, tuple[BaseTool, ...]]:
    """Grant each agent only its tools; training requires a trusted context."""

    @tool(RETRIEVAL_TOOL, args_schema=RetrievalArguments)
    def retrieve_neural_network_research(query: str | None = None) -> str:
        """Search the local vector knowledge base for up to four research excerpts.

        Optionally pass `query` to look up what matters now (for example, a symptom
        still unresolved after earlier experiments); otherwise the diagnosis is used.
        """
        sources, used = retrieve_for_agent(retriever, state, query)
        payload: dict[str, object] = {"sources": [source.model_dump(mode="json") for source in sources]}
        if query is not None:
            payload["query"] = {"agent_query": query, "used": used}
        return json.dumps(payload, sort_keys=True)

    @tool(OBSERVATION_TOOL, args_schema=NoToolArguments)
    def get_verified_diagnostic_observations() -> str:
        """Return only the measured metrics and diagnosis findings already supplied."""
        return json.dumps({
            "evaluation_metrics": (
                state.evaluation_metrics.model_dump(mode="json", exclude_none=True)
                if state.evaluation_metrics else None
            ),
            "baseline_metrics": (
                state.baseline_metrics.model_dump(mode="json", exclude_none=True)
                if state.baseline_metrics else None
            ),
            "diagnosis_findings": [item.model_dump(mode="json") for item in state.diagnosis_findings],
        }, sort_keys=True)

    modification_tools: tuple[BaseTool, ...] = ()
    if experiment_context is not None:
        from neural_network_doctor.tools.experiment_tool import (
            BaselineReadyExperimentToolContext, ContinuedExperimentToolContext, ExperimentToolContext,
            make_experiment_tool,
        )
        if type(experiment_context) not in (
            ExperimentToolContext, ContinuedExperimentToolContext, BaselineReadyExperimentToolContext,
        ) or experiment_context.state != state:
            raise ValueError("Experiment context must match the validated tool-registry state.")
        modification_tools = (make_experiment_tool(experiment_context),)

    # Actual bindings in the application:
    #   Research      -> retrieval (vector RAG) + verified observations
    #   Modification  -> run_verified_experiment (only with a trusted context)
    #   Diagnosis and Evaluation receive their evidence in the prompt and use
    #   Pydantic structured output only, so they hold no tools.
    return {
        "diagnosis": (),
        "research": (retrieve_neural_network_research, get_verified_diagnostic_observations),
        "modification": modification_tools,
        "evaluation": (),
    }
