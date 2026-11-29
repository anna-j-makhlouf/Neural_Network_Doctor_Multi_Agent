"""Agent-scoped LangChain tool registry; experiment execution is opt-in."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Literal

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict

from neural_network_doctor.agents.research import ResearchSource, validate_sources
from neural_network_doctor.graph.state import DoctorState


AgentName = Literal["diagnosis", "research", "modification", "evaluation"]
ResearchRetriever = Callable[[DoctorState], Sequence[ResearchSource]]
RETRIEVAL_TOOL = "retrieve_neural_network_research"
OBSERVATION_TOOL = "get_verified_diagnostic_observations"

if TYPE_CHECKING:
    from neural_network_doctor.tools.experiment_tool import ExperimentToolContext


class NoToolArguments(BaseModel):
    """The model cannot choose a query, files, URLs, or retrieval settings."""

    model_config = ConfigDict(extra="forbid", strict=True)


def build_agent_tool_registry(
    state: DoctorState, retriever: ResearchRetriever,
    *, experiment_context: ExperimentToolContext | None = None,
) -> dict[AgentName, tuple[BaseTool, ...]]:
    """Grant each agent only its tools; training requires a trusted context."""

    @tool(RETRIEVAL_TOOL, args_schema=NoToolArguments)
    def retrieve_neural_network_research() -> str:
        """Retrieve up to four stored research excerpts for the verified diagnosis."""
        sources = validate_sources(retriever(state))
        return json.dumps(
            {"sources": [source.model_dump(mode="json") for source in sources]},
            sort_keys=True,
        )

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

    return {
        "diagnosis": (get_verified_diagnostic_observations,),
        "research": (retrieve_neural_network_research, get_verified_diagnostic_observations),
        "modification": modification_tools,
        "evaluation": (),
    }
