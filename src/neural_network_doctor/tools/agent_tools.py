"""Small read-only LangChain tools bound to one validated DoctorState."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from typing import Literal

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, ConfigDict

from neural_network_doctor.agents.research import ResearchSource, validate_sources
from neural_network_doctor.graph.state import DoctorState


AgentName = Literal["diagnosis", "research", "modification", "evaluation"]
ResearchRetriever = Callable[[DoctorState], Sequence[ResearchSource]]
RETRIEVAL_TOOL = "retrieve_neural_network_research"
OBSERVATION_TOOL = "get_verified_diagnostic_observations"


class NoToolArguments(BaseModel):
    """The model cannot choose a query, files, URLs, or retrieval settings."""

    model_config = ConfigDict(extra="forbid", strict=True)


def build_agent_tool_registry(
    state: DoctorState, retriever: ResearchRetriever,
) -> dict[AgentName, tuple[BaseTool, ...]]:
    """Capture trusted state; only Research is allowed to use Chroma retrieval."""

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

    return {
        "diagnosis": (get_verified_diagnostic_observations,),
        "research": (retrieve_neural_network_research, get_verified_diagnostic_observations),
        "modification": (),
        "evaluation": (),
    }
