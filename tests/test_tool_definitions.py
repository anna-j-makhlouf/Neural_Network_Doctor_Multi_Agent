"""Agent permissions and read-only tool outputs use trusted state."""

from __future__ import annotations

import json

from langchain_google_genai import ChatGoogleGenerativeAI

from neural_network_doctor.agents.research import ResearchReport, ResearchSource
from neural_network_doctor.graph.state import DiagnosisFinding, DoctorState
from neural_network_doctor.tools.agent_tools import (
    OBSERVATION_TOOL, RETRIEVAL_TOOL, build_agent_tool_registry,
)
from neural_network_doctor.utils.metrics import StandardMetrics


def test_registry_assigns_read_only_tools_to_correct_agents() -> None:
    state = DoctorState(
        diagnosis_findings=[DiagnosisFinding(issue="Possible overfitting", evidence="Measured gap.")],
        evaluation_metrics=StandardMetrics(training_accuracy=0.97, validation_accuracy=0.71),
    )
    observed: list[DoctorState] = []
    source = ResearchSource(
        source_id="keras_dropout_c0", title="Local summary", source_reference="local://summary",
        excerpt="Dropout can help prevent overfitting.",
    )

    def retriever(current: DoctorState) -> tuple[ResearchSource, ...]:
        observed.append(current)
        return (source,)

    registry = build_agent_tool_registry(state, retriever)
    assert {tool.name for tool in registry["diagnosis"]} == {OBSERVATION_TOOL}
    assert {tool.name for tool in registry["research"]} == {RETRIEVAL_TOOL, OBSERVATION_TOOL}
    assert registry["modification"] == registry["evaluation"] == ()
    retrieved = json.loads(registry["research"][0].invoke({}))
    assert observed == [state]
    assert retrieved == {"sources": [source.model_dump(mode="json")]}
    observations = json.loads(registry["diagnosis"][0].invoke({}))
    assert observations["evaluation_metrics"]["validation_accuracy"] == 0.71
    assert observations["evaluation_metrics"]["training_accuracy"] == 0.97
    assert observations["baseline_metrics"] is None
    assert observations["diagnosis_findings"][0]["issue"] == "Possible overfitting"
    assert "experiment_history" not in observations


def test_installed_gemini_client_prepares_tool_and_structured_bindings_offline() -> None:
    client = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", api_key="unit-test-placeholder")
    registry = build_agent_tool_registry(DoctorState(), lambda state: ())
    bound = client.bind_tools(registry["research"])
    structured = client.with_structured_output(ResearchReport, method="json_schema")
    assert bound is not None and structured is not None
