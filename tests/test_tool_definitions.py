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
    # Diagnosis and Evaluation use structured output only; toolsets differ.
    assert registry["diagnosis"] == registry["evaluation"] == registry["modification"] == ()
    assert {tool.name for tool in registry["research"]} == {RETRIEVAL_TOOL, OBSERVATION_TOOL}
    retrieved = json.loads(registry["research"][0].invoke({}))
    assert observed == [state]
    assert retrieved == {"sources": [source.model_dump(mode="json")]}
    observations = json.loads(registry["research"][1].invoke({}))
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


# --- P2-1: the Research Agent phrases its own retrieval query -----------------

import pytest
from pydantic import ValidationError

from neural_network_doctor.graph.research_workflow import _retrieved_sources
from neural_network_doctor.rag.retrieval import DiagnosisRetriever
from neural_network_doctor.tools.agent_tools import RetrievalArguments, retrieve_for_agent


def _src(name: str) -> ResearchSource:
    return ResearchSource(source_id=f"{name}_c0", title=name, source_reference=f"local://{name}",
                          excerpt=f"Excerpt about {name} for testing retrieval.")


class _FakeStore:
    def __init__(self, by_query: dict[str, tuple[ResearchSource, ...]]):
        self.by_query, self.queries = by_query, []

    def search(self, query, *, top_k=4, max_distance=1.4):
        self.queries.append(query)
        for key, sources in self.by_query.items():
            if key in query:
                return sources[:top_k]
        return ()


def _diagnosed() -> DoctorState:
    return DoctorState(diagnosis_findings=[DiagnosisFinding(issue="Validation loss plateau", evidence="Measured.")])


def test_retrieval_arguments_bound_the_agent_query() -> None:
    assert RetrievalArguments().query is None
    assert RetrievalArguments(query="plateau after learning-rate fix").query
    for bad in ({"query": "ab"}, {"query": "x" * 301}, {"top_k": 9}, {"query": 3}):
        with pytest.raises(ValidationError):
            RetrievalArguments.model_validate(bad)


def test_agent_query_ranks_first_and_is_topped_up_from_diagnosis() -> None:
    # Most specific key first: the diagnosis-derived query also contains "plateau".
    store = _FakeStore({"Validation loss plateau": (_src("shared"), _src("lowlr"), _src("lr2"), _src("lr3")),
                        "plateau": (_src("plateau"), _src("shared"))})
    retriever = DiagnosisRetriever(store)
    sources, used = retrieve_for_agent(retriever, _diagnosed(), "loss plateau remedies")
    assert [s.source_id for s in sources] == ["plateau_c0", "shared_c0", "lowlr_c0", "lr2_c0"]
    assert used == "agent+state"
    assert store.queries[0] == "loss plateau remedies"  # the agent's own words were searched


def test_without_query_or_query_interface_behaviour_is_unchanged() -> None:
    store = _FakeStore({"Validation loss plateau": (_src("lowlr"),)})
    assert retrieve_for_agent(DiagnosisRetriever(store), _diagnosed(), None)[1] == "state"
    plain = lambda state: (_src("legacy"),)
    sources, used = retrieve_for_agent(plain, _diagnosed(), "ignored query")
    assert used == "state" and [s.source_id for s in sources] == ["legacy_c0"]
    assert DiagnosisRetriever(store).retrieve(DoctorState(), "anything") == ()  # no findings, no search


def test_tool_reports_the_query_and_workflow_accepts_it() -> None:
    store = _FakeStore({"overfitting": (_src("dropout"),)})
    registry = build_agent_tool_registry(_diagnosed(), DiagnosisRetriever(store))
    content = registry["research"][0].invoke({"query": "overfitting after early stopping"})
    payload = json.loads(content)
    assert payload["query"] == {"agent_query": "overfitting after early stopping", "used": "agent"}
    from langchain_core.messages import ToolMessage
    message = ToolMessage(content=content, tool_call_id="c1", name=RETRIEVAL_TOOL)
    assert [s.source_id for s in _retrieved_sources([message])] == ["dropout_c0"]
