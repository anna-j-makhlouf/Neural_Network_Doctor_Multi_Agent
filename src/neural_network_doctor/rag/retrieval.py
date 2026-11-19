"""Deterministic diagnosis-derived queries for the persistent vector index."""

from __future__ import annotations

from dataclasses import dataclass

from neural_network_doctor.agents.research import ResearchSource
from neural_network_doctor.graph.state import DoctorState
from neural_network_doctor.rag.store import RAGStoreError, ResearchVectorStore


MAX_QUERY_CHARS = 2400


def build_diagnosis_query(state: DoctorState) -> str | None:
    """Use supplied diagnosis text only; no findings means no retrieval query."""
    if not state.diagnosis_findings:
        return None
    parts = [finding.issue for finding in state.diagnosis_findings]
    if state.diagnosis_summary:
        parts.append(state.diagnosis_summary)
    if state.optimization_objective:
        parts.append(f"Objective: {state.optimization_objective.metric_name} {state.optimization_objective.direction}")
    query = ". ".join(parts)
    if len(query) > MAX_QUERY_CHARS:
        raise RAGStoreError("Diagnosis text exceeds the retrieval query limit")
    return query


def retrieve_research_sources(
    state: DoctorState, store: ResearchVectorStore, *, top_k: int = 4,
    max_distance: float | None = 1.4,
) -> tuple[ResearchSource, ...]:
    query = build_diagnosis_query(state)
    if query is None:
        return ()
    return store.search(query, top_k=top_k, max_distance=max_distance)


@dataclass(frozen=True)
class DiagnosisRetriever:
    store: ResearchVectorStore
    top_k: int = 4
    max_distance: float | None = 1.4

    def __call__(self, state: DoctorState) -> tuple[ResearchSource, ...]:
        return retrieve_research_sources(
            state, self.store, top_k=self.top_k, max_distance=self.max_distance,
        )
