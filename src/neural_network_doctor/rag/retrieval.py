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
    metrics = state.evaluation_metrics or state.baseline_metrics
    if metrics:
        parts.append("Measured metrics: " + ", ".join(
            f"{key}={value}" for key, value in metrics.model_dump(exclude_none=True).items()
            if key != "additional_metrics"
        ))
    if state.best_learning_rate is not None or state.baseline_learning_rate is not None:
        rate = state.best_learning_rate if state.best_learning_rate is not None else state.baseline_learning_rate
        parts.append(f"Current best learning rate: {rate}")
    architecture = state.best_architecture_summary or state.architecture_summary
    if architecture and len(architecture) <= 600:
        parts.append(f"Current architecture: {architecture}")
    if state.training_history:
        for name in ("training_loss", "validation_loss", "training_accuracy", "validation_accuracy"):
            values = getattr(state.training_history, name)
            if values and len(values) > 1:
                parts.append(f"{name} first={values[0]} last={values[-1]}")
    for attempt in state.attempted_modifications[-3:]:
        result = next((item for item in state.experiment_history if item.experiment_number == attempt.experiment_number), None)
        score = (getattr(result.validation_metrics, state.optimization_objective.metric_name, None)
                 if result and state.optimization_objective else None)
        parts.append(f"Attempt {attempt.experiment_number}: {attempt.proposal.kind}, {attempt.status}, objective={score}")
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

    def retrieve(self, state: DoctorState, query: str) -> tuple[ResearchSource, ...]:
        """Search with a query phrased by the Research Agent (same k and threshold).

        Without diagnosis findings nothing is retrieved, as for the state query.
        """
        if not state.diagnosis_findings:
            return ()
        return self.store.search(query, top_k=self.top_k, max_distance=self.max_distance)
