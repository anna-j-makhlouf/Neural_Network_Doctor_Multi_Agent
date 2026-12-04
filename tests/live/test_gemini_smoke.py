"""Opt-in live smoke tests: the production agent nodes against the real Gemini API.

Skipped unless RUN_LIVE_GEMINI=1 (and a key is configured). About 5 calls on
the configured model; no training. Run with:

    RUN_LIVE_GEMINI=1 .venv/bin/python -m pytest tests/live -m live -q
"""

from __future__ import annotations

import os
import re

import pytest
from langchain_core.messages import AIMessage

from neural_network_doctor.agents.research import ResearchSource
from neural_network_doctor.graph.diagnosis_workflow import make_diagnosis_node
from neural_network_doctor.graph.evaluation_workflow import make_evaluation_node
from neural_network_doctor.graph.modification_workflow import make_modification_node
from neural_network_doctor.graph.research_workflow import RETRIEVAL_FALLBACK, make_research_node
from neural_network_doctor.graph.state import DiagnosisFinding, DoctorState, OptimizationObjective
from neural_network_doctor.tools.agent_tools import RETRIEVAL_TOOL
from neural_network_doctor.utils.gemini import GeminiConfigurationError, create_gemini_client, load_gemini_config
from neural_network_doctor.utils.metrics import MetricHistory, StandardMetrics


def _live_enabled() -> bool:
    if os.getenv("RUN_LIVE_GEMINI") != "1":
        return False
    try:
        load_gemini_config()
    except GeminiConfigurationError:
        return False
    return True


pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not _live_enabled(), reason="set RUN_LIVE_GEMINI=1 and GOOGLE_API_KEY to call Gemini"),
]

ARCHITECTURE = (
    "Built Dense-only Sequential model; input shape (None, 64); output shape (None, 10); "
    "Layer index 0: hidden Dense(32, relu, 2080) -> Layer index 1: hidden Dense(16, relu, 528) "
    "-> Layer index 2: output Dense(10, softmax, 170)"
)


def _diagnosed_state() -> DoctorState:
    return DoctorState(
        model_ref="baseline.keras", architecture_summary=ARCHITECTURE, dataset_ref="digits",
        optimization_objective=OptimizationObjective(metric_name="validation_accuracy", direction="maximize"),
        baseline_learning_rate=1e-5,
        diagnosis_findings=[DiagnosisFinding(
            issue="Training stalled near chance accuracy",
            evidence="Training loss 2.307 -> 2.291 over 8 epochs; validation accuracy 0.15.",
            certainty="confirmed",
        )],
    )


def _source() -> ResearchSource:
    return ResearchSource(
        source_id="kb_low_learning_rate_c0", title="low learning rate (original technical synthesis)",
        source_reference="https://keras.io/api/optimizers/",
        excerpt=("Slow, consistent improvement at a very low learning rate can indicate slow optimization. "
                 "Test a higher supported learning rate while holding other settings fixed."),
    )


def test_live_diagnosis_returns_validated_findings() -> None:
    state = DoctorState(
        model_ref="baseline.keras", architecture_summary=ARCHITECTURE, dataset_ref="digits",
        optimization_objective=OptimizationObjective(metric_name="validation_accuracy", direction="maximize"),
        training_history=MetricHistory(
            training_loss=[2.307, 2.303, 2.299, 2.295, 2.291],
            validation_loss=[2.306, 2.302, 2.299, 2.296, 2.293],
            training_accuracy=[0.12, 0.13, 0.14, 0.15, 0.16],
            validation_accuracy=[0.11, 0.12, 0.13, 0.14, 0.15],
        ),
        evaluation_metrics=StandardMetrics(training_accuracy=0.16, validation_accuracy=0.15,
                                           training_loss=2.291, validation_loss=2.293),
    )
    update = make_diagnosis_node(create_gemini_client)(state)
    assert not update.get("errors"), update.get("errors")
    assert update["diagnosis_findings"], "Gemini returned no findings for clearly stalled training"


def test_live_research_requests_retrieval_with_its_own_query() -> None:
    queries: list[str] = []

    class Retriever:
        top_k = 4

        def __call__(self, state):
            return (_source(),)

        def retrieve(self, state, query):
            queries.append(query)
            return (_source(),)

    state = _diagnosed_state()
    update = make_research_node(client_factory=create_gemini_client, tool_calling=True,
                                tool_retriever=Retriever(), retrieval_fallback=True)(state)
    assert not update.get("errors"), update.get("errors")
    assert update["research_evidence"], "no grounded research evidence"
    requests = [m for m in update["messages"] if isinstance(m, AIMessage) and m.tool_calls]
    assert any(call["name"] == RETRIEVAL_TOOL for m in requests for call in m.tool_calls), (
        "model did not request retrieval" + (" (fallback used)" if RETRIEVAL_FALLBACK in update["warnings"] else "")
    )
    assert queries, "retrieval was requested without an agent-written query"


def test_live_modification_returns_valid_executable_proposals() -> None:
    from neural_network_doctor.graph.state import ResearchEvidence

    state = _diagnosed_state().with_updates(research_evidence=[ResearchEvidence(
        source="kb_low_learning_rate_c0 | low learning rate | https://keras.io/api/optimizers/",
        recommendation=("For Training stalled near chance accuracy: test a higher supported learning rate. "
                        "Supporting excerpt: Test a higher supported learning rate"),
    )])
    update = make_modification_node(create_gemini_client)(state)
    assert not update.get("errors"), update.get("errors")
    assert 1 <= len(update["proposed_modifications"]) <= 3


def test_live_evaluation_interprets_verified_comparison() -> None:
    from tests.test_evaluation import _state

    update = make_evaluation_node(create_gemini_client)(_state())
    assert not update.get("errors"), update.get("errors")
    assert update["evaluation_decision"] in ("continue", "stop")
    # Whole words only: "improvement" must not count as "prove".
    banned = re.compile(r"\b(prove[sn]?|proving|confirm(s|ed|ing)?|guarantee[sd]?|definitely)\b", re.I)
    assert not banned.search(update["evaluation_summary"]), update["evaluation_summary"]
