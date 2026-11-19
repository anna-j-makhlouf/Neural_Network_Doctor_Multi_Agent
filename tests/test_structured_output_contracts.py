"""Task 12 checks existing schemas and the two downstream prompt contracts."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from neural_network_doctor.agents.diagnosis import DiagnosisReport
from neural_network_doctor.agents.evaluation import EvaluationReport
from neural_network_doctor.agents.modification import (
    ModificationReport, ModificationValidationError, validate_modification_report,
)
from neural_network_doctor.agents.research import (
    MAX_DIAGNOSIS_EVIDENCE_CHARS, MAX_DIAGNOSIS_FINDINGS,
    MAX_DIAGNOSIS_ISSUE_CHARS, MAX_DIAGNOSIS_SUMMARY_CHARS,
    MAX_RESEARCH_EVIDENCE_CHARS, MAX_RESEARCH_SUMMARY_CHARS,
    ResearchReport, ResearchSource, ResearchValidationError, validate_research_report,
)
from neural_network_doctor.graph.state import DiagnosisFinding, DoctorState, ResearchEvidence


_VALID_REPORTS = [
    (DiagnosisReport, {"findings": [], "summary": "Insufficient evidence for a diagnosis."}),
    (ResearchReport, {"recommendations": [], "summary": "No relevant source was supplied."}),
    (ModificationReport, {"proposals": [], "summary": "No safe proposal is supported."}),
    (EvaluationReport, {
        "interpretation": "improvement_observed", "findings": [],
        "summary": "The measured outcome needs confirmation.",
        "recommended_decision": "continue", "rationale": "A controlled attempt may be useful.",
    }),
]


@pytest.mark.parametrize("schema,payload", _VALID_REPORTS)
def test_all_four_reports_have_required_fields_forbid_extras_and_roundtrip(schema, payload) -> None:
    report = schema.model_validate(payload)
    assert schema.model_validate_json(report.model_dump_json()) == report
    assert schema.model_validate(report) == report
    for field in payload:
        missing = {key: value for key, value in payload.items() if key != field}
        with pytest.raises(ValidationError):
            schema.model_validate(missing)
    with pytest.raises(ValidationError, match="extra_forbidden"):
        schema.model_validate({**payload, "invented_field": "untrusted"})


@pytest.mark.parametrize("schema,payload", [
    (DiagnosisReport, {"findings": None, "summary": "No diagnosis."}),
    (ResearchReport, {"recommendations": "not a list", "summary": "No source."}),
    (ModificationReport, {"proposals": [], "summary": None}),
    (EvaluationReport, {
        "interpretation": "unsupported", "findings": [], "summary": "Check",
        "recommended_decision": "continue", "rationale": "Check",
    }),
])
def test_wrong_types_nulls_and_enum_labels_fail_schema(schema, payload) -> None:
    with pytest.raises(ValidationError):
        schema.model_validate(payload)


def test_diagnosis_output_fits_research_prompt_without_silent_truncation() -> None:
    finding = {"issue": "i" * MAX_DIAGNOSIS_ISSUE_CHARS,
               "evidence": "e" * MAX_DIAGNOSIS_EVIDENCE_CHARS}
    report = DiagnosisReport.model_validate({
        "findings": [finding] * MAX_DIAGNOSIS_FINDINGS,
        "summary": "s" * MAX_DIAGNOSIS_SUMMARY_CHARS,
    })
    assert len(report.findings) == MAX_DIAGNOSIS_FINDINGS
    assert report.findings[0].issue == finding["issue"]
    for bad in (
        {"findings": [finding] * (MAX_DIAGNOSIS_FINDINGS + 1), "summary": "ok"},
        {"findings": [{**finding, "issue": "i" * (MAX_DIAGNOSIS_ISSUE_CHARS + 1)}], "summary": "ok"},
        {"findings": [{**finding, "evidence": "e" * (MAX_DIAGNOSIS_EVIDENCE_CHARS + 1)}], "summary": "ok"},
        {"findings": [], "summary": "s" * (MAX_DIAGNOSIS_SUMMARY_CHARS + 1)},
    ):
        with pytest.raises(ValidationError):
            DiagnosisReport.model_validate(bad)


def test_omitted_diagnosis_certainty_defaults_to_suspected() -> None:
    report = DiagnosisReport.model_validate({
        "findings": [{"issue": "Possible issue", "evidence": "A supplied observation."}],
        "summary": "A cautious interpretation is possible.",
    })
    assert report.findings[0].certainty == "suspected"


def test_research_output_fits_modification_prompt_without_silent_truncation() -> None:
    report = ResearchReport.model_validate({
        "recommendations": [], "summary": "s" * MAX_RESEARCH_SUMMARY_CHARS,
    })
    assert len(report.summary) == MAX_RESEARCH_SUMMARY_CHARS
    with pytest.raises(ValidationError):
        ResearchReport.model_validate({
            "recommendations": [], "summary": "s" * (MAX_RESEARCH_SUMMARY_CHARS + 1),
        })
    state = DoctorState(diagnosis_findings=[DiagnosisFinding(
        issue="Possible overfitting", evidence="Measured gap.",
    )])
    source = ResearchSource(
        source_id="source", title="Local summary", source_reference="local://source",
        excerpt="Dropout can help prevent overfitting.",
    )
    oversized = {
        "recommendations": [{
            "source_id": "source", "related_issue": "Possible overfitting",
            "recommendation": "Consider testing dropout " + " cautiously" * 250,
            "supporting_quote": "can help prevent overfitting",
            "supporting_rationale": "The passage presents a possible experiment.",
        }],
        "summary": "A source-backed experiment is possible.",
    }
    assert len(oversized["recommendations"][0]["recommendation"]) > MAX_RESEARCH_EVIDENCE_CHARS
    with pytest.raises(ResearchValidationError, match="Modification input limit"):
        validate_research_report(oversized, state, (source,))


@pytest.mark.parametrize("kind,parameters,action", [
    ("learning_rate", {"value": 0.001}, "learning rate"),
    ("dropout", {"rate": 0.25}, "dropout"),
    ("l2", {"factor": 0.0001}, "L2 regularization"),
    ("layer_width", {"target_layer_index": 1, "units": 64}, "layer width"),
    ("early_stopping", {"monitor": "val_loss", "patience": 3,
                        "restore_best_weights": True}, "early stopping"),
])
def test_accepted_modification_proposal_has_exact_future_engine_parameters(
    kind: str, parameters: dict[str, object], action: str,
) -> None:
    state = DoctorState(
        diagnosis_findings=[DiagnosisFinding(issue="Possible overfitting", evidence="Measured gap.")],
        research_evidence=[ResearchEvidence(
            source="source | Local summary | local://source",
            recommendation=(f"For Possible overfitting: Consider testing {action}. "
                            "Supporting excerpt: A possible option. Rationale: Effects are unknown."),
        )],
        architecture_summary="Dense-only Sequential; Layer index 1: hidden Dense.",
    )
    report, proposals = validate_modification_report({
        "proposals": [{
            "kind": kind, "parameters": parameters,
            "rationale": "Test this supported change cautiously.",
            "research_evidence_index": 0,
        }],
        "summary": "One controlled experiment is proposed.",
    }, state)
    assert report.proposals[0].kind == kind
    assert len(proposals) == 1
    proposal = proposals[0]
    assert proposal.kind == kind and proposal.parameters == parameters
    assert proposal.research_evidence_index == 0
    assert {key: type(value) for key, value in proposal.parameters.items()} == {
        key: type(value) for key, value in parameters.items()
    }
    assert DoctorState.model_validate_json(
        state.with_updates(proposed_modifications=proposals).model_dump_json()
    ).proposed_modifications == proposals


@pytest.mark.parametrize("kind,parameters", [
    ("dropout", {"rate": True}),
    ("learning_rate", {"value": float("nan")}),
    ("l2", {"factor": float("inf")}),
    ("layer_width", {"target_layer_index": True, "units": 64}),
    ("early_stopping", {"monitor": "val_loss", "patience": True,
                        "restore_best_weights": True}),
])
def test_unsafe_parameter_types_never_become_proposals(kind: str, parameters: dict[str, object]) -> None:
    action = {
        "learning_rate": "learning rate", "dropout": "dropout", "l2": "L2 regularization",
        "layer_width": "layer width", "early_stopping": "early stopping",
    }[kind]
    state = DoctorState(
        diagnosis_findings=[DiagnosisFinding(issue="Possible overfitting", evidence="Measured gap.")],
        research_evidence=[ResearchEvidence(
            source="source", recommendation=f"Consider testing {action}.",
        )],
        architecture_summary="Dense-only Sequential; Layer index 1: hidden Dense.",
    )
    payload = {"proposals": [{
        "kind": kind, "parameters": parameters, "rationale": "Test this cautiously.",
        "research_evidence_index": 0,
    }], "summary": "One controlled experiment is proposed."}
    with pytest.raises((ValidationError, ModificationValidationError)) as error:
        validate_modification_report(payload, state)
    assert any(term in str(error.value).lower() for term in ("parameter", "requires a float"))
