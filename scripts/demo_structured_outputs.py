"""Demonstrate the four existing structured-output contracts without Gemini.

All metrics and experiment records are fictional inputs supplied before this
script runs. Nothing is trained, modified, retrieved, or measured here.
"""

from __future__ import annotations

from pydantic import ValidationError

from neural_network_doctor.agents.diagnosis import (
    DiagnosisReport, DiagnosisValidationError, build_diagnosis_evidence,
    validate_diagnosis_report,
)
from neural_network_doctor.agents.evaluation import (
    EvaluationReport, assess_evaluation, validate_evaluation_report,
)
from neural_network_doctor.agents.modification import validate_modification_report
from neural_network_doctor.agents.research import validate_research_report
from neural_network_doctor.graph.evaluation_workflow import invoke_evaluation_graph
from neural_network_doctor.graph.state import DoctorState

if __package__:
    from scripts.demo_integrated import DEMO_SOURCES, mocked_clients, synthetic_state
else:
    from demo_integrated import DEMO_SOURCES, mocked_clients, synthetic_state


def main() -> int:
    print("Task 12 structured outputs: offline, scripted responses only.")
    print("All model references, metrics, and completed experiments are synthetic.")
    clients = mocked_clients()
    state = synthetic_state(with_history=True)

    diagnosis_response = clients[0].with_structured_output.return_value.invoke.return_value
    diagnosis_evidence = build_diagnosis_evidence(state)
    diagnosis = validate_diagnosis_report(diagnosis_response, diagnosis_evidence)
    state = state.with_updates(
        diagnosis_findings=diagnosis.findings, diagnosis_summary=diagnosis.summary,
    )
    print(f"Valid DiagnosisReport: {len(state.diagnosis_findings)} grounded finding(s).")

    research_response = clients[1].with_structured_output.return_value.invoke.return_value
    research, evidence = validate_research_report(research_response, state, DEMO_SOURCES)
    state = state.with_updates(
        research_evidence=evidence, research_summary=research.summary,
    )
    print(f"Valid ResearchReport: {len(evidence)} source-attributed recommendation(s).")

    modification_response = clients[2].with_structured_output.return_value.invoke.return_value
    modification, proposals = validate_modification_report(modification_response, state)
    state = state.with_updates(
        proposed_modifications=proposals, modification_summary=modification.summary,
    )
    print(f"Valid ModificationReport: {len(proposals)} checked proposal(s); no change applied.")

    evaluation_response = clients[3].with_structured_output.return_value.invoke.return_value
    assessment = assess_evaluation(state)
    evaluation = validate_evaluation_report(evaluation_response, assessment)
    evaluated = invoke_evaluation_graph(state, client_factory=lambda: clients[3])
    assert evaluation.interpretation == assessment.interpretation
    assert evaluated.best_validation_score == float(assessment.best_referenced.score)
    assert evaluated.experiment_history == state.experiment_history
    print(
        "Valid EvaluationReport: Python-verified "
        f"{assessment.interpretation}; decision {evaluated.evaluation_decision}."
    )

    try:
        DiagnosisReport.model_validate({"summary": "Missing required findings."})
    except ValidationError:
        print("Malformed DiagnosisReport: rejected by Pydantic schema.")
    else:
        raise AssertionError("Missing findings were accepted")

    unsupported = {
        "findings": [{
            "issue": "Possible overfitting",
            "evidence": "Latest evaluation validation accuracy is 0.99.",
            "certainty": "suspected",
        }],
        "summary": "The measured value may indicate a gap.",
    }
    DiagnosisReport.model_validate(unsupported)
    try:
        validate_diagnosis_report(unsupported, diagnosis_evidence)
    except DiagnosisValidationError:
        print("Schema-valid fabricated measurement: rejected by scientific validation.")
    else:
        raise AssertionError("An unsupported measurement was accepted")

    assert DoctorState.model_validate_json(evaluated.model_dump_json()) == evaluated
    print("Validated DoctorState JSON round trip: passed.")
    print("Offline structured-output demonstration succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
