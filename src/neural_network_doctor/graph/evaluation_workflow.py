"""Isolated Task 7 LangGraph node for measured experiment evaluation."""

from __future__ import annotations

from collections.abc import Callable

import httpx
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_google_genai.chat_models import (
    ChatGoogleGenerativeAIError, GoogleAPIError, GoogleAuthenticationError,
    GoogleInvalidRequestError, GoogleModelNotFoundError,
    GooglePermissionDeniedError, GoogleRateLimitError,
)
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import ValidationError

from neural_network_doctor.agents.evaluation import (
    EvaluationAssessment, EvaluationEvidenceError, EvaluationReport,
    EvaluationValidationError, assess_evaluation, evaluation_messages,
    validate_evaluation_report,
)
from neural_network_doctor.graph.state import DoctorState
from neural_network_doctor.graph.workflow import invoke_doctor_graph
from neural_network_doctor.utils.gemini import GeminiConfigurationError, create_gemini_client


ERROR_PREFIX = "Evaluation: "
WARNING_PREFIX = "Evaluation: "


def _other_errors(state: DoctorState) -> list[str]:
    return [error for error in state.errors if not error.startswith(ERROR_PREFIX)]


def _other_warnings(state: DoctorState) -> list[str]:
    return [warning for warning in state.warnings if not warning.startswith(WARNING_PREFIX)]


def _update(state: DoctorState, **changes: object) -> dict[str, object]:
    state.with_updates(**changes)
    return changes


def _budget_decision(state: DoctorState) -> str | None:
    return "stop" if state.current_experiment >= state.max_experiments else None


def _best_fields(assessment: EvaluationAssessment) -> dict[str, object]:
    candidate = assessment.best_referenced
    if candidate is None:
        return {}
    return {
        "best_validation_score": float(candidate.score),
        "best_model_ref": candidate.model_ref,
    }


def _blocked(state: DoctorState, reason: str) -> dict[str, object]:
    """Record an explicit insufficient-evidence outcome without calling Gemini."""
    if len(state.failed_experiments) > 12:
        findings = [
            f"{len(state.failed_experiments)} attempts failed without measured validation results."
        ]
    else:
        findings = [
            f"Attempt {failure.experiment_number} failed; no validation result was measured."
            for failure in state.failed_experiments
        ]
    return _update(
        state,
        stage="evaluation", evaluation_findings=findings,
        evaluation_summary=reason, evaluation_decision=_budget_decision(state),
        warnings=[*_other_warnings(state), f"{WARNING_PREFIX}{reason}"],
        errors=_other_errors(state),
    )


def _explanation_failure(
    state: DoctorState, assessment: EvaluationAssessment, message: str,
) -> dict[str, object]:
    """Keep fresh Python facts; discard prior and rejected Gemini prose."""
    return _update(
        state,
        stage="evaluation",
        evaluation_findings=list(assessment.findings),
        evaluation_summary="Verified comparison recorded; Gemini interpretation unavailable.",
        evaluation_decision=_budget_decision(state),
        errors=[*_other_errors(state), f"{ERROR_PREFIX}{message}"],
        warnings=_other_warnings(state),
        **_best_fields(assessment),
    )


def build_evaluation_graph(
    client_factory: Callable[[], BaseChatModel] = create_gemini_client,
) -> CompiledStateGraph:
    """Compile one evaluation node; only Python compares validation scores."""

    def evaluation_node(state: DoctorState) -> dict[str, object]:
        if state.optimization_objective is None:
            return _blocked(state, "An optimization objective is required.")
        if state.baseline_metrics is None:
            return _blocked(state, "Measured baseline metrics are required.")
        metric_name = state.optimization_objective.metric_name
        if getattr(state.baseline_metrics, metric_name) is None:
            return _blocked(state, f"Baseline has no measured {metric_name}.")
        if not state.experiment_history:
            return _blocked(state, "No completed experiment has a measured result.")
        try:
            assessment = assess_evaluation(state)
        except EvaluationEvidenceError as error:
            return _blocked(state, str(error))
        try:
            structured = client_factory().with_structured_output(
                EvaluationReport, method="json_schema"
            )
            response = structured.invoke(evaluation_messages(assessment), max_output_tokens=768)
            report = validate_evaluation_report(response, assessment)
        except GeminiConfigurationError:
            return _explanation_failure(state, assessment, "Gemini configuration failed. Check GOOGLE_API_KEY and GEMINI settings.")
        except GoogleAuthenticationError:
            return _explanation_failure(state, assessment, "Gemini authentication failed. Check GOOGLE_API_KEY.")
        except GooglePermissionDeniedError:
            return _explanation_failure(state, assessment, "Gemini access was denied. Check key permissions and model access.")
        except GoogleRateLimitError:
            return _explanation_failure(state, assessment, "Gemini rate limit or quota reached. Try again later.")
        except (TimeoutError, httpx.TimeoutException):
            return _explanation_failure(state, assessment, "Gemini request timed out. Check GEMINI_TIMEOUT_SECONDS.")
        except (GoogleInvalidRequestError, GoogleModelNotFoundError):
            return _explanation_failure(state, assessment, "Gemini request was rejected. Check GEMINI_MODEL and the prompt.")
        except GoogleAPIError:
            return _explanation_failure(state, assessment, "Gemini service is temporarily unavailable. Try again later.")
        except ChatGoogleGenerativeAIError:
            return _explanation_failure(state, assessment, "Gemini request failed. Check the model configuration.")
        except (NotImplementedError, AttributeError):
            return _explanation_failure(state, assessment, "The selected Gemini client does not support structured evaluation output.")
        except (EvaluationValidationError, ValidationError, OutputParserException, ValueError, TypeError):
            return _explanation_failure(state, assessment, "Gemini returned invalid or unsupported evaluation claims.")
        except Exception:
            return _explanation_failure(state, assessment, "Gemini evaluation failed. Check network and configuration.")

        if assessment.remaining_attempts == 0 and report.recommended_decision == "continue":
            # Budget is authoritative; discard prose that could imply another attempt.
            findings = [*assessment.findings, "The experiment attempt limit requires stopping."]
            summary = "Experiment attempt limit reached; no further attempt is available."
        else:
            findings = [*assessment.findings, *report.findings, f"Decision rationale: {report.rationale}"]
            summary = report.summary
        decision = "stop" if assessment.remaining_attempts == 0 else report.recommended_decision
        return _update(
            state,
            stage="evaluation", evaluation_findings=findings,
            evaluation_summary=summary, evaluation_decision=decision,
            warnings=_other_warnings(state), errors=_other_errors(state),
            **_best_fields(assessment),
        )

    builder = StateGraph(DoctorState)
    builder.add_node("evaluation_agent", evaluation_node)
    builder.add_edge(START, "evaluation_agent")
    builder.add_edge("evaluation_agent", END)
    return builder.compile()


def invoke_evaluation_graph(
    initial_state: DoctorState,
    client_factory: Callable[[], BaseChatModel] = create_gemini_client,
) -> DoctorState:
    """Validate both state boundaries around the isolated evaluation graph."""
    return invoke_doctor_graph(initial_state, build_evaluation_graph(client_factory))
