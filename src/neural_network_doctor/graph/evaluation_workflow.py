"""Isolated Task 7 LangGraph node for measured experiment evaluation."""

from __future__ import annotations

from collections.abc import Callable

import httpx
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage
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
from neural_network_doctor.utils.api_diagnostics import api_failure_message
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


_SCHEMA_REASONS = {
    "missing": "A required field is missing.",
    "string_too_short": "Required text is empty.",
    "string_too_long": "Text exceeds the allowed length.",
    "string_type": "A field is not a string.",
    "literal_error": "A field has an unsupported label.",
    "list_type": "Findings must be a list.",
    "too_long": "The response contains too many findings.",
    "extra_forbidden": "The response contains an unexpected field.",
    "model_type": "The response is not a structured report.",
}
_SCHEMA_FIELDS = frozenset({
    "interpretation", "findings", "summary", "recommended_decision", "rationale",
})


def _schema_debug_reason(error: ValidationError) -> str:
    """Describe a Pydantic rule without echoing rejected values or provider text."""
    detail = error.errors(include_input=False, include_context=False, include_url=False)[0]
    location = detail.get("loc", ())
    path = [
        str(part) if isinstance(part, int) else part
        for part in location
        if isinstance(part, int) or part in _SCHEMA_FIELDS
    ]
    field = ".".join(path) if path else "response"
    raw_code = detail.get("type", "invalid")
    code = raw_code if raw_code in _SCHEMA_REASONS else "invalid"
    reason = _SCHEMA_REASONS.get(code, "A field failed schema validation.")
    return f"schema.{code} at {field}: {reason}"


def _validation_failure(
    state: DoctorState, assessment: EvaluationAssessment,
    production_message: str, *, debug_validation: bool, rule: str, reason: str,
) -> dict[str, object]:
    message = production_message
    if debug_validation:
        message = f"{production_message} Debug [{rule}]: {reason}"
    return _explanation_failure(state, assessment, message)


_CORRECTION_INSTRUCTIONS = {
    "outcome_label": "Copy verified_interpretation into interpretation exactly.",
    "numeric_claim": "Remove all numbers, percentages, scores, and experiment identifiers from free text.",
    "source_or_code": "Remove references, links, and code fragments from free text.",
    "winner_claim": "Do not name or choose a winner in free text; Python already chose it.",
    "unsupported_claim": "Remove unverified execution, metric, certainty, and future-improvement claims.",
    "unmeasured_tradeoff": "Remove any tradeoff that lacks a supplied measurement.",
    "outcome_wording": "Describe only outcome labels present in the verified Python comparisons.",
    "metric_scope": "Discuss only the selected validation metric and avoid other metric trends.",
    "schema": "Return all five EvaluationReport fields with their specified types and allowed labels.",
    "structured_output_parse": "Return one valid EvaluationReport object matching the requested schema.",
}


def _correction_rule(error: EvaluationValidationError | ValidationError | OutputParserException) -> str:
    if isinstance(error, EvaluationValidationError):
        return error.rule if error.rule in _CORRECTION_INSTRUCTIONS else "schema"
    if isinstance(error, ValidationError):
        return "schema"
    return "structured_output_parse"


def _correction_message(rule: str) -> HumanMessage:
    """Use only fixed instructions; never echo the rejected response or exception."""
    instruction = _CORRECTION_INSTRUCTIONS[rule]
    return HumanMessage(content=(
        f"Your previous structured response failed validation rule {rule}. "
        f"{instruction} Return a fresh response following the system schema. "
        "Do not add new measurements or claims."
    ))


def make_evaluation_node(
    client_factory: Callable[[], BaseChatModel] = create_gemini_client,
    *, debug_validation: bool = False, debug_api: bool = False,
    retry_invalid_response: bool = False,
) -> Callable[[DoctorState], dict[str, object]]:
    """Create the validated evaluation node for either workflow."""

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
            messages = evaluation_messages(assessment)
            for attempt in range(2 if retry_invalid_response else 1):
                try:
                    response = structured.invoke(messages, max_output_tokens=768)
                    report = validate_evaluation_report(response, assessment)
                    break
                except (EvaluationValidationError, ValidationError, OutputParserException) as error:
                    if attempt or not retry_invalid_response:
                        raise
                    messages = [*messages, _correction_message(_correction_rule(error))]
        except GeminiConfigurationError as error:
            return _explanation_failure(state, assessment, api_failure_message("Gemini configuration failed. Check GOOGLE_API_KEY and GEMINI settings.", "Evaluation", error, enabled=debug_api))
        except GoogleAuthenticationError as error:
            return _explanation_failure(state, assessment, api_failure_message("Gemini authentication failed. Check GOOGLE_API_KEY.", "Evaluation", error, enabled=debug_api))
        except GooglePermissionDeniedError as error:
            return _explanation_failure(state, assessment, api_failure_message("Gemini access was denied. Check key permissions and model access.", "Evaluation", error, enabled=debug_api))
        except GoogleRateLimitError as error:
            return _explanation_failure(state, assessment, api_failure_message("Gemini rate limit or quota reached. Try again later.", "Evaluation", error, enabled=debug_api))
        except (TimeoutError, httpx.TimeoutException) as error:
            return _explanation_failure(state, assessment, api_failure_message("Gemini request timed out. Check GEMINI_TIMEOUT_SECONDS.", "Evaluation", error, enabled=debug_api))
        except (GoogleInvalidRequestError, GoogleModelNotFoundError) as error:
            return _explanation_failure(state, assessment, api_failure_message("Gemini request was rejected. Check GEMINI_MODEL and the prompt.", "Evaluation", error, enabled=debug_api))
        except GoogleAPIError as error:
            return _explanation_failure(state, assessment, api_failure_message("Gemini service is temporarily unavailable. Try again later.", "Evaluation", error, enabled=debug_api))
        except ChatGoogleGenerativeAIError as error:
            return _explanation_failure(state, assessment, api_failure_message("Gemini request failed. Check the model configuration.", "Evaluation", error, enabled=debug_api))
        except (NotImplementedError, AttributeError):
            return _explanation_failure(state, assessment, "The selected Gemini client does not support structured evaluation output.")
        except EvaluationValidationError as error:
            return _validation_failure(
                state, assessment, "Gemini returned unsupported evaluation claims.",
                debug_validation=debug_validation, rule=error.rule,
                reason=error.safe_reason,
            )
        except ValidationError as error:
            return _validation_failure(
                state, assessment, "Gemini returned an invalid evaluation schema.",
                debug_validation=debug_validation, rule="schema",
                reason=_schema_debug_reason(error),
            )
        except OutputParserException as error:
            cause = error.__cause__ if isinstance(error.__cause__, ValidationError) else error.__context__
            if isinstance(cause, ValidationError):
                return _validation_failure(
                    state, assessment, "Gemini returned an invalid evaluation schema.",
                    debug_validation=debug_validation, rule="schema",
                    reason=_schema_debug_reason(cause),
                )
            return _validation_failure(
                state, assessment, "Gemini returned an invalid structured evaluation response.",
                debug_validation=debug_validation, rule="structured_output_parse",
                reason="The response could not be parsed as an EvaluationReport.",
            )
        except (ValueError, TypeError):
            return _validation_failure(
                state, assessment, "Gemini returned an invalid structured evaluation response.",
                debug_validation=debug_validation, rule="structured_output",
                reason="Structured output setup or parsing failed.",
            )
        except Exception as error:
            return _explanation_failure(state, assessment, api_failure_message("Gemini evaluation failed. Check network and configuration.", "Evaluation", error, enabled=debug_api))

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

    return evaluation_node


def build_evaluation_graph(
    client_factory: Callable[[], BaseChatModel] = create_gemini_client,
    *, debug_validation: bool = False, debug_api: bool = False,
    retry_invalid_response: bool = False,
) -> CompiledStateGraph:
    """Compile one evaluation node; only Python compares validation scores."""
    builder = StateGraph(DoctorState)
    builder.add_node(
        "evaluation_agent",
        make_evaluation_node(
            client_factory, debug_validation=debug_validation, debug_api=debug_api,
            retry_invalid_response=retry_invalid_response,
        ),
    )
    builder.add_edge(START, "evaluation_agent")
    builder.add_edge("evaluation_agent", END)
    return builder.compile()


def invoke_evaluation_graph(
    initial_state: DoctorState,
    client_factory: Callable[[], BaseChatModel] = create_gemini_client,
    *, debug_validation: bool = False, debug_api: bool = False,
    retry_invalid_response: bool = False,
) -> DoctorState:
    """Validate both state boundaries around the isolated evaluation graph."""
    return invoke_doctor_graph(
        initial_state,
        build_evaluation_graph(
            client_factory, debug_validation=debug_validation, debug_api=debug_api,
            retry_invalid_response=retry_invalid_response,
        ),
    )
