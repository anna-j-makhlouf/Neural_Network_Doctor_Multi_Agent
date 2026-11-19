"""Isolated Task 4 LangGraph node for evidence-based Gemini diagnosis."""

from __future__ import annotations

from collections.abc import Callable

import httpx
from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_google_genai.chat_models import (
    ChatGoogleGenerativeAIError,
    GoogleAPIError,
    GoogleAuthenticationError,
    GoogleInvalidRequestError,
    GoogleModelNotFoundError,
    GooglePermissionDeniedError,
    GoogleRateLimitError,
)
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import ValidationError

from neural_network_doctor.agents.diagnosis import (
    DiagnosisReport,
    DiagnosisValidationError,
    build_diagnosis_evidence,
    diagnosis_messages,
    has_diagnostic_measurements,
    validate_diagnosis_report,
)
from neural_network_doctor.graph.state import DoctorState
from neural_network_doctor.graph.workflow import invoke_doctor_graph
from neural_network_doctor.utils.api_diagnostics import api_failure_message
from neural_network_doctor.utils.gemini import GeminiConfigurationError, create_gemini_client


INSUFFICIENT_EVIDENCE = "Insufficient evidence: supply measured evaluation metrics or training history."
DIAGNOSIS_ERROR_PREFIX = "Diagnosis: "


def _other_errors(state: DoctorState) -> list[str]:
    return [error for error in state.errors if not error.startswith(DIAGNOSIS_ERROR_PREFIX)]


def _other_warnings(state: DoctorState) -> list[str]:
    return [warning for warning in state.warnings if warning != INSUFFICIENT_EVIDENCE]


def _validated_update(state: DoctorState, **changes: object) -> dict[str, object]:
    state.with_updates(**changes)
    return changes


def _failure(state: DoctorState, message: str) -> dict[str, object]:
    return _validated_update(
        state,
        errors=[*_other_errors(state), f"{DIAGNOSIS_ERROR_PREFIX}{message}"],
        warnings=_other_warnings(state),
        diagnosis_findings=[],
        diagnosis_summary=None,
    )


_SCHEMA_REASONS = {
    "missing": "A required field is missing.",
    "string_too_short": "Required text is empty.",
    "string_type": "A field is not a string.",
    "literal_error": "A field has an unsupported label.",
    "list_type": "Findings must be a list.",
    "extra_forbidden": "The response contains an unexpected field.",
}
_SCHEMA_FIELDS = frozenset({"findings", "summary", "issue", "evidence", "certainty"})


def _schema_debug_reason(error: ValidationError) -> str:
    """Describe the first Pydantic error without echoing input or provider text."""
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
    state: DoctorState, production_message: str, *,
    debug_validation: bool, rule: str, reason: str,
) -> dict[str, object]:
    message = production_message
    if debug_validation:
        message = f"{production_message} Debug [{rule}]: {reason}"
    return _failure(state, message)


def make_diagnosis_node(
    client_factory: Callable[[], BaseChatModel] = create_gemini_client,
    *,
    debug_validation: bool = False,
    debug_api: bool = False,
) -> Callable[[DoctorState], dict[str, object]]:
    """Create a diagnosis node; create Gemini only if measurements exist."""

    def diagnosis_node(state: DoctorState) -> dict[str, object]:
        evidence = build_diagnosis_evidence(state)
        if not has_diagnostic_measurements(evidence):
            return _validated_update(
                state,
                stage="diagnosis",
                diagnosis_findings=[],
                diagnosis_summary=INSUFFICIENT_EVIDENCE,
                warnings=[*_other_warnings(state), INSUFFICIENT_EVIDENCE],
                errors=_other_errors(state),
            )
        try:
            structured_client = client_factory().with_structured_output(
                DiagnosisReport, method="json_schema"
            )
            response = structured_client.invoke(diagnosis_messages(evidence), max_output_tokens=512)
            report = validate_diagnosis_report(response, evidence)
        except GeminiConfigurationError as error:
            return _failure(state, api_failure_message("Gemini configuration failed. Check GOOGLE_API_KEY and GEMINI settings.", "Diagnosis", error, enabled=debug_api))
        except GoogleAuthenticationError as error:
            return _failure(state, api_failure_message("Gemini authentication failed. Check GOOGLE_API_KEY.", "Diagnosis", error, enabled=debug_api))
        except GooglePermissionDeniedError as error:
            return _failure(state, api_failure_message("Gemini access was denied. Check key permissions and model access.", "Diagnosis", error, enabled=debug_api))
        except GoogleRateLimitError as error:
            return _failure(state, api_failure_message("Gemini rate limit or quota reached. Try again later.", "Diagnosis", error, enabled=debug_api))
        except (TimeoutError, httpx.TimeoutException) as error:
            return _failure(state, api_failure_message("Gemini request timed out. Check GEMINI_TIMEOUT_SECONDS.", "Diagnosis", error, enabled=debug_api))
        except (GoogleInvalidRequestError, GoogleModelNotFoundError) as error:
            return _failure(state, api_failure_message("Gemini request was rejected. Check GEMINI_MODEL and the prompt.", "Diagnosis", error, enabled=debug_api))
        except GoogleAPIError as error:
            return _failure(state, api_failure_message("Gemini service is temporarily unavailable. Try again later.", "Diagnosis", error, enabled=debug_api))
        except ChatGoogleGenerativeAIError as error:
            return _failure(state, api_failure_message("Gemini request failed. Check the model configuration.", "Diagnosis", error, enabled=debug_api))
        except (NotImplementedError, AttributeError):
            return _failure(state, "The selected Gemini client does not support structured diagnosis output.")
        except DiagnosisValidationError as error:
            return _validation_failure(
                state, "Gemini returned an unsupported diagnosis claim.",
                debug_validation=debug_validation, rule=error.rule,
                reason=error.safe_reason,
            )
        except ValidationError as error:
            return _validation_failure(
                state, "Gemini returned an invalid diagnosis schema.",
                debug_validation=debug_validation, rule="schema",
                reason=_schema_debug_reason(error),
            )
        except OutputParserException as error:
            if isinstance(error.__cause__, ValidationError):
                return _validation_failure(
                    state, "Gemini returned an invalid diagnosis schema.",
                    debug_validation=debug_validation, rule="schema",
                    reason=_schema_debug_reason(error.__cause__),
                )
            return _validation_failure(
                state, "Gemini returned an invalid structured diagnosis response.",
                debug_validation=debug_validation, rule="structured_output_parse",
                reason="The response could not be parsed as a DiagnosisReport.",
            )
        except (ValueError, TypeError):
            return _validation_failure(
                state, "Gemini returned an invalid structured diagnosis response.",
                debug_validation=debug_validation, rule="structured_output",
                reason="Structured output setup or parsing failed.",
            )
        except Exception as error:
            return _failure(state, api_failure_message("Gemini diagnosis failed. Check network and configuration.", "Diagnosis", error, enabled=debug_api))

        # Full-list replacement makes a retry idempotent. Duplicate model entries
        # are collapsed while preserving first occurrence and stable order.
        findings = list(dict.fromkeys(report.findings))
        return _validated_update(
            state,
            stage="diagnosis",
            diagnosis_findings=findings,
            diagnosis_summary=report.summary,
            warnings=_other_warnings(state),
            errors=_other_errors(state),
        )

    return diagnosis_node


def build_diagnosis_graph(
    client_factory: Callable[[], BaseChatModel] = create_gemini_client,
    *,
    debug_validation: bool = False,
    debug_api: bool = False,
) -> CompiledStateGraph:
    """Compile the isolated diagnosis workflow."""
    builder = StateGraph(DoctorState)
    builder.add_node(
        "diagnosis_agent",
        make_diagnosis_node(client_factory, debug_validation=debug_validation, debug_api=debug_api),
    )
    builder.add_edge(START, "diagnosis_agent")
    builder.add_edge("diagnosis_agent", END)
    return builder.compile()


def invoke_diagnosis_graph(
    initial_state: DoctorState,
    client_factory: Callable[[], BaseChatModel] = create_gemini_client,
    *,
    debug_validation: bool = False,
    debug_api: bool = False,
) -> DoctorState:
    """Validate graph input and final partial update."""
    return invoke_doctor_graph(
        initial_state,
        build_diagnosis_graph(client_factory, debug_validation=debug_validation, debug_api=debug_api),
    )
