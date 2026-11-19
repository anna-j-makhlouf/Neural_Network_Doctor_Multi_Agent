"""Isolated Task 4 LangGraph node for evidence-based Gemini diagnosis."""

from __future__ import annotations

from collections.abc import Callable

import httpx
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


def build_diagnosis_graph(
    client_factory: Callable[[], BaseChatModel] = create_gemini_client,
) -> CompiledStateGraph:
    """Compile one diagnosis node; create Gemini only if measurements exist."""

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
        except GeminiConfigurationError:
            return _failure(state, "Gemini configuration failed. Check GOOGLE_API_KEY and GEMINI settings.")
        except GoogleAuthenticationError:
            return _failure(state, "Gemini authentication failed. Check GOOGLE_API_KEY.")
        except GooglePermissionDeniedError:
            return _failure(state, "Gemini access was denied. Check key permissions and model access.")
        except GoogleRateLimitError:
            return _failure(state, "Gemini rate limit or quota reached. Try again later.")
        except (TimeoutError, httpx.TimeoutException):
            return _failure(state, "Gemini request timed out. Check GEMINI_TIMEOUT_SECONDS.")
        except (GoogleInvalidRequestError, GoogleModelNotFoundError):
            return _failure(state, "Gemini request was rejected. Check GEMINI_MODEL and the prompt.")
        except GoogleAPIError:
            return _failure(state, "Gemini service is temporarily unavailable. Try again later.")
        except ChatGoogleGenerativeAIError:
            return _failure(state, "Gemini request failed. Check the model configuration.")
        except (NotImplementedError, AttributeError):
            return _failure(state, "The selected Gemini client does not support structured diagnosis output.")
        except (ValidationError, DiagnosisValidationError, ValueError, TypeError):
            return _failure(state, "Gemini returned invalid or unsupported diagnosis claims.")
        except Exception:
            return _failure(state, "Gemini diagnosis failed. Check network and configuration.")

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

    builder = StateGraph(DoctorState)
    builder.add_node("diagnosis_agent", diagnosis_node)
    builder.add_edge(START, "diagnosis_agent")
    builder.add_edge("diagnosis_agent", END)
    return builder.compile()


def invoke_diagnosis_graph(
    initial_state: DoctorState,
    client_factory: Callable[[], BaseChatModel] = create_gemini_client,
) -> DoctorState:
    """Validate graph input and final partial update."""
    return invoke_doctor_graph(initial_state, build_diagnosis_graph(client_factory))
