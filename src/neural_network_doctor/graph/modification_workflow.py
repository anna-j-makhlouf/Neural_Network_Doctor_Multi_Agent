"""Isolated Task 6 LangGraph node for validated modification proposals."""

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

from neural_network_doctor.agents.modification import (
    ModificationInputError, ModificationReport, ModificationValidationError,
    modification_messages, validate_modification_input, validate_modification_report,
)
from neural_network_doctor.graph.state import DoctorState
from neural_network_doctor.graph.workflow import invoke_doctor_graph
from neural_network_doctor.utils.api_diagnostics import api_failure_message
from neural_network_doctor.utils.gemini import GeminiConfigurationError, create_gemini_client


ERROR_PREFIX = "Modification: "
NO_DIAGNOSIS = "Modification needs a diagnosis finding before proposing an experiment."
NO_RESEARCH = "No research recommendation was supplied; no modification was proposed."


def _other_errors(state: DoctorState) -> list[str]:
    return [error for error in state.errors if not error.startswith(ERROR_PREFIX)]


def _other_warnings(state: DoctorState) -> list[str]:
    return [warning for warning in state.warnings if warning not in (NO_DIAGNOSIS, NO_RESEARCH)]


def _update(state: DoctorState, **changes: object) -> dict[str, object]:
    state.with_updates(**changes)
    return changes


def _failure(state: DoctorState, message: str) -> dict[str, object]:
    return _update(
        state,
        proposed_modifications=[], modification_summary=None,
        errors=[*_other_errors(state), f"{ERROR_PREFIX}{message}"],
        warnings=_other_warnings(state),
    )


def make_modification_node(
    client_factory: Callable[[], BaseChatModel] = create_gemini_client,
    *, debug_api: bool = False,
) -> Callable[[DoctorState], dict[str, object]]:
    """Create the validated proposal node for either workflow."""

    def modification_node(state: DoctorState) -> dict[str, object]:
        if not state.diagnosis_findings or not state.research_evidence:
            explanation = NO_DIAGNOSIS if not state.diagnosis_findings else NO_RESEARCH
            return _update(
                state,
                stage="modification", proposed_modifications=[],
                modification_summary=explanation,
                warnings=[*_other_warnings(state), explanation], errors=_other_errors(state),
            )
        try:
            validate_modification_input(state)
            structured = client_factory().with_structured_output(
                ModificationReport, method="json_schema"
            )
            response = structured.invoke(modification_messages(state), max_output_tokens=1024)
            report, proposals = validate_modification_report(response, state)
        except ModificationInputError as error:
            return _failure(state, str(error))
        except GeminiConfigurationError as error:
            return _failure(state, api_failure_message("Gemini configuration failed. Check GOOGLE_API_KEY and GEMINI settings.", "Modification", error, enabled=debug_api))
        except GoogleAuthenticationError as error:
            return _failure(state, api_failure_message("Gemini authentication failed. Check GOOGLE_API_KEY.", "Modification", error, enabled=debug_api))
        except GooglePermissionDeniedError as error:
            return _failure(state, api_failure_message("Gemini access was denied. Check key permissions and model access.", "Modification", error, enabled=debug_api))
        except GoogleRateLimitError as error:
            return _failure(state, api_failure_message("Gemini rate limit or quota reached. Try again later.", "Modification", error, enabled=debug_api))
        except (TimeoutError, httpx.TimeoutException) as error:
            return _failure(state, api_failure_message("Gemini request timed out. Check GEMINI_TIMEOUT_SECONDS.", "Modification", error, enabled=debug_api))
        except httpx.ConnectError as error:
            return _failure(state, api_failure_message("Could not connect to Gemini. Check network access.", "Modification", error, enabled=debug_api))
        except (GoogleInvalidRequestError, GoogleModelNotFoundError) as error:
            return _failure(state, api_failure_message("Gemini request was rejected. Check GEMINI_MODEL and the prompt.", "Modification", error, enabled=debug_api))
        except GoogleAPIError as error:
            return _failure(state, api_failure_message("Gemini service is temporarily unavailable. Try again later.", "Modification", error, enabled=debug_api))
        except ChatGoogleGenerativeAIError as error:
            return _failure(state, api_failure_message("Gemini request failed. Check the model configuration.", "Modification", error, enabled=debug_api))
        except (NotImplementedError, AttributeError):
            return _failure(state, "The selected Gemini client does not support structured modification output.")
        except (ModificationValidationError, ValidationError, OutputParserException, ValueError, TypeError):
            return _failure(state, "Gemini returned invalid or unsupported modification proposals.")
        except Exception as error:
            return _failure(state, api_failure_message("Gemini modification failed. Check network and configuration.", "Modification", error, enabled=debug_api))
        return _update(
            state,
            stage="modification", proposed_modifications=proposals,
            modification_summary=report.summary,
            warnings=_other_warnings(state), errors=_other_errors(state),
        )

    return modification_node


def build_modification_graph(
    client_factory: Callable[[], BaseChatModel] = create_gemini_client,
    *, debug_api: bool = False,
) -> CompiledStateGraph:
    """Compile one proposal node; never mutate a Keras model or experiment log."""
    builder = StateGraph(DoctorState)
    builder.add_node("modification_agent", make_modification_node(client_factory, debug_api=debug_api))
    builder.add_edge(START, "modification_agent")
    builder.add_edge("modification_agent", END)
    return builder.compile()


def invoke_modification_graph(
    initial_state: DoctorState,
    client_factory: Callable[[], BaseChatModel] = create_gemini_client,
    *, debug_api: bool = False,
) -> DoctorState:
    """Validate both state boundaries around the isolated modification graph."""
    return invoke_doctor_graph(initial_state, build_modification_graph(client_factory, debug_api=debug_api))
