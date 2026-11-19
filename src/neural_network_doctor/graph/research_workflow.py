"""Isolated Task 5 graph for source-grounded research recommendations."""

from __future__ import annotations

from collections.abc import Callable, Sequence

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

from neural_network_doctor.agents.research import (
    ResearchInputError, ResearchReport, ResearchSource, ResearchValidationError,
    research_messages, validate_research_input, validate_research_report, validate_sources,
)
from neural_network_doctor.graph.state import DoctorState
from neural_network_doctor.graph.workflow import invoke_doctor_graph
from neural_network_doctor.utils.api_diagnostics import api_failure_message
from neural_network_doctor.utils.gemini import GeminiConfigurationError, create_gemini_client


ERROR_PREFIX = "Research: "
NO_DIAGNOSIS = "Research needs a diagnosis finding before recommendations can be grounded."
NO_SOURCES = "No research excerpts were supplied; no research recommendation was generated."
NO_RETRIEVED_SOURCES = "No relevant research excerpts were retrieved; no research recommendation was generated."


def _other_errors(state: DoctorState) -> list[str]:
    return [error for error in state.errors if not error.startswith(ERROR_PREFIX)]


def _other_warnings(state: DoctorState) -> list[str]:
    return [warning for warning in state.warnings if warning not in (NO_DIAGNOSIS, NO_SOURCES, NO_RETRIEVED_SOURCES)]


def _update(state: DoctorState, **changes: object) -> dict[str, object]:
    state.with_updates(**changes)
    return changes


def _failure(state: DoctorState, message: str) -> dict[str, object]:
    return _update(
        state,
        research_evidence=[], research_summary=None,
        errors=[*_other_errors(state), f"{ERROR_PREFIX}{message}"],
        warnings=_other_warnings(state),
    )


def make_research_node(
    sources: Sequence[ResearchSource] = (),
    client_factory: Callable[[], BaseChatModel] = create_gemini_client,
    *, debug_api: bool = False,
    source_provider: Callable[[DoctorState], Sequence[ResearchSource]] | None = None,
) -> Callable[[DoctorState], dict[str, object]]:
    """Create a research node with a validated source collection."""
    manual_sources = validate_sources(sources)
    if source_provider is not None and manual_sources:
        raise ValueError("Choose manual research sources or a retrieval provider")

    def research_node(state: DoctorState) -> dict[str, object]:
        if not state.diagnosis_findings:
            return _update(
                state, stage="research", research_evidence=[], research_summary=NO_DIAGNOSIS,
                warnings=[*_other_warnings(state), NO_DIAGNOSIS], errors=_other_errors(state),
            )
        if source_provider is not None:
            try:
                supplied = validate_sources(source_provider(state))
            except Exception:
                return _failure(state, "Research retrieval failed or produced invalid sources.")
        else:
            supplied = manual_sources
        if not supplied:
            explanation = NO_RETRIEVED_SOURCES if source_provider is not None else NO_SOURCES
            return _update(
                state, stage="research", research_evidence=[], research_summary=explanation,
                warnings=[*_other_warnings(state), explanation], errors=_other_errors(state),
            )
        try:
            validate_research_input(state)
            structured = client_factory().with_structured_output(
                ResearchReport, method="json_schema"
            )
            response = structured.invoke(
                research_messages(state, supplied), max_output_tokens=768
            )
            report, evidence = validate_research_report(response, state, supplied)
        except ResearchInputError as error:
            return _failure(state, str(error))
        except GeminiConfigurationError as error:
            return _failure(state, api_failure_message("Gemini configuration failed. Check GOOGLE_API_KEY and GEMINI settings.", "Research", error, enabled=debug_api))
        except GoogleAuthenticationError as error:
            return _failure(state, api_failure_message("Gemini authentication failed. Check GOOGLE_API_KEY.", "Research", error, enabled=debug_api))
        except GooglePermissionDeniedError as error:
            return _failure(state, api_failure_message("Gemini access was denied. Check key permissions and model access.", "Research", error, enabled=debug_api))
        except GoogleRateLimitError as error:
            return _failure(state, api_failure_message("Gemini rate limit or quota reached. Try again later.", "Research", error, enabled=debug_api))
        except (TimeoutError, httpx.TimeoutException) as error:
            return _failure(state, api_failure_message("Gemini request timed out. Check GEMINI_TIMEOUT_SECONDS.", "Research", error, enabled=debug_api))
        except (GoogleInvalidRequestError, GoogleModelNotFoundError) as error:
            return _failure(state, api_failure_message("Gemini request was rejected. Check GEMINI_MODEL and the prompt.", "Research", error, enabled=debug_api))
        except GoogleAPIError as error:
            return _failure(state, api_failure_message("Gemini service is temporarily unavailable. Try again later.", "Research", error, enabled=debug_api))
        except ChatGoogleGenerativeAIError as error:
            return _failure(state, api_failure_message("Gemini request failed. Check the model configuration.", "Research", error, enabled=debug_api))
        except (NotImplementedError, AttributeError):
            return _failure(state, "The selected Gemini client does not support structured research output.")
        except (ResearchValidationError, ValidationError, OutputParserException, ValueError, TypeError):
            return _failure(state, "Gemini returned invalid or unsupported research evidence.")
        except Exception as error:
            return _failure(state, api_failure_message("Gemini research failed. Check network and configuration.", "Research", error, enabled=debug_api))
        return _update(
            state,
            stage="research", research_evidence=evidence, research_summary=report.summary,
            warnings=_other_warnings(state), errors=_other_errors(state),
        )

    return research_node


def build_research_graph(
    sources: Sequence[ResearchSource] = (),
    client_factory: Callable[[], BaseChatModel] = create_gemini_client,
    *, debug_api: bool = False,
    source_provider: Callable[[DoctorState], Sequence[ResearchSource]] | None = None,
) -> CompiledStateGraph:
    """Compile the isolated research workflow."""
    builder = StateGraph(DoctorState)
    builder.add_node("research_agent", make_research_node(sources, client_factory, debug_api=debug_api, source_provider=source_provider))
    builder.add_edge(START, "research_agent")
    builder.add_edge("research_agent", END)
    return builder.compile()


def invoke_research_graph(
    initial_state: DoctorState,
    sources: Sequence[ResearchSource] = (),
    client_factory: Callable[[], BaseChatModel] = create_gemini_client,
    *, debug_api: bool = False,
    source_provider: Callable[[DoctorState], Sequence[ResearchSource]] | None = None,
) -> DoctorState:
    """Validate both state boundaries around the isolated research graph."""
    return invoke_doctor_graph(initial_state, build_research_graph(sources, client_factory, debug_api=debug_api, source_provider=source_provider))
