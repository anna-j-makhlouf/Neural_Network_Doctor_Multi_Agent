"""Isolated one-node Gemini demonstration using the existing DoctorState."""

from __future__ import annotations

from collections.abc import Callable

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage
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

from neural_network_doctor.graph.state import DoctorState
from neural_network_doctor.graph.workflow import invoke_doctor_graph
from neural_network_doctor.utils.gemini import GeminiConfigurationError, create_gemini_client


DEMO_PROMPT = (
    "Explain in two sentences why validation accuracy matters when evaluating "
    "a neural network."
)


def _failure(state: DoctorState, message: str) -> dict[str, object]:
    errors = [*state.errors, message]
    state.with_updates(errors=errors)
    return {"errors": errors}


def build_gemini_demo_graph(
    client_factory: Callable[[], BaseChatModel] = create_gemini_client,
) -> CompiledStateGraph:
    """Compile a graph whose client is created only when the node runs."""

    def gemini_node(state: DoctorState) -> dict[str, object]:
        prompt = next(
            (message for message in reversed(state.messages) if isinstance(message, HumanMessage)),
            None,
        )
        if prompt is None or not prompt.text.strip():
            return _failure(state, "Gemini needs a nonempty HumanMessage prompt.")

        try:
            response = client_factory().invoke([prompt])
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
        except Exception:
            return _failure(state, "Gemini request failed. Check network and configuration.")

        if not isinstance(response, AIMessage) or not response.text.strip():
            return _failure(state, "Gemini returned an empty or invalid AIMessage response.")
        state.with_updates(messages=[*state.messages, response], stage="finished")
        return {"messages": [response], "stage": "finished"}

    builder = StateGraph(DoctorState)
    builder.add_node("gemini_demo", gemini_node)
    builder.add_edge(START, "gemini_demo")
    builder.add_edge("gemini_demo", END)
    return builder.compile()


def invoke_gemini_demo_graph(
    initial_state: DoctorState,
    client_factory: Callable[[], BaseChatModel] = create_gemini_client,
) -> DoctorState:
    """Validate both sides of one Gemini demonstration invocation."""
    return invoke_doctor_graph(initial_state, build_gemini_demo_graph(client_factory))
