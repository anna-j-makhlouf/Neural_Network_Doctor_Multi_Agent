"""Show genuine LangChain tool-message flow offline or with opt-in live Gemini."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

import chromadb
from langchain_core.messages import AIMessage, ToolMessage

from neural_network_doctor.graph.integrated_workflow import invoke_integrated_graph
from neural_network_doctor.graph.research_workflow import invoke_research_graph
from neural_network_doctor.graph.state import DiagnosisFinding, DoctorState, OptimizationObjective
from neural_network_doctor.rag.documents import bundled_documents
from neural_network_doctor.rag.embeddings import (
    DEFAULT_EMBEDDING_MODEL, LocalSentenceTransformerEmbeddings,
)
from neural_network_doctor.rag.retrieval import DiagnosisRetriever
from neural_network_doctor.rag.store import DEFAULT_STORE, RAGStoreError, ResearchVectorStore
from neural_network_doctor.tools.agent_tools import RETRIEVAL_TOOL
from neural_network_doctor.utils.metrics import StandardMetrics
if __package__:
    from scripts.demo_rag import DemoFakeEmbeddings
else:
    from demo_rag import DemoFakeEmbeddings


def _offline_clients() -> tuple[MagicMock, MagicMock, MagicMock, MagicMock]:
    diagnosis, research, modification, evaluation = (MagicMock() for _ in range(4))
    diagnosis.return_value.with_structured_output.return_value.invoke.return_value = {
        "findings": [{
            "issue": "Possible overfitting",
            "evidence": "Training accuracy is 0.97 and latest validation accuracy is 0.71.",
            "certainty": "suspected",
        }],
        "summary": "The measured gap may be consistent with overfitting.",
    }
    research.return_value.bind_tools.return_value.invoke.return_value = AIMessage(
        content=[],
        response_metadata={"model_provider": "google_genai", "model_name": "gemini-3.5-flash-lite"},
        tool_calls=[{
            "name": RETRIEVAL_TOOL, "args": {}, "id": "offline_call_001", "type": "tool_call",
        }],
    )
    research.return_value.with_structured_output.return_value.invoke.return_value = {
        "recommendations": [{
            "source_id": "keras_dropout_c0", "related_issue": "Possible overfitting",
            "recommendation": "Consider testing dropout in a controlled experiment.",
            "supporting_quote": "can help prevent overfitting",
            "supporting_rationale": "The stored local summary describes a possible regularization option.",
        }],
        "summary": "The source supports testing, not a measured improvement.",
    }
    modification.return_value.with_structured_output.return_value.invoke.return_value = {
        "proposals": [{
            "kind": "dropout", "parameters": {"rate": 0.25},
            "rationale": "Test this source-backed option for the suspected issue.",
            "research_evidence_index": 0,
        }],
        "summary": "An experiment is proposed; no model was changed.",
    }
    return diagnosis, research, modification, evaluation


def _print_trace(state: DoctorState) -> bool:
    pairs = [
        (state.messages[index], state.messages[index + 1])
        for index in range(len(state.messages) - 1)
        if isinstance(state.messages[index], AIMessage)
        and isinstance(state.messages[index + 1], ToolMessage)
    ]
    if not pairs:
        print("No validated AIMessage-to-ToolMessage exchange was recorded.")
        return False
    for request, result in pairs:
        for call in request.tool_calls:
            if call["id"] == result.tool_call_id:
                print(f"AIMessage.tool_calls: {call['name']} id={call['id']}")
                print(f"ToolMessage: {result.name} tool_call_id={result.tool_call_id}")
                return True
    print("Tool-call and result identifiers did not match.")
    return False


def run_offline() -> int:
    with tempfile.TemporaryDirectory(prefix="doctor-tool-demo-") as directory:
        store = ResearchVectorStore(
            DemoFakeEmbeddings(), model_id="offline-tool-demo-fake-v1", dimension=8,
            persist_directory=Path(directory), collection_name="doctor_tool_demo",
        )
        store.index_documents(bundled_documents())
        diagnosis, research, modification, evaluation = _offline_clients()
        initial = DoctorState(
            optimization_objective=OptimizationObjective(metric_name="validation_accuracy", direction="maximize"),
            evaluation_metrics=StandardMetrics(training_accuracy=0.97, validation_accuracy=0.71),
        )
        result = invoke_integrated_graph(
            initial, research_retriever=DiagnosisRetriever(store, top_k=1),
            research_tool_calling=True,
            diagnosis_client_factory=diagnosis, research_client_factory=research,
            modification_client_factory=modification, evaluation_client_factory=evaluation,
        )
    print("Mode: offline mocked Gemini responses with real Chroma execution and fake vectors")
    print("Diagnosis findings:", len(result.diagnosis_findings))
    trace_ok = _print_trace(result)
    print("Validated ResearchEvidence:", len(result.research_evidence))
    print("Modification proposals:", len(result.proposed_modifications))
    print("Completed experiments:", len(result.experiment_history))
    print("Evaluation model calls:", evaluation.call_count)
    print("No model was modified or trained; no Gemini request was made.")
    if result.errors or not trace_ok or not result.research_evidence or not result.proposed_modifications:
        print("Offline tool-calling demo failed.")
        return 2
    print("Offline tool-calling demo succeeded.")
    return 0


def run_live() -> int:
    """Use only an existing local model and Chroma collection; no indexing here."""
    print("Live mode: at most two Research model invocations (tool request, then structured report).")
    print("SDK transport retries, if configured, are separate from this invocation limit.")
    try:
        if not (DEFAULT_STORE / "chroma.sqlite3").is_file():
            raise RAGStoreError("Existing local Chroma index is required for live mode")
        client = chromadb.PersistentClient(path=str(DEFAULT_STORE))
        try:
            client.get_collection("doctor_research_demo")
        except chromadb.errors.NotFoundError:
            raise RAGStoreError("The Task 10 real-local demo collection is missing") from None
        embeddings = LocalSentenceTransformerEmbeddings()
        store = ResearchVectorStore(
            embeddings, model_id=DEFAULT_EMBEDDING_MODEL, dimension=embeddings.dimension,
            persist_directory=DEFAULT_STORE, collection_name="doctor_research_demo",
        )
        if not store.count():
            raise RAGStoreError("The local research index is empty")
        state = DoctorState(diagnosis_findings=[DiagnosisFinding(
            issue="Possible overfitting",
            evidence="A synthetic example has a supplied training-validation accuracy gap.",
            certainty="suspected",
        )])
        result = invoke_research_graph(
            state, tool_calling=True, tool_retriever=DiagnosisRetriever(store, top_k=1),
        )
    except Exception:
        print("Live tool-calling setup failed. Check the cached embedding model and existing Task 10 index.")
        return 2
    print("Mode: opt-in live Gemini Research with synthetic diagnosis and existing Chroma index")
    trace_ok = _print_trace(result)
    print("Validated ResearchEvidence:", len(result.research_evidence))
    for error in result.errors:
        print("Error:", error)
    if not trace_ok or result.errors or not result.research_evidence:
        print("Live tool-calling demonstration did not produce validated evidence.")
        return 2
    print("Live tool-calling demonstration succeeded. No model was trained or modified.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Opt in to real Gemini Research calls.")
    args = parser.parse_args(argv)
    return run_live() if args.live else run_offline()


if __name__ == "__main__":
    raise SystemExit(main())
