"""Index and retrieve local troubleshooting summaries without Gemini calls."""

from __future__ import annotations

import argparse
import json
import math
import re
import tempfile
from pathlib import Path

from langchain_core.embeddings import Embeddings

from neural_network_doctor.agents.research import research_messages, validate_sources
from neural_network_doctor.graph.state import DiagnosisFinding, DoctorState
from neural_network_doctor.rag.documents import bundled_documents, expanded_documents
from neural_network_doctor.rag.embeddings import (
    DEFAULT_EMBEDDING_MODEL, EmbeddingSetupError, LocalSentenceTransformerEmbeddings,
)
from neural_network_doctor.rag.retrieval import DiagnosisRetriever
from neural_network_doctor.rag.store import DEFAULT_STORE, RAGStoreError, ResearchVectorStore


class DemoFakeEmbeddings(Embeddings):
    """Deterministic test vectors; not a semantic embedding model."""

    _TERMS = ("overfitting", "dropout", "regularizer", "learning rate", "dense", "early stopping", "earlystopping")

    def embed_query(self, text: str) -> list[float]:
        lowered = re.sub(r"\s+", " ", text.lower())
        values = [float(lowered.count(term)) for term in self._TERMS]
        magnitude = math.sqrt(sum(value * value for value in values))
        return ([value / magnitude for value in values] + [0.0]) if magnitude else ([0.0] * len(values) + [1.0])

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]


def run_demo(directory: Path, *, real_local: bool, expanded: bool = False) -> int:
    try:
        embeddings = (
            LocalSentenceTransformerEmbeddings() if real_local else DemoFakeEmbeddings()
        )
        model_id = DEFAULT_EMBEDDING_MODEL if real_local else "offline-demo-fake-v1"
        dimension = embeddings.dimension if real_local else len(DemoFakeEmbeddings._TERMS) + 1
        store = ResearchVectorStore(
            embeddings, model_id=model_id, dimension=dimension,
            persist_directory=directory, collection_name="doctor_research_expanded" if expanded else "doctor_research_demo",
        )
        count = store.index_documents(expanded_documents() if expanded else bundled_documents(), synchronize=expanded)
        state = DoctorState(diagnosis_findings=[DiagnosisFinding(
            issue="Possible overfitting", evidence="Supplied training and validation metrics show a gap.",
            certainty="suspected",
        )], diagnosis_summary="Generalization gap is suspected.")
        sources = validate_sources(DiagnosisRetriever(store)(state))
        research_input = research_messages(state, sources)
        source_count = len(json.loads(research_input[1].content)["sources"])
    except (EmbeddingSetupError, RAGStoreError, ValueError) as error:
        print(f"RAG demo failed: {error}")
        return 2
    print("Mode:", "real local semantic embeddings" if real_local else "deterministic fake embeddings")
    print("The bundled passages are original local summaries of linked Keras documentation.")
    print("Indexed chunks:", count, "Persistent directory:", directory)
    for source in sources:
        print(f"- {source.source_id}: {source.title}")
        print(f"  Reference: {source.source_reference}")
        preview = source.excerpt[:180] + ("..." if len(source.excerpt) > 180 else "")
        print(f"  Excerpt preview: {preview}")
    print("Existing Research Agent input prepared with", source_count, "retrieved source(s).")
    print("No Gemini call, model training, or model modification occurred.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-local", action="store_true", help="Use a pre-downloaded local SentenceTransformer model.")
    parser.add_argument("--expanded", action="store_true", help="Build the separate expanded corpus collection.")
    args = parser.parse_args(argv)
    if args.real_local:
        return run_demo(DEFAULT_STORE, real_local=True, expanded=args.expanded)
    with tempfile.TemporaryDirectory(prefix="doctor-rag-demo-") as directory:
        return run_demo(Path(directory), real_local=False, expanded=args.expanded)


if __name__ == "__main__":
    raise SystemExit(main())
