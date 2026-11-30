"""Compare both bundled corpora using identical local embeddings and labels."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from uuid import uuid4

from neural_network_doctor.rag.documents import bundled_documents, expanded_documents
from neural_network_doctor.rag.embeddings import DEFAULT_EMBEDDING_MODEL, LocalSentenceTransformerEmbeddings
from neural_network_doctor.rag.store import ResearchVectorStore

# Explicit passage-text concepts, independent of document IDs or corpus size.
# A passage counts if it includes at least one relevant phrase for the scenario.
SCENARIOS = (
    ("very low learning rate slow convergence", ("learning rate",)),
    ("learning rate too high unstable loss diverges", ("learning rate", "oscillat", "unstable")),
    ("training accuracy high validation loss increases overfitting", ("overfitting", "validation gap", "generalization")),
    ("low training and validation accuracy underfitting", ("underfitting", "insufficient capacity", "poor training fit")),
    ("dropout reduced training and validation accuracy", ("dropout", "excessive regularization")),
    ("insufficient hidden layer capacity training loss plateaus", ("capacity", "hidden width", "hidden-layer width")),
    ("imbalanced classes misleading aggregate accuracy", ("imbalan", "class frequenc")),
    ("loss oscillates and training is unstable", ("oscillat", "unstable", "learning rate")),
    ("failed candidate perform worse keep best model", ("worse", "unsuccessful", "failed candidate")),
    ("successful learning rate change followed by dropout", ("learning rate", "dropout", "combined")),
    ("healthy training and validation improving no intervention", ("unnecessary", "no intervention", "improv")),
    ("feature scaling training validation leakage", ("scaling", "leak", "preprocessing")),
    ("reproducible split seed compare baseline candidate", ("seed", "reproduc", "same dataset")),
    ("separate test dataset validation model selection", ("test set", "test data", "validation split")),
    ("early stopping patience noisy validation", ("early stopping", "earlystopping", "patience")),
)


def evaluate(store: ResearchVectorStore) -> list[dict]:
    results = []
    for query, concepts in SCENARIOS:
        sources = store.search(query, top_k=4, max_distance=1.4)
        relevant = [source for source in sources if any(phrase in (source.title + " " + source.excerpt).casefold() for phrase in concepts)]
        results.append({"query": query, "concepts": concepts, "source_ids": [source.source_id for source in sources],
                        "relevant_ids": [source.source_id for source in relevant], "hit": bool(relevant)})
    return results


def main() -> None:
    embeddings = LocalSentenceTransformerEmbeddings()
    with tempfile.TemporaryDirectory(prefix="doctor-retrieval-comparison-") as directory:
        results = {}
        for name, documents in (("original", bundled_documents()), ("expanded", expanded_documents())):
            store = ResearchVectorStore(embeddings, model_id=DEFAULT_EMBEDDING_MODEL,
                                        dimension=embeddings.dimension, persist_directory=Path(directory),
                                        collection_name=f"comparison_{name}")
            count = store.index_documents(documents)
            cases = evaluate(store)
            results[name] = {"documents": len(documents), "chunks": count,
                             "hits_at_4": sum(case["hit"] for case in cases), "cases": cases}
            print(f"{name}: {results[name]['hits_at_4']}/{len(cases)} scenarios with a relevant phrase at 4")
    output = Path("artifacts/retrieval_evaluations")
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"comparison-{uuid4().hex[:12]}.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump({"embedding": DEFAULT_EMBEDDING_MODEL, "top_k": 4, "max_distance": 1.4,
                   "limitations": "Phrase-labelled relevance is approximate and does not establish quality or model performance.",
                   "corpora": results}, handle, indent=2)
    print(f"Saved labelled results: {path}")


if __name__ == "__main__":
    main()
