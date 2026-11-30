"""Evaluate a small, explicit set of local retrieval scenarios without Gemini."""
from neural_network_doctor.rag.embeddings import DEFAULT_EMBEDDING_MODEL, LocalSentenceTransformerEmbeddings
from neural_network_doctor.rag.store import ResearchVectorStore

SCENARIOS = (
    ("very low learning rate slow convergence", {"kb_low_learning_rate", "kb_learning_rate_sensitivity", "keras_learning_rate"}),
    ("learning rate too high unstable loss diverges", {"kb_high_learning_rate", "kb_unstable_curves"}),
    ("training accuracy high validation loss increases overfitting", {"kb_overfitting", "kb_dropout_generalization", "keras_dropout"}),
    ("low training and validation accuracy underfitting", {"kb_underfitting", "kb_insufficient_capacity"}),
    ("dropout reduced training and validation accuracy", {"kb_excess_dropout", "kb_dropout_l2_interaction"}),
    ("insufficient hidden layer capacity training loss plateaus", {"kb_insufficient_capacity", "kb_dense_width"}),
    ("imbalanced classes misleading aggregate accuracy", {"kb_class_imbalance", "kb_chance_performance"}),
    ("loss oscillates and training is unstable", {"kb_unstable_curves", "kb_high_learning_rate"}),
    ("failed candidate perform worse keep best model", {"kb_failed_candidate", "kb_preserve_best"}),
    ("successful learning rate change followed by dropout", {"kb_combined_changes", "kb_preserve_best"}),
    ("healthy training and validation improving no intervention", {"kb_healthy_training"}),
    ("feature scaling training validation leakage", {"kb_normalization", "kb_data_leakage"}),
    ("reproducible split seed compare baseline candidate", {"kb_reproducibility", "kb_controlled_comparison"}),
    ("separate test dataset validation model selection", {"kb_test_set", "kb_validation_overfitting"}),
    ("early stopping patience noisy validation", {"kb_early_stopping", "keras_early_stopping"}),
)


def main() -> None:
    embeddings = LocalSentenceTransformerEmbeddings()
    store = ResearchVectorStore(embeddings, model_id=DEFAULT_EMBEDDING_MODEL,
                                dimension=embeddings.dimension, collection_name="doctor_research_expanded")
    if not store.count():
        raise SystemExit("Index is empty; run scripts/demo_rag.py --real-local --expanded first.")
    hits = 0
    for query, expected in SCENARIOS:
        sources = store.search(query)
        ids = [source.source_id.removesuffix("_c0") for source in sources]
        hit = bool(expected.intersection(ids))
        hits += hit
        print(f"{'HIT' if hit else 'MISS'} {query}: {', '.join(ids)}")
    print(f"Scenario hit rate at 4: {hits}/{len(SCENARIOS)}")
    print("One explicitly labelled relevant passage is sufficient for a hit; this is not a general relevance benchmark.")


if __name__ == "__main__":
    main()
