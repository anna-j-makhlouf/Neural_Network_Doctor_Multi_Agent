"""Validated local troubleshooting summaries and deterministic paragraph chunks."""

from __future__ import annotations

import re
import json
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse
from pydantic import BaseModel, ConfigDict, Field, field_validator

from neural_network_doctor.agents.research import ResearchSource


_ID = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,49}\Z")


class KnowledgeDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    document_id: str
    title: str = Field(min_length=1, max_length=180)
    source_reference: str = Field(min_length=1, max_length=500)
    source_title: str | None = Field(default=None, max_length=180)
    topic: str = Field(min_length=1, max_length=80)
    text: str = Field(min_length=1, max_length=12_000)
    source_type: Literal[
        "original_summary_of_official_documentation", "original_synthesis", "local_demonstration"
    ] = "original_summary_of_official_documentation"

    @field_validator("document_id")
    @classmethod
    def check_id(cls, value: str) -> str:
        if not _ID.fullmatch(value):
            raise ValueError("document_id must be a short letter-led identifier")
        return value

    @field_validator("title", "source_reference", "topic", "text")
    @classmethod
    def check_text(cls, value: str) -> str:
        if not value.strip() or value != value.strip():
            raise ValueError("document fields must be nonempty without outer whitespace")
        return value

    @field_validator("source_reference")
    @classmethod
    def check_reference(cls, value: str) -> str:
        parsed = urlparse(value)
        if not (parsed.scheme == "https" and parsed.netloc) and not (
            parsed.scheme == "local" and parsed.netloc
        ):
            raise ValueError("source_reference must be an HTTPS URL or explicit local reference")
        return value


class KnowledgeChunk(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    chunk_id: str
    document_id: str
    title: str
    source_reference: str
    topic: str
    source_type: str
    text: str

    def as_research_source(self) -> ResearchSource:
        return ResearchSource(
            source_id=self.chunk_id, title=self.title,
            source_reference=self.source_reference, excerpt=self.text,
        )


def chunk_document(
    document: KnowledgeDocument, *, chunk_size: int = 900, overlap: int = 180,
) -> tuple[KnowledgeChunk, ...]:
    """Keep paragraphs intact; reject one that cannot fit instead of truncating."""
    if not 100 <= chunk_size <= 1800 or not 0 <= overlap < chunk_size:
        raise ValueError("chunk_size must be 100–1800 and overlap smaller than chunk_size")
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", document.text)]
    if any(not part for part in paragraphs):
        raise ValueError("Knowledge document contains an empty paragraph")
    if any(len(part) > chunk_size for part in paragraphs):
        raise ValueError("Knowledge paragraph exceeds chunk_size; split it explicitly")
    chunks: list[str] = []
    current: list[str] = []
    for paragraph in paragraphs:
        candidate = "\n\n".join([*current, paragraph])
        if len(candidate) <= chunk_size:
            current.append(paragraph)
            continue
        chunks.append("\n\n".join(current))
        last = current[-1]
        current = [last, paragraph] if len(last) <= overlap and len(last) + len(paragraph) + 2 <= chunk_size else [paragraph]
    if current:
        chunks.append("\n\n".join(current))
    return tuple(KnowledgeChunk(
        chunk_id=f"{document.document_id}_c{index}",
        document_id=document.document_id, title=document.title,
        source_reference=document.source_reference, topic=document.topic,
        source_type=document.source_type, text=text,
    ) for index, text in enumerate(chunks))


def bundled_documents() -> tuple[KnowledgeDocument, ...]:
    """Original local summaries of linked official Keras pages, not quotations."""
    rows = (
        ("keras_dropout", "Dropout (local summary of Keras documentation)", "dropout",
         "https://keras.io/api/layers/regularization_layers/dropout/",
         "Dropout randomly sets some input units to zero during training and does not drop them during inference. Keras describes it as a technique that can help prevent overfitting. Whether a particular dropout setting helps this model must be checked against comparable validation measurements."),
        ("keras_l2", "Layer weight regularizers (local summary of Keras documentation)", "l2",
         "https://keras.io/api/layers/regularizers/",
         "An L2 regularizer adds a penalty based on squared weights to the optimized loss. Keras layers such as Dense can apply it to their kernels. The regularization factor is a configuration choice; any effect on this model requires a controlled validation comparison."),
        ("keras_learning_rate", "Optimizers (local summary of Keras documentation)", "learning_rate",
         "https://keras.io/api/optimizers/",
         "Keras optimizers accept a learning rate, and schedules can change it over optimizer steps. Adjusting the learning rate is a possible experiment when optimization appears unstable. A different rate does not establish an improvement without measured validation results."),
        ("keras_dense_width", "Dense layer (local summary of Keras documentation)", "layer_width",
         "https://keras.io/api/layers/core_layers/dense/",
         "The units setting of a Dense layer determines the output feature dimension. Changing hidden-layer width changes model capacity and parameter count. Whether a narrower or wider layer helps a particular classifier is an experimental question requiring comparable validation results."),
        ("keras_early_stopping", "EarlyStopping (local summary of Keras documentation)", "early_stopping",
         "https://keras.io/api/callbacks/early_stopping/",
         "Keras EarlyStopping stops training when a monitored metric has stopped improving, subject to its patience and minimum-change settings. It can optionally restore weights from the best monitored epoch. A validation metric must be available to monitor, and model-specific benefit is not guaranteed."),
    )
    return tuple(KnowledgeDocument(
        document_id=identifier, title=title, topic=topic,
        source_reference=reference, text=summary,
    ) for identifier, title, topic, reference, summary in rows)


def expanded_documents() -> tuple[KnowledgeDocument, ...]:
    """Load the original sources and separately maintained troubleshooting notes."""
    directory = Path(__file__).with_name("knowledge_base")
    documents = list(bundled_documents())
    source_titles = {
        "https://www.tensorflow.org/tutorials/keras/overfit_and_underfit": "TensorFlow: Overfit and underfit",
        "https://keras.io/api/optimizers/": "Keras: Optimizers",
        "https://keras.io/api/optimizers/adamw/": "Keras: AdamW",
        "https://keras.io/api/optimizers/rmsprop/": "Keras: RMSprop",
        "https://keras.io/api/optimizers/adam/": "Keras: Adam",
        "https://keras.io/api/layers/core_layers/dense/": "Keras: Dense layer",
        "https://keras.io/api/layers/initializers/": "Keras: Layer weight initializers",
        "https://scikit-learn.org/stable/common_pitfalls.html": "scikit-learn: Common pitfalls and recommended practices",
        "https://www.tensorflow.org/tutorials/structured_data/imbalanced_data": "TensorFlow: Classification on imbalanced data",
        "https://developers.google.com/machine-learning/crash-course/overfitting/data-characteristics": "Google: Datasets: Data characteristics",
    }
    for path in sorted(directory.glob("*.json")):
        rows = json.loads(path.read_text(encoding="utf-8"))
        for row in rows:
            documents.append(KnowledgeDocument.model_validate({
                **row, "source_type": "original_synthesis",
                "source_title": row.get("source_title", source_titles.get(row["source_reference"])),
            }))
    identifiers = [document.document_id for document in documents]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Knowledge document IDs must be unique")
    return tuple(documents)
