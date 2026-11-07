"""Declared first-version model boundaries; no model loading or inspection."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, StrictBool, StrictInt, Field

from neural_network_doctor.graph.state import ModificationProposal


class ModelCapabilities(BaseModel):
    """Facts supplied by a future trusted inspection tool."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    framework: Literal["tensorflow_keras"]
    family: Literal["sequential", "functional", "subclassed", "other"]
    is_classification: StrictBool
    has_custom_layers: StrictBool = False
    input_count: StrictInt = Field(ge=1)
    output_count: StrictInt = Field(ge=1)
    dense_only: StrictBool = False


def validate_supported_modification(
    capabilities: ModelCapabilities, proposal: ModificationProposal
) -> None:
    """Reject model/modification combinations outside the declared initial scope."""
    if capabilities.family not in {"sequential", "functional"}:
        raise ValueError("Only Sequential or simple Functional Keras models are supported")
    if not capabilities.is_classification:
        raise ValueError("Only classification models are supported")
    if capabilities.has_custom_layers or capabilities.input_count != 1 or capabilities.output_count != 1:
        raise ValueError("Custom layers and multiple inputs or outputs are unsupported")
    if proposal.kind in {"dropout", "l2", "layer_width"} and (
        capabilities.family != "sequential" or not capabilities.dense_only
    ):
        raise ValueError("Architecture changes require a dense Sequential model")
