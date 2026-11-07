"""Declared model support checks without loading or modifying a model."""

import pytest
from pydantic import ValidationError

from neural_network_doctor.graph.state import ModificationProposal
from neural_network_doctor.utils.capabilities import ModelCapabilities, validate_supported_modification


def proposal(kind: str) -> ModificationProposal:
    return ModificationProposal(kind=kind, rationale="Controlled test")


def supported(**changes: object) -> ModelCapabilities:
    values = dict(framework="tensorflow_keras", family="sequential", is_classification=True, input_count=1,
                  output_count=1, dense_only=True)
    values.update(changes)
    return ModelCapabilities(**values)


@pytest.mark.parametrize("kind", ["learning_rate", "early_stopping", "dropout", "l2", "layer_width"])
def test_dense_sequential_classification_supports_declared_changes(kind: str) -> None:
    validate_supported_modification(supported(), proposal(kind))


@pytest.mark.parametrize("changes", [
    {"family": "subclassed"}, {"family": "other"}, {"is_classification": False},
    {"has_custom_layers": True}, {"input_count": 2}, {"output_count": 2},
])
def test_unsupported_model_families_are_rejected(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        validate_supported_modification(supported(**changes), proposal("learning_rate"))


def test_architecture_change_requires_dense_sequential_model() -> None:
    validate_supported_modification(supported(family="functional"), proposal("learning_rate"))
    with pytest.raises(ValueError, match="dense Sequential"):
        validate_supported_modification(supported(family="functional"), proposal("dropout"))
    with pytest.raises(ValueError, match="dense Sequential"):
        validate_supported_modification(supported(dense_only=False), proposal("layer_width"))


def test_non_keras_framework_is_rejected() -> None:
    with pytest.raises(ValidationError, match="framework"):
        supported(framework="pytorch")
