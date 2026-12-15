"""Constructor de la MLP compartida para embeddings MiniLM de la Ruta B."""

from __future__ import annotations

from .data_b import RouteBData
from .model import ActivationName, MLPClassifier, MLPConfig


def build_route_b_mlp(
    data: RouteBData,
    hidden_dims: tuple[int, ...] = (128,),
    activation: ActivationName = "sigmoid",
    dropout: float = 0.3,
) -> MLPClassifier:
    """Infiere entrada y salida desde los datos validados de la Ruta B."""
    config = MLPConfig(
        input_dim=data.input_dim,
        num_classes=len(data.classes.classes),
        hidden_dims=hidden_dims,
        activation=activation,
        dropout=dropout,
    )
    return MLPClassifier(config)
