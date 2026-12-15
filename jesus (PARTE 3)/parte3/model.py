"""MLP configurable para clasificación sobre representaciones densas."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

from torch import Tensor, nn

from .data import RouteAData

ActivationName = Literal["relu", "gelu", "leaky_relu", "silu", "sigmoid"]


@dataclass(frozen=True)
class MLPConfig:
    """Arquitectura completa necesaria para reconstruir una MLP."""

    input_dim: int
    num_classes: int
    hidden_dims: tuple[int, ...] = (128,)
    activation: ActivationName = "relu"
    dropout: float = 0.3

    def __post_init__(self) -> None:
        if self.input_dim <= 0:
            raise ValueError("input_dim debe ser positiva")
        if self.num_classes < 2:
            raise ValueError("num_classes debe ser al menos 2")
        if len(self.hidden_dims) not in (1, 2):
            raise ValueError("hidden_dims debe contener una o dos capas")
        if any(dimension <= 0 for dimension in self.hidden_dims):
            raise ValueError("Todas las capas ocultas deben tener tamaño positivo")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout debe estar en el intervalo [0, 1)")
        if self.activation not in {"relu", "gelu", "leaky_relu", "silu", "sigmoid"}:
            raise ValueError(f"Activación no soportada: {self.activation}")

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class MLPClassifier(nn.Module):
    """Red densa que devuelve un logit por clase, sin aplicar softmax."""

    def __init__(self, config: MLPConfig) -> None:
        super().__init__()
        self.config = config

        layers: list[nn.Module] = []
        previous_dim = config.input_dim
        for hidden_dim in config.hidden_dims:
            layers.append(nn.Linear(previous_dim, hidden_dim))
            layers.append(_make_activation(config.activation))
            if config.dropout > 0:
                layers.append(nn.Dropout(config.dropout))
            previous_dim = hidden_dim
        layers.append(nn.Linear(previous_dim, config.num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, features: Tensor) -> Tensor:
        if features.ndim != 2:
            raise ValueError(
                "La MLP espera un batch bidimensional "
                f"[batch, features], recibido={tuple(features.shape)}"
            )
        if features.shape[1] != self.config.input_dim:
            raise ValueError(
                f"Dimensión de entrada esperada={self.config.input_dim}, "
                f"recibida={features.shape[1]}"
            )
        return self.network(features)

    @property
    def num_parameters(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())


def _make_activation(name: ActivationName) -> nn.Module:
    activations: dict[ActivationName, type[nn.Module]] = {
        "relu": nn.ReLU,
        "gelu": nn.GELU,
        "leaky_relu": nn.LeakyReLU,
        "silu": nn.SiLU,
        "sigmoid": nn.Sigmoid,
    }
    return activations[name]()


def build_route_a_mlp(
    data: RouteAData,
    hidden_dims: tuple[int, ...] = (128,),
    activation: ActivationName = "relu",
    dropout: float = 0.3,
) -> MLPClassifier:
    """Infiere entrada y salida desde los datos validados de la ruta A."""
    config = MLPConfig(
        input_dim=data.input_dim,
        num_classes=len(data.classes.classes),
        hidden_dims=hidden_dims,
        activation=activation,
        dropout=dropout,
    )
    return MLPClassifier(config)
