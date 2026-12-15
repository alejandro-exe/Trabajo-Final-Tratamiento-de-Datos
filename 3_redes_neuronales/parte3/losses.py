"""Pérdida multiclase y pesos calculados exclusivamente con train."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

ClassWeighting = Literal["none", "balanced"]
BALANCED_FORMULA = "n_samples / (n_classes * class_count)"


@dataclass(frozen=True)
class LossConfig:
    """Decisiones reproducibles de la pérdida de etiqueta única."""

    class_weighting: ClassWeighting = "none"

    def __post_init__(self) -> None:
        if self.class_weighting not in {"none", "balanced"}:
            raise ValueError(f"Ponderación no soportada: {self.class_weighting}")


@dataclass(frozen=True)
class ClassWeightInfo:
    """Soporte y pesos en el mismo orden que las salidas de la MLP."""

    strategy: ClassWeighting
    counts: tuple[int, ...]
    weights: tuple[float, ...] | None
    formula: str | None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def count_train_classes(
    train_labels: NDArray[np.int64],
    num_classes: int,
) -> NDArray[np.int64]:
    """Cuenta etiquetas después de validar rango y forma."""
    if num_classes < 2:
        raise ValueError("num_classes debe ser al menos 2")
    if train_labels.ndim != 1 or len(train_labels) == 0:
        raise ValueError("train_labels debe ser un vector no vacío")
    if not np.issubdtype(train_labels.dtype, np.integer):
        raise ValueError("train_labels debe contener índices enteros")
    if np.any(train_labels < 0) or np.any(train_labels >= num_classes):
        raise ValueError("Hay etiquetas de train fuera del rango de clases")
    return np.bincount(train_labels, minlength=num_classes).astype(np.int64)


def compute_balanced_class_weights(
    train_labels: NDArray[np.int64],
    num_classes: int,
) -> tuple[NDArray[np.float32], NDArray[np.int64]]:
    """Calcula la fórmula balanceada de Scikit-learn usando solo train."""
    counts = count_train_classes(train_labels, num_classes)
    missing = np.flatnonzero(counts == 0).tolist()
    if missing:
        raise ValueError(f"No se pueden ponderar clases sin ejemplos en train: {missing}")

    weights = len(train_labels) / (num_classes * counts.astype(np.float64))
    return weights.astype(np.float32), counts


def build_classification_loss(
    train_labels: NDArray[np.int64],
    num_classes: int,
    config: LossConfig,
    device: torch.device,
) -> tuple[nn.CrossEntropyLoss, ClassWeightInfo]:
    """Construye CrossEntropyLoss y devuelve la información que debe exportarse."""
    counts = count_train_classes(train_labels, num_classes)
    if config.class_weighting == "none":
        info = ClassWeightInfo(
            strategy="none",
            counts=tuple(int(value) for value in counts),
            weights=None,
            formula=None,
        )
        return nn.CrossEntropyLoss().to(device), info

    weights, counts = compute_balanced_class_weights(train_labels, num_classes)
    weight_tensor = torch.from_numpy(weights).to(device)
    info = ClassWeightInfo(
        strategy="balanced",
        counts=tuple(int(value) for value in counts),
        weights=tuple(float(value) for value in weights),
        formula=BALANCED_FORMULA,
    )
    return nn.CrossEntropyLoss(weight=weight_tensor).to(device), info
