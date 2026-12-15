"""Evaluación común de clasificadores con logits multiclase."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol, cast

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.metrics import accuracy_score, f1_score
from torch import Tensor, nn
from torch.utils.data import DataLoader

from .loaders import Batch, move_batch_to_device


class LogitClassifier(Protocol):
    """Interfaz mínima necesaria para evaluar un clasificador."""

    def eval(self) -> nn.Module: ...

    def __call__(self, features: Tensor) -> Tensor: ...


@dataclass(frozen=True)
class EvaluationResult:
    """Salidas completas de una evaluación, aún en el orden del DataLoader."""

    loss: float
    accuracy: float
    macro_f1: float
    labels: NDArray[np.int64]
    predictions: NDArray[np.int64]
    logits: NDArray[np.float32]
    row_indices: NDArray[np.int64]

    def __post_init__(self) -> None:
        size = len(self.labels)
        if size == 0:
            raise ValueError("La evaluación no puede estar vacía")
        if self.labels.ndim != 1 or self.predictions.shape != (size,):
            raise ValueError("Etiquetas y predicciones deben ser vectores alineados")
        if self.row_indices.shape != (size,):
            raise ValueError("Los índices de fila deben estar alineados")
        if self.logits.ndim != 2 or self.logits.shape[0] != size:
            raise ValueError("Los logits deben tener forma [ejemplos, clases]")
        if self.logits.shape[1] < 2:
            raise ValueError("La evaluación requiere al menos dos clases")
        if len(np.unique(self.row_indices)) != size:
            raise ValueError("Los índices de fila de la evaluación están duplicados")
        if not np.isfinite(self.logits).all():
            raise ValueError("Los logits contienen NaN o infinitos")
        if not all(math.isfinite(value) for value in (self.loss, self.accuracy, self.macro_f1)):
            raise ValueError("La pérdida y las métricas deben ser finitas")
        if self.loss < 0:
            raise ValueError("La pérdida no puede ser negativa")
        if not 0.0 <= self.accuracy <= 1.0 or not 0.0 <= self.macro_f1 <= 1.0:
            raise ValueError("Accuracy y macro-F1 deben estar en [0, 1]")

    @property
    def num_examples(self) -> int:
        return len(self.labels)

    @property
    def num_classes(self) -> int:
        return self.logits.shape[1]

    def probabilities(self) -> NDArray[np.float32]:
        """Calcula softmax estable sin modificar los logits exportables."""
        shifted = self.logits.astype(np.float64) - self.logits.max(axis=1, keepdims=True)
        exponentials = np.exp(shifted)
        probabilities = exponentials / exponentials.sum(axis=1, keepdims=True)
        return probabilities.astype(np.float32)


def cross_entropy_batch_denominator(
    loss_function: nn.CrossEntropyLoss,
    labels: Tensor,
) -> float:
    """Devuelve el denominador usado por la media de CrossEntropyLoss."""
    valid_labels = labels != loss_function.ignore_index
    if loss_function.weight is None:
        denominator = float(valid_labels.sum().item())
    else:
        denominator = float(loss_function.weight[labels[valid_labels]].sum().item())
    if denominator <= 0:
        raise ValueError("El batch no contiene etiquetas válidas para la pérdida")
    return denominator


def build_evaluation_result(
    loss: float,
    labels: NDArray[np.int64],
    logits: NDArray[np.float32],
    row_indices: NDArray[np.int64],
) -> EvaluationResult:
    """Construye métricas comunes desde salidas ya agregadas."""
    predictions = logits.argmax(axis=1).astype(np.int64)
    class_indices = np.arange(logits.shape[1])
    return EvaluationResult(
        loss=loss,
        accuracy=float(accuracy_score(labels, predictions)),
        macro_f1=float(
            f1_score(
                labels,
                predictions,
                labels=class_indices,
                average="macro",
                zero_division=cast(Any, 0),
            )
        ),
        labels=labels,
        predictions=predictions,
        logits=logits,
        row_indices=row_indices,
    )


def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader[Batch],
    loss_function: nn.CrossEntropyLoss,
    device: torch.device,
) -> EvaluationResult:
    """Evalúa en modo inference y devuelve resultados trazables por fila."""
    if loss_function.reduction != "mean":
        raise ValueError("El evaluador requiere CrossEntropyLoss con reduction='mean'")

    model.eval()
    total_loss_numerator = 0.0
    total_loss_denominator = 0.0
    total_examples = 0
    labels_parts: list[NDArray[np.int64]] = []

    logits_parts: list[NDArray[np.float32]] = []
    row_index_parts: list[NDArray[np.int64]] = []

    with torch.inference_mode():
        for original_batch in loader:
            batch = move_batch_to_device(original_batch, device)
            logits = model(batch["features"])
            labels = batch["labels"]
            if logits.ndim != 2 or logits.shape[0] != len(labels):
                raise ValueError("El modelo devolvió logits con una forma incompatible")

            loss = loss_function(logits, labels)
            if loss.ndim != 0:
                raise ValueError("La función de pérdida debe devolver un escalar")

            batch_denominator = cross_entropy_batch_denominator(
                loss_function,
                labels,
            )

            batch_size = len(labels)
            total_loss_numerator += float(loss.item()) * batch_denominator
            total_loss_denominator += batch_denominator
            total_examples += batch_size
            labels_parts.append(labels.cpu().numpy().astype(np.int64, copy=False))

            logits_parts.append(logits.cpu().numpy().astype(np.float32, copy=False))
            row_index_parts.append(
                batch["row_indices"].cpu().numpy().astype(np.int64, copy=False)
            )

    if total_examples == 0:
        raise ValueError("El DataLoader de evaluación está vacío")

    labels_array = np.concatenate(labels_parts)
    logits_array = np.concatenate(logits_parts)
    row_indices_array = np.concatenate(row_index_parts)

    return build_evaluation_result(
        loss=total_loss_numerator / total_loss_denominator,
        labels=labels_array,
        logits=logits_array,
        row_indices=row_indices_array,
    )
