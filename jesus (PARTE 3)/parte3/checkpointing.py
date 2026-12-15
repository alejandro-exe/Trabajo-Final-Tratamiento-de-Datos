"""Parada temprana y checkpoints atómicos para los clasificadores."""

from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from torch import nn
from torch.optim import Optimizer

from .model import ActivationName, MLPClassifier, MLPConfig


@dataclass(frozen=True)
class EarlyStoppingDecision:
    """Resultado observable después de registrar una época de validation."""

    improved: bool
    should_stop: bool
    best_score: float
    best_epoch: int
    bad_epochs: int


class EarlyStopping:
    """Selecciona mejoras de macro-F1 y cuenta épocas sin mejora suficiente."""

    def __init__(self, patience: int, min_delta: float = 0.0) -> None:
        if patience < 1:
            raise ValueError("patience debe ser al menos 1")
        if not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("min_delta debe ser finito y no negativo")
        self.patience = patience
        self.min_delta = min_delta
        self.best_score: float | None = None
        self.best_epoch: int | None = None
        self.bad_epochs = 0
        self._last_epoch = 0

    def update(self, score: float, epoch: int) -> EarlyStoppingDecision:
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError("macro-F1 debe ser finito y estar en [0, 1]")
        if epoch <= self._last_epoch:
            raise ValueError("Las épocas deben registrarse en orden estrictamente creciente")
        self._last_epoch = epoch

        improved = self.best_score is None or score > self.best_score + self.min_delta
        if improved:
            self.best_score = score
            self.best_epoch = epoch
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1

        assert self.best_score is not None
        assert self.best_epoch is not None
        return EarlyStoppingDecision(
            improved=improved,
            should_stop=self.bad_epochs >= self.patience,
            best_score=self.best_score,
            best_epoch=self.best_epoch,
            bad_epochs=self.bad_epochs,
        )


@dataclass(frozen=True)
class CheckpointMetadata:
    """Metadatos restaurados junto a los estados de PyTorch."""

    epoch: int
    validation_macro_f1: float
    classes: tuple[str, ...]
    config: dict[str, Any]


@dataclass(frozen=True)
class LoadedRouteAModel:
    """MLP de Ruta A reconstruida junto con los metadatos del checkpoint."""

    model: MLPClassifier
    metadata: CheckpointMetadata


def save_checkpoint_atomic(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer,
    epoch: int,
    validation_macro_f1: float,
    classes: tuple[str, ...],
    config: Mapping[str, Any],
) -> None:
    """Guarda un checkpoint completo y lo publica con reemplazo atómico."""
    if epoch < 1:
        raise ValueError("epoch debe empezar en 1")
    if not math.isfinite(validation_macro_f1) or not 0.0 <= validation_macro_f1 <= 1.0:
        raise ValueError("validation_macro_f1 debe ser finito y estar en [0, 1]")
    if len(classes) < 2 or len(classes) != len(set(classes)):
        raise ValueError("classes debe contener al menos dos códigos únicos")

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "epoch": epoch,
        "validation_macro_f1": validation_macro_f1,
        "classes": list(classes),
        "config": dict(config),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }

    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        torch.save(payload, temporary_path)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def restore_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    *,
    map_location: str | torch.device = "cpu",
    expected_classes: tuple[str, ...] | None = None,
) -> CheckpointMetadata:
    """Restaura estados y verifica el orden de clases antes de inferencia."""
    payload = _load_checkpoint_payload(path, map_location=map_location)
    classes = tuple(str(code) for code in payload["classes"])
    if expected_classes is not None and classes != expected_classes:
        raise ValueError("El orden de clases del checkpoint no coincide con el esperado")

    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    return _checkpoint_metadata(payload, classes)


def load_route_a_model_checkpoint(
    path: Path,
    *,
    map_location: str | torch.device = "cpu",
    expected_classes: tuple[str, ...] | None = None,
) -> LoadedRouteAModel:
    """Reconstruye una MLP de Ruta A y carga sus parámetros para inferencia."""
    payload = _load_checkpoint_payload(path, map_location=map_location)
    classes = tuple(str(code) for code in payload["classes"])
    if expected_classes is not None and classes != expected_classes:
        raise ValueError("El orden de clases del checkpoint no coincide con el esperado")

    exported_config = payload["config"]
    if not isinstance(exported_config, Mapping):
        raise TypeError("La configuración del checkpoint no es un mapping")
    model_payload = exported_config.get("model")
    if not isinstance(model_payload, Mapping):
        raise TypeError("El checkpoint no contiene config['model'] para reconstruir la MLP")

    try:
        model_config = MLPConfig(
            input_dim=int(model_payload["input_dim"]),
            num_classes=int(model_payload["num_classes"]),
            hidden_dims=tuple(int(value) for value in model_payload["hidden_dims"]),
            activation=cast("ActivationName", str(model_payload["activation"])),
            dropout=float(model_payload["dropout"]),
        )
    except (KeyError, TypeError, ValueError) as config_error:
        raise ValueError("La configuración de la MLP no es válida") from config_error

    if model_config.num_classes != len(classes):
        raise ValueError("La salida de la MLP no coincide con el mapa de clases")
    model = MLPClassifier(model_config)
    model.load_state_dict(payload["model_state_dict"])
    model.to(torch.device(map_location))
    model.eval()
    return LoadedRouteAModel(
        model=model,
        metadata=_checkpoint_metadata(payload, classes),
    )


def _load_checkpoint_payload(
    path: Path,
    *,
    map_location: str | torch.device,
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"No existe el checkpoint: {path}")
    payload = torch.load(path, map_location=map_location, weights_only=True)
    required = {
        "format_version",
        "epoch",
        "validation_macro_f1",
        "classes",
        "config",
        "model_state_dict",
        "optimizer_state_dict",
    }
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise ValueError("El checkpoint no contiene el contrato obligatorio")
    if payload["format_version"] != 1:
        raise ValueError(f"Versión de checkpoint no soportada: {payload['format_version']}")
    return payload


def _checkpoint_metadata(
    payload: Mapping[str, Any],
    classes: tuple[str, ...],
) -> CheckpointMetadata:
    return CheckpointMetadata(
        epoch=int(payload["epoch"]),
        validation_macro_f1=float(payload["validation_macro_f1"]),
        classes=classes,
        config=dict(payload["config"]),
    )
