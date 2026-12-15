"""Carga segura de checkpoints de la MLP de Ruta B."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch

from .checkpointing import CheckpointMetadata
from .data_b import DEFAULT_MINILM_DIMENSION
from .model import ActivationName, MLPClassifier, MLPConfig


@dataclass(frozen=True)
class LoadedRouteBModel:
    """MLP de Ruta B reconstruida junto con los metadatos del checkpoint."""

    model: MLPClassifier
    metadata: CheckpointMetadata


def load_route_b_model_checkpoint(
    path: Path,
    *,
    map_location: str | torch.device = "cpu",
    expected_classes: tuple[str, ...] | None = None,
) -> LoadedRouteBModel:
    """Reconstruye una MLP sobre MiniLM congelado para inferencia."""
    payload = _load_checkpoint_payload(path, map_location=map_location)
    classes = _validate_classes(payload["classes"])
    if expected_classes is not None:
        _validate_classes(expected_classes)
        if classes != expected_classes:
            raise ValueError("El orden de clases del checkpoint no coincide con el esperado")

    config = payload["config"]
    if not isinstance(config, Mapping):
        raise TypeError("La configuración del checkpoint no es un mapping")
    if config.get("route") != "B":
        raise ValueError("El checkpoint no pertenece a la Ruta B")
    if config.get("representation") != "frozen_minilm":
        raise ValueError("La representación del checkpoint no es frozen_minilm")

    model_config = _parse_model_config(config.get("model"))
    if model_config.input_dim != DEFAULT_MINILM_DIMENSION:
        raise ValueError(
            f"La entrada de la MLP debe tener dimensión {DEFAULT_MINILM_DIMENSION}"
        )
    if model_config.num_classes != len(classes):
        raise ValueError("La salida de la MLP no coincide con el mapa de clases")
    _validate_minilm_contract(config.get("minilm"))

    model = MLPClassifier(model_config)
    model.load_state_dict(payload["model_state_dict"])
    model.to(torch.device(map_location))
    model.eval()
    return LoadedRouteBModel(
        model=model,
        metadata=CheckpointMetadata(
            epoch=int(payload["epoch"]),
            validation_macro_f1=float(payload["validation_macro_f1"]),
            classes=classes,
            config=dict(config),
        ),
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
    if not isinstance(payload["model_state_dict"], Mapping):
        raise TypeError("El checkpoint no contiene un estado de modelo válido")

    epoch = payload["epoch"]
    score = payload["validation_macro_f1"]
    if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 1:
        raise ValueError("La época del checkpoint no es válida")
    if (
        not isinstance(score, (int, float))
        or isinstance(score, bool)
        or not math.isfinite(score)
        or not 0.0 <= score <= 1.0
    ):
        raise ValueError("La macro-F1 del checkpoint no es válida")
    return payload


def _validate_classes(value: object) -> tuple[str, ...]:
    if (
        not isinstance(value, Sequence)
        or isinstance(value, (str, bytes))
        or len(value) < 2
        or any(not isinstance(code, str) or not code.strip() for code in value)
    ):
        raise ValueError("classes debe contener al menos dos códigos de texto válidos")
    classes = tuple(value)
    if len(classes) != len(set(classes)):
        raise ValueError("classes contiene códigos duplicados")
    return classes


def _parse_model_config(value: object) -> MLPConfig:
    if not isinstance(value, Mapping):
        raise TypeError("El checkpoint no contiene una configuración MLP válida")
    try:
        input_dim = _strict_int(value["input_dim"])
        num_classes = _strict_int(value["num_classes"])
        hidden_payload = value["hidden_dims"]
        if not isinstance(hidden_payload, (list, tuple)):
            raise TypeError
        hidden_dims = tuple(_strict_int(dimension) for dimension in hidden_payload)
        activation = value["activation"]
        if not isinstance(activation, str):
            raise TypeError
        dropout_payload = value["dropout"]
        if not isinstance(dropout_payload, (int, float)) or isinstance(
            dropout_payload, bool
        ):
            raise TypeError
        return MLPConfig(
            input_dim=input_dim,
            num_classes=num_classes,
            hidden_dims=hidden_dims,
            activation=cast("ActivationName", activation),
            dropout=float(dropout_payload),
        )
    except (KeyError, TypeError, ValueError) as config_error:
        raise ValueError("La configuración de la MLP no es válida") from config_error


def _strict_int(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError
    return value


def _validate_minilm_contract(value: object) -> None:
    if not isinstance(value, Mapping):
        raise TypeError("El checkpoint no contiene el contrato MiniLM")
    for field in ("encoder", "pooling", "length_policy"):
        field_value = value.get(field)
        if not isinstance(field_value, str) or not field_value.strip():
            raise ValueError(f"El contrato MiniLM no contiene {field!r} válido")
    max_length = value.get("max_length")
    if not isinstance(max_length, int) or isinstance(max_length, bool) or max_length <= 0:
        raise ValueError("El contrato MiniLM no contiene un max_length válido")
    if value.get("frozen") is not True:
        raise ValueError("El contrato MiniLM debe declarar frozen=True")
