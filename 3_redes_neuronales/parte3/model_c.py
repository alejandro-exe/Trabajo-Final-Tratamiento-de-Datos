"""Modelo Transformer fine-tuned de la Ruta C."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from transformers import (
    AutoConfig,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from .checkpointing_c import load_route_c_metadata
from .data_c import RouteCData


@dataclass(frozen=True)
class LoadedRouteCModel:
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    metadata: dict[str, Any]


def load_route_c_tokenizer(checkpoint: str | Path) -> PreTrainedTokenizerBase:
    return AutoTokenizer.from_pretrained(str(checkpoint), use_fast=True)


def build_route_c_model(
    data: RouteCData,
    checkpoint: str | Path,
) -> PreTrainedModel:
    labels = list(data.classes.classes)
    label2id = {label: index for index, label in enumerate(labels)}
    id2label = {index: label for index, label in enumerate(labels)}
    config = AutoConfig.from_pretrained(
        str(checkpoint),
        num_labels=len(labels),
        label2id=label2id,
        id2label=id2label,
    )
    return AutoModelForSequenceClassification.from_pretrained(str(checkpoint), config=config)


def load_route_c_model_checkpoint(path: str | Path) -> LoadedRouteCModel:
    metadata = load_route_c_metadata(Path(path))
    return LoadedRouteCModel(
        model=AutoModelForSequenceClassification.from_pretrained(str(path)),
        tokenizer=AutoTokenizer.from_pretrained(str(path), use_fast=True),
        metadata=metadata,
    )


def model_metadata(model: PreTrainedModel, checkpoint: str | Path, max_length: int) -> dict[str, Any]:
    config: Any = model.config
    return {
        "route": "C",
        "representation": "transformer_finetuned",
        "pretrained_checkpoint": str(checkpoint),
        "model_type": getattr(config, "model_type", "unknown"),
        "num_labels": int(config.num_labels),
        "label2id": dict(config.label2id or {}),
        "id2label": dict(config.id2label or {}),
        "max_length": max_length,
        "truncation": True,
        "padding": "dynamic",
    }
