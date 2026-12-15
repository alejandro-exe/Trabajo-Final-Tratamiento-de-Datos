"""Checkpoint autocontenido Hugging Face para la Ruta C."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase


def save_route_c_checkpoint(
    path: Path,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    *,
    epoch: int,
    validation_macro_f1: float,
    metadata: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
) -> None:
    """Guarda modelo, tokenizador y metadatos en un directorio restaurable."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.tmp"
    if temporary.exists():
        shutil.rmtree(temporary)
    temporary.mkdir(parents=True)
    model.save_pretrained(temporary, safe_serialization=True)
    tokenizer.save_pretrained(temporary)
    payload = {
        "format_version": 1,
        "epoch": int(epoch),
        "validation_macro_f1": float(validation_macro_f1),
        "config": metadata,
    }
    (temporary / "checkpoint_metadata.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if optimizer is not None:
        torch.save(optimizer.state_dict(), temporary / "optimizer.pt")
    if path.exists():
        shutil.rmtree(path)
    temporary.replace(path)


def load_route_c_metadata(path: Path) -> dict[str, Any]:
    metadata_path = path / "checkpoint_metadata.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"No existe metadata de checkpoint: {metadata_path}")
    return json.loads(metadata_path.read_text(encoding="utf-8"))
