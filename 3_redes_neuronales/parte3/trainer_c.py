"""Entrenador reproducible de fine-tuning para la Ruta C."""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.optim import AdamW
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .checkpointing_c import save_route_c_checkpoint
from .tracking import EpochMetrics, TensorBoardMonitor


@dataclass(frozen=True)
class RouteCTrainingConfig:
    epochs: int = 3
    learning_rate: float = 2e-5
    weight_decay: float = 1e-2
    gradient_accumulation_steps: int = 2
    max_grad_norm: float = 1.0
    seed: int = 42
    device: str = "auto"
    use_bf16: bool = True
    output_dir: Path = Path("resultados/ruta_c")
    run_id: str = "run"
    tensorboard_enabled: bool = True
    tensorboard_log_dir: Path | None = None
    progress_position: int = 0

@dataclass(frozen=True)
class RouteCEvaluation:
    loss: float
    accuracy: float
    macro_f1: float
    labels: np.ndarray
    predictions: np.ndarray
    row_indices: np.ndarray
    project_ids: tuple[str, ...]
    logits: np.ndarray

@dataclass(frozen=True)
class RouteCTrainingResult:
    history: pd.DataFrame
    best_epoch: int
    best_validation_macro_f1: float
    checkpoint: Path
    device: torch.device


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(request: str) -> torch.device:
    if request == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if request == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se solicitó CUDA, pero no está disponible")
    return torch.device(request)


def evaluate_route_c(model: PreTrainedModel, loader: DataLoader[dict[str, Any]], device: torch.device) -> RouteCEvaluation:
    model.eval()
    losses: list[float] = []
    labels: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    row_indices: list[np.ndarray] = []
    project_ids: list[str] = []
    logits_parts: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in loader:
            tensor_batch = {
                key: value.to(device)
                for key, value in batch.items()
                if isinstance(value, torch.Tensor)
                and key in {"input_ids", "attention_mask", "token_type_ids", "labels"}
            }
            outputs = model(**tensor_batch)
            losses.append(float(outputs.loss.item()))
            labels.append(tensor_batch["labels"].cpu().numpy())
            logits_parts.append(outputs.logits.float().cpu().numpy())
            predictions.append(outputs.logits.argmax(dim=-1).cpu().numpy())
            row_indices.append(batch["row_indices"].cpu().numpy())
            project_ids.extend(batch["project_ids"])
    true = np.concatenate(labels)
    predicted = np.concatenate(predictions)
    return RouteCEvaluation(
        loss=float(np.mean(losses)),
        accuracy=float(accuracy_score(true, predicted)),
        macro_f1=float(f1_score(true, predicted, average="macro", zero_division="warn")),
        labels=true,
        predictions=predicted,
        row_indices=np.concatenate(row_indices),
        project_ids=tuple(project_ids),
        logits=np.concatenate(logits_parts),
    )


def train_route_c(
    model: Any,
    tokenizer: PreTrainedTokenizerBase,
    train_loader: DataLoader[dict[str, Any]],
    validation_loader: DataLoader[dict[str, Any]],
    config: RouteCTrainingConfig,
    checkpoint_metadata: dict[str, Any],
) -> RouteCTrainingResult:
    if config.epochs < 1 or config.gradient_accumulation_steps < 1:
        raise ValueError("epochs y acumulación deben ser positivos")
    seed_everything(config.seed)
    device = resolve_device(config.device)
    model = model.to(device)
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    amp_enabled = config.use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()

    checkpoint = config.output_dir / "checkpoints" / config.run_id / "best_checkpoint"
    records: list[dict[str, float | int]] = []
    best_epoch = 0
    best_f1 = -1.0
    monitor_dir = (
        config.tensorboard_log_dir / config.run_id
        if config.tensorboard_enabled and config.tensorboard_log_dir is not None
        else config.output_dir / "tensorboard_disabled"
    )
    with TensorBoardMonitor(monitor_dir, enabled=config.tensorboard_enabled) as monitor:
        for epoch in range(1, config.epochs + 1):
            started = time.perf_counter()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            train_losses: list[float] = []
            progress = tqdm(
                train_loader,
                desc=f"Época {epoch}/{config.epochs}",
                unit="batch",
                leave=False,
                position=config.progress_position,
            )
            for step, batch in enumerate(progress, start=1):
                tensor_batch = {
                    key: value.to(device)
                    for key, value in batch.items()
                    if isinstance(value, torch.Tensor)
                    and key in {"input_ids", "attention_mask", "token_type_ids", "labels"}
                }
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
                    outputs = model(**tensor_batch)
                    loss = outputs.loss / config.gradient_accumulation_steps
                loss.backward()
                if step % config.gradient_accumulation_steps == 0 or step == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                train_losses.append(float(loss.item()) * config.gradient_accumulation_steps)
            train_eval = evaluate_route_c(model, train_loader, device)
            validation = evaluate_route_c(model, validation_loader, device)
            learning_rate = float(optimizer.param_groups[0]["lr"])
            epoch_seconds = time.perf_counter() - started
            record = {
                "epoch": epoch,
                "train_loss": train_eval.loss,
                "validation_loss": validation.loss,
                "train_accuracy": train_eval.accuracy,
                "validation_accuracy": validation.accuracy,
                "train_macro_f1": train_eval.macro_f1,
                "validation_macro_f1": validation.macro_f1,
                "learning_rate": learning_rate,
                "epoch_seconds": epoch_seconds,
            }
            records.append(record)
            monitor.log(EpochMetrics(
                epoch=epoch,
                train_loss=train_eval.loss,
                validation_loss=validation.loss,
                train_accuracy=train_eval.accuracy,
                validation_accuracy=validation.accuracy,
                train_macro_f1=train_eval.macro_f1,
                validation_macro_f1=validation.macro_f1,
                learning_rate=learning_rate,
            ))
            if validation.macro_f1 > best_f1:
                best_f1 = validation.macro_f1
                best_epoch = epoch
                save_route_c_checkpoint(
                    checkpoint, model, tokenizer, epoch=epoch,
                    validation_macro_f1=validation.macro_f1,
                    metadata={**checkpoint_metadata, "training": {"epoch": epoch, "seed": config.seed, "precision": "bf16" if amp_enabled else "fp32"}},
                    optimizer=optimizer,
                )
    history = pd.DataFrame(records)
    run_dir = config.output_dir / "runs" / config.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    history.to_csv(run_dir / "history.csv", index=False)
    (run_dir / "training_config.json").write_text(json.dumps(config.__dict__, default=str, indent=2), encoding="utf-8")
    return RouteCTrainingResult(history, best_epoch, best_f1, checkpoint, device)
