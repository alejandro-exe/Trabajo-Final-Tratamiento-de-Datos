"""Bucle de entrenamiento reproducible para clasificadores densos."""

from __future__ import annotations

import random
import re
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from .checkpointing import save_checkpoint_atomic
from .evaluation import (
    EvaluationResult,
    build_evaluation_result,
    cross_entropy_batch_denominator,
    evaluate_classifier,
)
from .loaders import Batch, move_batch_to_device
from .tracking import EpochMetrics, TensorBoardMonitor, TrainingHistory

DeviceRequest = Literal["auto", "cpu", "cuda"]


@dataclass(frozen=True)
class RouteARunIdInfo:
    """Configuración recuperada de un identificador de ejecución."""

    level: int
    hidden_dims: tuple[int, ...]
    activation: str
    dropout: float
    class_weighting: str
    optimizer_name: str
    learning_rate: float
    weight_decay: float
    batch_size: int
    epochs: int
    seed: int
    timestamp: datetime

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["timestamp"] = self.timestamp.isoformat()
        return payload


@dataclass(frozen=True)
class BestCheckpointConfig:
    """Destino y metadatos para conservar la mejor época de un run."""

    path: Path
    classes: tuple[str, ...]
    metadata: dict[str, Any]

    def __post_init__(self) -> None:
        if len(self.classes) < 2 or len(self.classes) != len(set(self.classes)):
            raise ValueError("classes debe contener al menos dos códigos únicos")
        if not self.metadata:
            raise ValueError("metadata no puede estar vacío")


@dataclass(frozen=True)
class TrainingConfig:
    """Configuración del bucle independiente de arquitectura e hiperparámetros."""

    epochs: int
    run_id: str
    output_dir: Path
    device: DeviceRequest = "auto"
    seed: int = 42
    tensorboard_enabled: bool = False
    tensorboard_log_dir: Path | None = None
    storage_id: str | None = None
    best_checkpoint: BestCheckpointConfig | None = None

    def __post_init__(self) -> None:
        if self.epochs < 1:
            raise ValueError("epochs debe ser al menos 1")
        if self.seed < 0:
            raise ValueError("seed no puede ser negativa")
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError(f"Dispositivo no soportado: {self.device}")
        if not self.run_id.strip():
            raise ValueError("run_id no puede estar vacío")
        if self.run_id in {".", ".."} or "/" in self.run_id or "\\" in self.run_id:
            raise ValueError("run_id debe ser un nombre de directorio simple")
        if self.storage_id is not None:
            if not self.storage_id.strip():
                raise ValueError("storage_id no puede estar vacío")
            if (
                self.storage_id in {".", ".."}
                or "/" in self.storage_id
                or "\\" in self.storage_id
            ):
                raise ValueError("storage_id debe ser un nombre de directorio simple")
        if self.tensorboard_enabled and self.tensorboard_log_dir is None:
            raise ValueError(
                "tensorboard_log_dir es obligatorio cuando TensorBoard está activado"
            )


@dataclass(frozen=True)
class TrainingResult:
    """Resumen del run, train online y validation del último epoch."""

    history: TrainingHistory
    final_train_online: EvaluationResult
    final_validation: EvaluationResult
    history_paths: dict[str, Path]
    epoch_seconds: tuple[float, ...]
    total_seconds: float
    max_cuda_memory_bytes: int | None
    device: torch.device
    run_dir: Path
    tensorboard_dir: Path | None
    best_checkpoint_path: Path | None
    best_epoch: int
    best_validation_macro_f1: float


def build_route_a_run_id(
    *,
    level: int,
    hidden_dims: tuple[int, ...],
    activation: str,
    dropout: float,
    class_weighting: str,
    optimizer_name: str,
    learning_rate: float,
    weight_decay: float,
    batch_size: int,
    epochs: int,
    seed: int,
    timestamp: datetime | None = None,
) -> str:
    """Crea un identificador legible, único y derivado de la configuración."""
    if level not in (1, 2):
        raise ValueError("level debe ser 1 o 2")
    if not hidden_dims or any(dimension <= 0 for dimension in hidden_dims):
        raise ValueError("hidden_dims debe contener dimensiones positivas")
    if not 0.0 <= dropout < 1.0:
        raise ValueError("dropout debe estar en [0, 1)")
    if learning_rate <= 0 or weight_decay < 0:
        raise ValueError("learning_rate y weight_decay no son válidos")
    if batch_size <= 0 or epochs <= 0 or seed < 0:
        raise ValueError("batch_size, epochs y seed no son válidos")

    moment = timestamp or datetime.now(UTC)
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    moment = moment.astimezone(UTC)
    hidden_token = "x".join(str(dimension) for dimension in hidden_dims)
    return "-".join(
        (
            "ra",
            f"l{level}",
            f"h{hidden_token}",
            activation.lower(),
            f"d{_number_token(dropout)}",
            f"cw{class_weighting.lower()}",
            f"opt{optimizer_name.lower()}",
            f"lr{_number_token(learning_rate)}",
            f"wd{_number_token(weight_decay)}",
            f"bs{batch_size}",
            f"e{epochs}",
            f"s{seed}",
            moment.strftime("%Y%m%dT%H%M%SZ"),
        )
    )


def _number_token(value: float) -> str:
    return format(value, ".8g").replace(".", "p").replace("-", "m").replace("+", "")


def parse_route_a_run_id(run_id: str) -> RouteARunIdInfo:
    """Recupera todos los hiperparámetros codificados por el generador oficial."""
    pattern = re.compile(
        r"^ra-l(?P<level>[12])"
        r"-h(?P<hidden>\d+(?:x\d+)*)"
        r"-(?P<activation>[a-z_]+)"
        r"-d(?P<dropout>[0-9emp]+)"
        r"-cw(?P<class_weighting>[a-z_]+)"
        r"-opt(?P<optimizer>[a-z0-9_]+)"
        r"-lr(?P<learning_rate>[0-9emp]+)"
        r"-wd(?P<weight_decay>[0-9emp]+)"
        r"-bs(?P<batch_size>\d+)"
        r"-e(?P<epochs>\d+)"
        r"-s(?P<seed>\d+)"
        r"-(?P<timestamp>\d{8}T\d{6}Z)$"
    )
    match = pattern.fullmatch(run_id)
    if match is None:
        raise ValueError(f"run_id de Ruta A no válido: {run_id!r}")
    values = match.groupdict()
    return RouteARunIdInfo(
        level=int(values["level"]),
        hidden_dims=tuple(int(value) for value in values["hidden"].split("x")),
        activation=values["activation"],
        dropout=_parse_number_token(values["dropout"]),
        class_weighting=values["class_weighting"],
        optimizer_name=values["optimizer"],
        learning_rate=_parse_number_token(values["learning_rate"]),
        weight_decay=_parse_number_token(values["weight_decay"]),
        batch_size=int(values["batch_size"]),
        epochs=int(values["epochs"]),
        seed=int(values["seed"]),
        timestamp=datetime.strptime(
            values["timestamp"],
            "%Y%m%dT%H%M%SZ",
        ).replace(tzinfo=UTC),
    )


def _parse_number_token(token: str) -> float:
    return float(token.replace("m", "-").replace("p", "."))


def resolve_device(request: DeviceRequest) -> torch.device:
    """Resuelve auto a CUDA cuando está disponible y falla ante CUDA ausente."""
    if request == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if request == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se solicitó CUDA, pero PyTorch no detecta una GPU compatible")
    return torch.device(request)


def seed_everything(seed: int) -> None:
    """Fija los generadores usados por Python, NumPy y PyTorch."""
    if seed < 0:
        raise ValueError("seed no puede ser negativa")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_classifier(
    model: nn.Module,
    train_loader: DataLoader[Batch],
    validation_loader: DataLoader[Batch],
    loss_function: nn.CrossEntropyLoss,
    optimizer: Optimizer,
    config: TrainingConfig,
) -> TrainingResult:
    """Entrena con train y evalúa solo validation al final de cada época."""
    device = resolve_device(config.device)
    seed_everything(config.seed)
    model.to(device)
    loss_function.to(device)
    _move_optimizer_state_to_device(optimizer, device)
    if train_loader.generator is not None:
        train_loader.generator.manual_seed(config.seed)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    physical_id = config.storage_id or config.run_id
    run_dir = config.output_dir / physical_id
    tensorboard_dir = (
        config.tensorboard_log_dir / physical_id
        if config.tensorboard_enabled and config.tensorboard_log_dir is not None
        else None
    )
    history = TrainingHistory()
    epoch_seconds: list[float] = []
    final_train_online: EvaluationResult | None = None
    final_validation: EvaluationResult | None = None
    best_epoch = 0
    best_validation_macro_f1 = -1.0
    total_start = time.perf_counter()

    monitor_log_dir = tensorboard_dir or run_dir / "tensorboard_disabled"
    with TensorBoardMonitor(
        monitor_log_dir,
        enabled=config.tensorboard_enabled,
    ) as monitor:
        for epoch in range(1, config.epochs + 1):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            epoch_start = time.perf_counter()

            final_train_online = _train_one_epoch(
                model=model,
                loader=train_loader,
                loss_function=loss_function,
                optimizer=optimizer,
                device=device,
            )
            final_validation = evaluate_classifier(
                model=model,
                loader=validation_loader,
                loss_function=loss_function,
                device=device,
            )

            if device.type == "cuda":
                torch.cuda.synchronize(device)
            epoch_seconds.append(time.perf_counter() - epoch_start)

            metrics = EpochMetrics(
                epoch=epoch,
                train_loss=final_train_online.loss,
                validation_loss=final_validation.loss,
                train_accuracy=final_train_online.accuracy,
                validation_accuracy=final_validation.accuracy,
                train_macro_f1=final_train_online.macro_f1,
                validation_macro_f1=final_validation.macro_f1,
                learning_rate=_optimizer_learning_rate(optimizer),
            )
            history.add(metrics)
            monitor.log(metrics)
            if metrics.validation_macro_f1 > best_validation_macro_f1:
                best_epoch = epoch
                best_validation_macro_f1 = metrics.validation_macro_f1
                if config.best_checkpoint is not None:
                    save_checkpoint_atomic(
                        path=config.best_checkpoint.path,
                        model=model,
                        optimizer=optimizer,
                        epoch=epoch,
                        validation_macro_f1=metrics.validation_macro_f1,
                        classes=config.best_checkpoint.classes,
                        config=config.best_checkpoint.metadata,
                    )

    total_seconds = time.perf_counter() - total_start
    history_paths = history.export(run_dir)
    max_cuda_memory = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    )
    assert final_train_online is not None
    assert final_validation is not None
    assert best_epoch > 0
    return TrainingResult(
        history=history,
        final_train_online=final_train_online,
        final_validation=final_validation,
        history_paths=history_paths,
        epoch_seconds=tuple(epoch_seconds),
        total_seconds=total_seconds,
        max_cuda_memory_bytes=max_cuda_memory,
        device=device,
        run_dir=run_dir,
        tensorboard_dir=tensorboard_dir,
        best_checkpoint_path=(
            config.best_checkpoint.path if config.best_checkpoint is not None else None
        ),
        best_epoch=best_epoch,
        best_validation_macro_f1=best_validation_macro_f1,
    )


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader[Batch],
    loss_function: nn.CrossEntropyLoss,
    optimizer: Optimizer,
    device: torch.device,
) -> EvaluationResult:
    """Ejecuta actualizaciones y agrega las salidas observadas durante train."""
    if loss_function.reduction != "mean":
        raise ValueError("El entrenador requiere CrossEntropyLoss con reduction='mean'")

    model.train()
    total_loss_numerator = 0.0
    total_loss_denominator = 0.0
    total_examples = 0
    labels_parts: list[NDArray[np.int64]] = []
    logits_parts: list[NDArray[np.float32]] = []
    row_index_parts: list[NDArray[np.int64]] = []

    for original_batch in loader:
        batch = move_batch_to_device(original_batch, device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch["features"])
        labels = batch["labels"]
        if logits.ndim != 2 or logits.shape[0] != len(labels):
            raise ValueError("El modelo devolvió logits con una forma incompatible")

        loss = loss_function(logits, labels)
        if loss.ndim != 0:
            raise ValueError("La función de pérdida debe devolver un escalar")
        if not torch.isfinite(loss):
            raise FloatingPointError("La pérdida de train contiene NaN o infinito")

        denominator = cross_entropy_batch_denominator(loss_function, labels)
        loss.backward()
        optimizer.step()

        batch_size = len(labels)
        total_loss_numerator += float(loss.item()) * denominator
        total_loss_denominator += denominator
        total_examples += batch_size
        labels_parts.append(labels.detach().cpu().numpy().astype(np.int64, copy=False))
        logits_parts.append(logits.detach().cpu().numpy().astype(np.float32, copy=False))
        row_index_parts.append(
            batch["row_indices"].detach().cpu().numpy().astype(np.int64, copy=False)
        )

    if total_examples == 0:
        raise ValueError("El DataLoader de train está vacío")

    return build_evaluation_result(
        loss=total_loss_numerator / total_loss_denominator,
        labels=np.concatenate(labels_parts),
        logits=np.concatenate(logits_parts),
        row_indices=np.concatenate(row_index_parts),
    )


def _move_optimizer_state_to_device(
    optimizer: Optimizer,
    device: torch.device,
) -> None:
    """Mueve estados restaurados antes de continuar la optimización."""
    for state in optimizer.state.values():
        for key, value in state.items():
            state[key] = _move_state_value(value, device)


def _move_state_value(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {key: _move_state_value(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [_move_state_value(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_state_value(item, device) for item in value)
    return value


def _optimizer_learning_rate(optimizer: Optimizer) -> float:
    if not optimizer.param_groups:
        raise ValueError("El optimizador no contiene grupos de parámetros")
    learning_rates = {float(group["lr"]) for group in optimizer.param_groups}
    if len(learning_rates) != 1:
        raise ValueError("Todos los grupos deben compartir learning rate")
    return learning_rates.pop()
