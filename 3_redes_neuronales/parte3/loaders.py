"""Datasets y DataLoaders reproducibles para vectores densos."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset

from .data import SPLITS, RouteAData, SplitData, SplitName

Batch = dict[str, Tensor]


@dataclass(frozen=True)
class DataLoaderConfig:
    """Configuración compartida por los cargadores de las tres particiones."""

    batch_size: int = 256
    num_workers: int = 0
    pin_memory: bool | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size debe ser positivo")
        if self.num_workers < 0:
            raise ValueError("num_workers no puede ser negativo")
        if self.seed < 0:
            raise ValueError("seed no puede ser negativa")

    def resolved_pin_memory(self) -> bool:
        if self.pin_memory is not None:
            return self.pin_memory
        return torch.cuda.is_available()


class VectorClassificationDataset(Dataset[Batch]):
    """Expone vectores, etiquetas e índices sin perder el orden de origen."""

    def __init__(self, split: SplitData) -> None:
        self._features = torch.from_numpy(split.features)
        self._labels = torch.from_numpy(split.label_indices)
        self._row_indices = torch.arange(len(split), dtype=torch.int64)

    def __len__(self) -> int:
        return len(self._row_indices)

    def __getitem__(self, index: int) -> Batch:
        return {
            "features": self._features[index],
            "labels": self._labels[index],
            "row_indices": self._row_indices[index],
        }


@dataclass(frozen=True)
class RouteADataLoaders:
    """Datasets y cargadores construidos con una misma configuración."""

    datasets: dict[SplitName, VectorClassificationDataset]
    loaders: dict[SplitName, DataLoader[Batch]]
    config: DataLoaderConfig


def _seed_worker(worker_id: int) -> None:
    """Sincroniza NumPy y random con la semilla asignada por PyTorch."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_route_a_dataloaders(
    data: RouteAData,
    config: DataLoaderConfig,
) -> RouteADataLoaders:
    """Mezcla solo train y conserva validation/test en orden de fila."""
    datasets: dict[SplitName, VectorClassificationDataset] = {
        split: VectorClassificationDataset(data.splits[split]) for split in SPLITS
    }
    pin_memory = config.resolved_pin_memory()
    train_generator = torch.Generator()
    train_generator.manual_seed(config.seed)

    loaders: dict[SplitName, DataLoader[Batch]] = {}
    for split in SPLITS:
        is_train = split == "train"
        loaders[split] = DataLoader(
            datasets[split],
            batch_size=config.batch_size,
            shuffle=is_train,
            drop_last=False,
            num_workers=config.num_workers,
            pin_memory=pin_memory,
            persistent_workers=config.num_workers > 0,
            worker_init_fn=_seed_worker if config.num_workers > 0 else None,
            generator=train_generator if is_train else None,
        )

    return RouteADataLoaders(
        datasets=datasets,
        loaders=loaders,
        config=config,
    )


def move_batch_to_device(batch: Batch, device: torch.device) -> Batch:
    """Transfiere tensores al dispositivo manteniendo las mismas claves."""
    non_blocking = device.type == "cuda"
    return {
        name: tensor.to(device, non_blocking=non_blocking)
        for name, tensor in batch.items()
    }
