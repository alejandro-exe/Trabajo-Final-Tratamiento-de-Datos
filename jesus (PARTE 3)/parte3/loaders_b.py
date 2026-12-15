"""DataLoaders reproducibles para los embeddings MiniLM de la Ruta B."""

from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import SPLITS, SplitName
from .data_b import RouteBData
from .loaders import Batch, DataLoaderConfig, VectorClassificationDataset


@dataclass(frozen=True)
class RouteBDataLoaders:
    """Datasets y cargadores MiniLM construidos con una configuración común."""

    datasets: dict[SplitName, VectorClassificationDataset]
    loaders: dict[SplitName, DataLoader[Batch]]
    config: DataLoaderConfig


def _seed_worker(worker_id: int) -> None:
    """Sincroniza NumPy y random con la semilla asignada por PyTorch."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_route_b_dataloaders(
    data: RouteBData,
    config: DataLoaderConfig,
) -> RouteBDataLoaders:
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

    return RouteBDataLoaders(
        datasets=datasets,
        loaders=loaders,
        config=config,
    )
