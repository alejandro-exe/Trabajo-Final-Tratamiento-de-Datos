"""Dataset, tokenización y DataLoaders de la Ruta C."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerBase

from .data import SplitName
from .data_c import RouteCData, TextSplitData
from .loaders import DataLoaderConfig


class TextClassificationDataset(Dataset[dict[str, Any]]):
    def __init__(self, split: TextSplitData) -> None:
        self.split = split
    def __len__(self) -> int:
        return len(self.split)
    def __getitem__(self, index: int) -> dict[str, Any]:
        return {
            "text": str(self.split.summaries[index]),
            "labels": int(self.split.label_indices[index]),
            "row_indices": int(self.split.row_indices[index]),
            "project_ids": str(self.split.project_ids[index]),
        }

@dataclass
class TextCollator:
    tokenizer: PreTrainedTokenizerBase
    max_length: int = 512

    def __call__(self, examples: list[dict[str, Any]]) -> dict[str, Any]:
        encoded = self.tokenizer(
            [item["text"] for item in examples],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor([item["labels"] for item in examples], dtype=torch.long)
        encoded["row_indices"] = torch.tensor([item["row_indices"] for item in examples], dtype=torch.long)
        encoded["project_ids"] = [item["project_ids"] for item in examples]
        return encoded

@dataclass(frozen=True)
class RouteCDataLoaders:
    loaders: dict[SplitName, DataLoader[dict[str, Any]]]


def build_route_c_dataloaders(
    data: RouteCData,
    tokenizer: PreTrainedTokenizerBase,
    config: DataLoaderConfig,
    max_length: int = 512,
) -> RouteCDataLoaders:
    collator = TextCollator(tokenizer, max_length=max_length)
    loaders: dict[SplitName, DataLoader[dict[str, Any]]] = {}
    for split in ("train", "validation", "test"):
        loaders[split] = DataLoader(
            TextClassificationDataset(data.splits[split]),
            batch_size=config.batch_size,
            shuffle=split == "train",
            num_workers=config.num_workers,
            pin_memory=bool(config.pin_memory) if config.pin_memory is not None else torch.cuda.is_available(),
            drop_last=False,
            collate_fn=collator,
            generator=torch.Generator().manual_seed(config.seed),
        )
    return RouteCDataLoaders(loaders)
