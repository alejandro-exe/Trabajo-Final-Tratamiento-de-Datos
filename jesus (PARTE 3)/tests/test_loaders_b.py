"""Pruebas de Dataset y DataLoader para la Ruta B."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

PARTE_3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PARTE_3))

from parte3.data import ClassMapping, SplitData
from parte3.data_b import MiniLMInputMetadata, RouteBData
from parte3.loaders import (
    DataLoaderConfig,
    VectorClassificationDataset,
    move_batch_to_device,
)
from parte3.loaders_b import build_route_b_dataloaders


def make_split(name: str, size: int) -> SplitData:
    project_ids = np.asarray([f"{name}-{index}" for index in range(size)], dtype=str)
    labels = np.asarray(["101" if index % 2 == 0 else "33" for index in range(size)])
    return SplitData(
        name=name,  # type: ignore[arg-type]
        project_ids=project_ids,
        level1_codes=np.full(size, "21"),
        level2_codes=labels,
        label_codes=labels,
        label_indices=np.asarray([index % 2 for index in range(size)], dtype=np.int64),
        features=np.arange(size * 384, dtype=np.float32).reshape(size, 384),
    )


def make_data() -> RouteBData:
    return RouteBData(
        classes=ClassMapping(level=2, classes=("101", "33")),
        splits={
            "train": make_split("train", 10),
            "validation": make_split("validation", 5),
            "test": make_split("test", 6),
        },
        input_dim=384,
        input_metadata=MiniLMInputMetadata(
            encoder="sentence-transformers/all-MiniLM-L6-v2",
            pooling="media con attention_mask",
            max_length=512,
            length_policy="truncar al final",
            frozen=True,
        ),
    )


def collect_row_indices(loader) -> list[int]:
    return torch.cat([batch["row_indices"] for batch in loader]).tolist()


class RouteBDataLoaderTests(unittest.TestCase):
    def test_reuses_vector_dataset_with_384_features(self) -> None:
        dataset = VectorClassificationDataset(make_data().splits["train"])
        item = dataset[0]

        self.assertEqual(set(item), {"features", "labels", "row_indices"})
        self.assertEqual(item["features"].shape, (384,))
        self.assertEqual(item["features"].dtype, torch.float32)
        self.assertEqual(item["labels"].dtype, torch.int64)
        self.assertEqual(item["row_indices"].dtype, torch.int64)

    def test_validation_and_test_preserve_source_order(self) -> None:
        result = build_route_b_dataloaders(
            make_data(),
            DataLoaderConfig(batch_size=2, pin_memory=False),
        )

        self.assertEqual(
            collect_row_indices(result.loaders["validation"]),
            list(range(5)),
        )
        self.assertEqual(
            collect_row_indices(result.loaders["test"]),
            list(range(6)),
        )

    def test_train_shuffle_is_reproducible_with_same_seed(self) -> None:
        config = DataLoaderConfig(batch_size=3, pin_memory=False, seed=123)
        first = build_route_b_dataloaders(make_data(), config)
        second = build_route_b_dataloaders(make_data(), config)

        first_order = collect_row_indices(first.loaders["train"])
        second_order = collect_row_indices(second.loaders["train"])
        self.assertEqual(first_order, second_order)
        self.assertNotEqual(first_order, list(range(10)))

    def test_batches_keep_all_rows(self) -> None:
        result = build_route_b_dataloaders(
            make_data(),
            DataLoaderConfig(batch_size=4, pin_memory=False),
        )

        sizes = [len(batch["labels"]) for batch in result.loaders["train"]]
        self.assertEqual(sorted(sizes), [2, 4, 4])

    def test_move_batch_to_cpu_keeps_all_tensors(self) -> None:
        result = build_route_b_dataloaders(
            make_data(),
            DataLoaderConfig(batch_size=2, pin_memory=False),
        )
        batch = next(iter(result.loaders["validation"]))
        moved = move_batch_to_device(batch, torch.device("cpu"))

        self.assertEqual(set(moved), set(batch))
        self.assertTrue(all(tensor.device.type == "cpu" for tensor in moved.values()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA no está disponible")
    def test_move_batch_to_cuda_moves_every_tensor(self) -> None:
        result = build_route_b_dataloaders(
            make_data(),
            DataLoaderConfig(batch_size=2, pin_memory=True),
        )
        batch = next(iter(result.loaders["train"]))
        moved = move_batch_to_device(batch, torch.device("cuda"))
        torch.cuda.synchronize()

        self.assertTrue(all(tensor.device.type == "cuda" for tensor in moved.values()))
        torch.testing.assert_close(moved["features"].cpu(), batch["features"])
        torch.testing.assert_close(moved["labels"].cpu(), batch["labels"])
        torch.testing.assert_close(moved["row_indices"].cpu(), batch["row_indices"])


if __name__ == "__main__":
    unittest.main()
