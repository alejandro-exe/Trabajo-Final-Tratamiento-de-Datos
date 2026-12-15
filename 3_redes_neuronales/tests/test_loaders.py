# ruff: noqa: I001
"""Pruebas de Dataset, batching, orden y reproducibilidad."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch


PARTE_3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PARTE_3))

from parte3.data import ClassMapping, RouteAData, SplitData, TrainScalingStats
from parte3.loaders import (
    DataLoaderConfig,
    VectorClassificationDataset,
    build_route_a_dataloaders,
    move_batch_to_device,
)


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
        features=np.arange(size * 4, dtype=np.float32).reshape(size, 4),
    )


def make_data() -> RouteAData:
    return RouteAData(
        classes=ClassMapping(level=2, classes=("101", "33")),
        splits={
            "train": make_split("train", 10),
            "validation": make_split("validation", 5),
            "test": make_split("test", 6),
        },
        input_dim=4,
        train_scaling=TrainScalingStats(0.0, 1.0, 1.0, 0.0),
    )


def collect_row_indices(loader) -> list[int]:
    return torch.cat([batch["row_indices"] for batch in loader]).tolist()


class VectorDatasetTests(unittest.TestCase):
    def test_dataset_returns_expected_types_and_shapes(self) -> None:
        dataset = VectorClassificationDataset(make_data().splits["train"])
        item = dataset[0]

        # Cada ejemplo debe contener las tres piezas que necesitará el entrenador.
        self.assertEqual(set(item), {"features", "labels", "row_indices"})
        # Word2Vec debe llegar como un vector flotante de la dimensión de entrada.
        self.assertEqual(item["features"].shape, (4,))
        self.assertEqual(item["features"].dtype, torch.float32)
        # CrossEntropyLoss requiere índices de clase enteros de 64 bits.
        self.assertEqual(item["labels"].dtype, torch.int64)
        # El índice de fila permitirá recuperar el projectID tras la inferencia.
        self.assertEqual(item["row_indices"].item(), 0)

    def test_validation_and_test_preserve_source_order(self) -> None:
        result = build_route_a_dataloaders(
            make_data(),
            DataLoaderConfig(batch_size=2, pin_memory=False),
        )

        # Validation y test deben poder exportarse en el orden de indices_*.csv.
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
        first = build_route_a_dataloaders(make_data(), config)
        second = build_route_a_dataloaders(make_data(), config)

        first_order = collect_row_indices(first.loaders["train"])
        second_order = collect_row_indices(second.loaders["train"])
        # Dos ejecuciones nuevas con la misma semilla deben mezclar igual.
        self.assertEqual(first_order, second_order)
        # La mezcla de train no debe conservar accidentalmente el orden original.
        self.assertNotEqual(first_order, list(range(10)))

    def test_batches_keep_all_rows_without_dropping_last_batch(self) -> None:
        result = build_route_a_dataloaders(
            make_data(),
            DataLoaderConfig(batch_size=4, pin_memory=False),
        )

        # Diez ejemplos con batch cuatro deben producir tamaños 4, 4 y 2.
        sizes = [len(batch["labels"]) for batch in result.loaders["train"]]
        self.assertEqual(sorted(sizes), [2, 4, 4])

    def test_move_batch_to_cpu_keeps_keys_and_device(self) -> None:
        result = build_route_a_dataloaders(
            make_data(),
            DataLoaderConfig(batch_size=2, pin_memory=False),
        )
        batch = next(iter(result.loaders["validation"]))
        moved = move_batch_to_device(batch, torch.device("cpu"))

        # La transferencia no debe perder información del batch.
        self.assertEqual(set(moved), set(batch))
        # En fallback CPU, todos los tensores deben permanecer en CPU.
        self.assertTrue(all(tensor.device.type == "cpu" for tensor in moved.values()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA no está disponible")
    def test_move_batch_to_cuda_moves_every_tensor(self) -> None:
        result = build_route_a_dataloaders(
            make_data(),
            DataLoaderConfig(batch_size=2, pin_memory=True),
        )
        batch = next(iter(result.loaders["train"]))
        moved = move_batch_to_device(batch, torch.device("cuda"))
        torch.cuda.synchronize()

        # Features, etiquetas e índices deben quedar en la misma GPU.
        self.assertTrue(all(tensor.device.type == "cuda" for tensor in moved.values()))
        # La transferencia de dispositivo no debe alterar los valores del batch.
        torch.testing.assert_close(moved["features"].cpu(), batch["features"])
        torch.testing.assert_close(moved["labels"].cpu(), batch["labels"])

    def test_invalid_config_is_rejected(self) -> None:
        # Un batch vacío impediría que el DataLoader avanzase.
        with self.assertRaisesRegex(ValueError, "batch_size"):
            DataLoaderConfig(batch_size=0)
        # PyTorch no admite un número negativo de procesos de carga.
        with self.assertRaisesRegex(ValueError, "num_workers"):
            DataLoaderConfig(num_workers=-1)


if __name__ == "__main__":
    unittest.main()
