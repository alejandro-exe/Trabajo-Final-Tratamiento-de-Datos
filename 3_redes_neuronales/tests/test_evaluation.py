"""Pruebas del evaluador común de clasificadores."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

PARTE_3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PARTE_3))

from parte3.data import SplitData
from parte3.evaluation import evaluate_classifier
from parte3.loaders import VectorClassificationDataset


class ObservedClassifier(nn.Module):
    """Clasificador determinista que registra el contexto de cada forward."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 3, bias=False)
        self.forward_training_modes: list[bool] = []
        self.forward_grad_modes: list[bool] = []
        with torch.no_grad():
            self.linear.weight.copy_(
                torch.tensor(
                    [
                        [2.0, 0.0],
                        [0.0, 2.0],
                        [-1.0, -1.0],
                    ]
                )
            )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        self.forward_training_modes.append(self.training)
        self.forward_grad_modes.append(torch.is_grad_enabled())
        return self.linear(features)


def make_validation_split() -> SplitData:
    labels = np.asarray([0, 1, 0, 1], dtype=np.int64)
    codes = np.asarray(["A", "B", "A", "B"], dtype=str)
    return SplitData(
        name="validation",
        project_ids=np.asarray(["p0", "p1", "p2", "p3"], dtype=str),
        level1_codes=np.full(4, "L1", dtype=str),
        level2_codes=codes,
        label_codes=codes,
        label_indices=labels,
        features=np.asarray(
            [[2.0, 0.0], [0.0, 2.0], [1.0, 0.0], [0.0, 1.0]],
            dtype=np.float32,
        ),
    )


def make_loader(split: SplitData, batch_size: int = 2) -> DataLoader:
    return DataLoader(
        VectorClassificationDataset(split),
        batch_size=batch_size,
        shuffle=False,
    )


class EvaluationTests(unittest.TestCase):
    def test_evaluation_disables_training_and_gradients(self) -> None:
        model = ObservedClassifier()
        model.train()
        split = make_validation_split()

        result = evaluate_classifier(
            model,
            make_loader(split),
            nn.CrossEntropyLoss(),
            torch.device("cpu"),
        )

        # El evaluador debe forzar modo evaluación antes de cualquier forward.
        self.assertFalse(model.training)
        self.assertEqual(model.forward_training_modes, [False, False])
        # inference_mode debe impedir construir grafos en validation y test.
        self.assertEqual(model.forward_grad_modes, [False, False])
        # El modelo separa perfectamente las dos clases presentes.
        self.assertEqual(result.accuracy, 1.0)
        # Macro-F1 incluye la tercera clase canónica ausente y usa zero_division=0.
        self.assertAlmostEqual(result.macro_f1, 2.0 / 3.0)
        # Las salidas deben conservar trazabilidad hacia las filas originales.
        np.testing.assert_array_equal(result.row_indices, np.arange(4))
        self.assertEqual(result.logits.shape, (4, 3))

    def test_weighted_loss_is_independent_of_batch_size(self) -> None:
        split = make_validation_split()
        weighted_loss = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 7.0, 2.0]))

        batch_one = evaluate_classifier(
            ObservedClassifier(),
            make_loader(split, batch_size=1),
            weighted_loss,
            torch.device("cpu"),
        )
        full_batch = evaluate_classifier(
            ObservedClassifier(),
            make_loader(split, batch_size=len(split)),
            weighted_loss,
            torch.device("cpu"),
        )

        # La media ponderada global no debe cambiar con los batches.
        self.assertAlmostEqual(batch_one.loss, full_batch.loss, places=7)

    def test_empty_loader_is_rejected(self) -> None:
        split = make_validation_split()
        empty = torch.utils.data.Subset(VectorClassificationDataset(split), [])

        # Una métrica sobre cero ejemplos sería inválida.
        with self.assertRaisesRegex(ValueError, "vacío"):
            evaluate_classifier(
                ObservedClassifier(),
                DataLoader(empty, batch_size=2),
                nn.CrossEntropyLoss(),
                torch.device("cpu"),
            )


if __name__ == "__main__":
    unittest.main()
