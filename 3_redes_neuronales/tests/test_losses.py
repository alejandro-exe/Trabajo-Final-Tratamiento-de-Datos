# ruff: noqa: I001
"""Pruebas de CrossEntropyLoss y ponderación calculada con train."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


PARTE_3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PARTE_3))

from parte3.losses import (
    BALANCED_FORMULA,
    LossConfig,
    build_classification_loss,
    compute_balanced_class_weights,
)


class ClassificationLossTests(unittest.TestCase):
    def test_unweighted_loss_matches_pytorch_cross_entropy(self) -> None:
        labels_np = np.array([0, 1, 0], dtype=np.int64)
        criterion, info = build_classification_loss(
            labels_np,
            num_classes=2,
            config=LossConfig(class_weighting="none"),
            device=torch.device("cpu"),
        )
        logits = torch.tensor([[2.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        labels = torch.from_numpy(labels_np)

        # La configuración base debe coincidir con CrossEntropyLoss estándar.
        torch.testing.assert_close(criterion(logits, labels), F.cross_entropy(logits, labels))
        # Sin ponderación se registran soportes, pero no pesos ni fórmula.
        self.assertEqual(info.counts, (2, 1))
        self.assertIsNone(info.weights)
        self.assertIsNone(info.formula)

    def test_balanced_weights_follow_documented_formula(self) -> None:
        labels = np.array([0, 0, 0, 1], dtype=np.int64)
        weights, counts = compute_balanced_class_weights(labels, num_classes=2)

        # La clase minoritaria debe recibir un peso mayor.
        np.testing.assert_allclose(weights, np.array([2 / 3, 2], dtype=np.float32))
        # Los soportes se conservan en el mismo orden que los logits.
        np.testing.assert_array_equal(counts, np.array([3, 1], dtype=np.int64))

        _, info = build_classification_loss(
            labels,
            num_classes=2,
            config=LossConfig(class_weighting="balanced"),
            device=torch.device("cpu"),
        )
        # La configuración exportable debe indicar cómo se obtuvieron los pesos.
        self.assertEqual(info.formula, BALANCED_FORMULA)

    def test_missing_train_class_is_rejected_for_balancing(self) -> None:
        labels = np.array([0, 0, 0], dtype=np.int64)

        # No se puede calcular un peso finito para una clase sin soporte en train.
        with self.assertRaisesRegex(ValueError, "clases sin ejemplos"):
            compute_balanced_class_weights(labels, num_classes=2)

    def test_out_of_range_labels_are_rejected(self) -> None:
        labels = np.array([0, 2], dtype=np.int64)

        # Un índice fuera de la capa de salida indica un mapa de clases incoherente.
        with self.assertRaisesRegex(ValueError, "fuera del rango"):
            build_classification_loss(
                labels,
                num_classes=2,
                config=LossConfig(),
                device=torch.device("cpu"),
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA no está disponible")
    def test_weighted_loss_and_backward_run_on_cuda(self) -> None:
        train_labels = np.array([0, 0, 0, 1], dtype=np.int64)
        criterion, _ = build_classification_loss(
            train_labels,
            num_classes=2,
            config=LossConfig(class_weighting="balanced"),
            device=torch.device("cuda"),
        )
        logits = torch.randn(4, 2, device="cuda", requires_grad=True)
        labels = torch.tensor([0, 1, 0, 1], device="cuda")

        loss = criterion(logits, labels)
        loss.backward()
        torch.cuda.synchronize()

        # Pérdida, pesos y gradientes deben permanecer en la GPU.
        self.assertEqual(loss.device.type, "cuda")
        weight = criterion.weight
        self.assertIsNotNone(weight)
        if weight is None:
            self.fail("La pérdida balanceada no contiene pesos")
        self.assertEqual(weight.device.type, "cuda")
        gradient = logits.grad
        self.assertIsNotNone(gradient)
        if gradient is None:
            self.fail("Los logits no recibieron gradiente")
        self.assertTrue(torch.isfinite(gradient).all())


if __name__ == "__main__":
    unittest.main()
