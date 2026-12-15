
"""Pruebas de parada temprana y checkpoints atómicos."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.optim import AdamW

PARTE_3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PARTE_3))

from parte3.checkpointing import (
    EarlyStopping,
    load_route_a_model_checkpoint,
    restore_checkpoint,
    save_checkpoint_atomic,
)
from parte3.model import MLPClassifier, MLPConfig


class EarlyStoppingAndCheckpointTests(unittest.TestCase):
    def test_early_stopping_uses_macro_f1_patience_and_min_delta(self) -> None:
        stopping = EarlyStopping(patience=2, min_delta=0.01)

        first = stopping.update(0.50, epoch=1)
        too_small = stopping.update(0.505, epoch=2)
        stop = stopping.update(0.49, epoch=3)

        # La primera observación siempre establece el mejor checkpoint.
        self.assertTrue(first.improved)
        # Una subida menor o igual al margen no cuenta como mejora.
        self.assertFalse(too_small.improved)
        # Dos épocas consecutivas sin mejora deben agotar la paciencia.
        self.assertTrue(stop.should_stop)
        self.assertEqual(stop.best_epoch, 1)
        self.assertEqual(stop.best_score, 0.50)

    def test_load_route_a_model_reconstructs_architecture(self) -> None:
        torch.manual_seed(11)
        model_config = MLPConfig(
            input_dim=2,
            num_classes=3,
            hidden_dims=(5,),
            activation="gelu",
            dropout=0.2,
        )
        model = MLPClassifier(model_config)
        optimizer = AdamW(model.parameters(), lr=1e-3)
        features = torch.tensor([[1.0, 2.0], [-1.0, 0.5]])
        model.eval()
        with torch.inference_mode():
            expected_logits = model(features).clone()

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "best_model.pt"
            save_checkpoint_atomic(
                checkpoint,
                model,
                optimizer,
                epoch=3,
                validation_macro_f1=0.57,
                classes=("A", "B", "C"),
                config={
                    "route": "A",
                    "model": model_config.to_dict(),
                    "seed": 11,
                },
            )

            loaded = load_route_a_model_checkpoint(
                checkpoint,
                expected_classes=("A", "B", "C"),
            )
            with torch.inference_mode():
                restored_logits = loaded.model(features)

        torch.testing.assert_close(restored_logits, expected_logits, rtol=0.0, atol=0.0)
        self.assertFalse(loaded.model.training)
        self.assertEqual(loaded.model.config, model_config)
        self.assertEqual(loaded.metadata.epoch, 3)
        self.assertEqual(loaded.metadata.config["seed"], 11)

    def test_checkpoint_restores_identical_logits_and_metadata(self) -> None:
        torch.manual_seed(7)
        config = MLPConfig(input_dim=2, num_classes=3, hidden_dims=(4,), dropout=0.0)
        model = MLPClassifier(config)
        optimizer = AdamW(model.parameters(), lr=1e-3)
        features = torch.tensor([[1.0, 2.0], [-1.0, 0.5]])
        labels = torch.tensor([0, 2])
        loss = nn.CrossEntropyLoss()(model(features), labels)
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        saved_optimizer_tensors = [
            value.clone()
            for state in optimizer.state.values()
            for value in state.values()
            if isinstance(value, torch.Tensor)
        ]
        model.eval()
        with torch.inference_mode():
            expected_logits = model(features).clone()

        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "best_model.pt"
            save_checkpoint_atomic(
                checkpoint,
                model,
                optimizer,
                epoch=4,
                validation_macro_f1=0.61,
                classes=("A", "B", "C"),
                config=config.to_dict(),
            )
            save_checkpoint_atomic(
                checkpoint,
                model,
                optimizer,
                epoch=5,
                validation_macro_f1=0.62,
                classes=("A", "B", "C"),
                config=config.to_dict(),
            )
            # Reemplazar el checkpoint no debe dejar temporales residuales.
            self.assertEqual(
                [path.name for path in checkpoint.parent.iterdir()],
                ["best_model.pt"],
            )

            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.add_(10.0)
                for state in optimizer.state.values():
                    for value in state.values():
                        if isinstance(value, torch.Tensor):
                            value.zero_()
            metadata = restore_checkpoint(
                checkpoint,
                model,
                optimizer,
                expected_classes=("A", "B", "C"),
            )
            model.eval()
            with torch.inference_mode():
                restored_logits = model(features)

        # Restaurar el estado debe reproducir exactamente sus logits.
        torch.testing.assert_close(restored_logits, expected_logits, rtol=0.0, atol=0.0)
        restored_optimizer_tensors = [
            value
            for state in optimizer.state.values()
            for value in state.values()
            if isinstance(value, torch.Tensor)
        ]
        for restored, expected in zip(
            restored_optimizer_tensors,
            saved_optimizer_tensors,
            strict=True,
        ):
            torch.testing.assert_close(restored, expected, rtol=0.0, atol=0.0)
        # Los metadatos deben viajar con los pesos.
        self.assertEqual(metadata.epoch, 5)
        self.assertEqual(metadata.validation_macro_f1, 0.62)
        self.assertEqual(metadata.classes, ("A", "B", "C"))
        self.assertEqual(metadata.config["input_dim"], 2)


if __name__ == "__main__":
    unittest.main()
