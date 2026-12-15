"""Pruebas del historial y la monitorización opcional."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

PARTE_3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PARTE_3))

from parte3.tracking import EpochMetrics, TensorBoardMonitor, TrainingHistory


def sample_metrics(epoch: int) -> EpochMetrics:
    return EpochMetrics(
        epoch=epoch,
        train_loss=1.0 / epoch,
        validation_loss=1.2 / epoch,
        train_accuracy=0.5,
        validation_accuracy=0.4,
        train_macro_f1=0.3,
        validation_macro_f1=0.2,
        learning_rate=1e-3,
    )


class TrainingHistoryTests(unittest.TestCase):
    def test_exports_history_and_figures(self) -> None:
        history = TrainingHistory()
        history.add(sample_metrics(1))
        history.add(sample_metrics(2))

        with tempfile.TemporaryDirectory() as temp_dir:
            outputs = history.export(Path(temp_dir))

            # El historial tabular debe quedar disponible para análisis posterior.
            self.assertTrue(outputs["history"].is_file())
            # La curva de error solicitada debe exportarse como imagen.
            self.assertTrue(outputs["loss_plot"].is_file())
            # La métrica principal también debe disponer de su propia curva.
            self.assertTrue(outputs["macro_f1_plot"].is_file())
            frame = pd.read_csv(outputs["history"])
            # La exportación debe mantener el orden temporal de las épocas.
            self.assertEqual(frame["epoch"].tolist(), [1, 2])

    def test_rejects_epochs_out_of_order(self) -> None:
        history = TrainingHistory()
        history.add(sample_metrics(2))

        # Registrar épocas hacia atrás haría ambiguas las curvas y checkpoints.
        with self.assertRaisesRegex(ValueError, "estrictamente creciente"):
            history.add(sample_metrics(1))

    def test_disabled_tensorboard_is_no_op(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            log_dir = Path(temp_dir) / "logs"
            with TensorBoardMonitor(log_dir, enabled=False) as monitor:
                monitor.log(sample_metrics(1))

            # Desactivar la interfaz no debe producir archivos ni efectos laterales.
            self.assertFalse(log_dir.exists())

    def test_enabled_tensorboard_writes_events(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            log_dir = Path(temp_dir) / "logs"
            with TensorBoardMonitor(log_dir, enabled=True) as monitor:
                monitor.log(sample_metrics(1))

            events = list(log_dir.glob("events.out.tfevents.*"))
            # Un run debe usar un único directorio de eventos con tags separados.
            self.assertTrue(events)
            accumulator = EventAccumulator(str(log_dir))
            accumulator.Reload()
            self.assertEqual(
                set(accumulator.Tags()["scalars"]),
                {
                    "loss/train",
                    "loss/validation",
                    "accuracy/train",
                    "accuracy/validation",
                    "macro_f1/train",
                    "macro_f1/validation",
                    "learning_rate",
                },
            )


if __name__ == "__main__":
    unittest.main()
