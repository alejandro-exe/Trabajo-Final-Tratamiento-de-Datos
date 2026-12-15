"""Historial, figuras y monitor web opcional para los entrenamientos."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Self

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
from torch.utils.tensorboard import SummaryWriter


@dataclass(frozen=True)
class EpochMetrics:
    """Métricas agregadas de train y validation para una época."""

    epoch: int
    train_loss: float
    validation_loss: float
    train_accuracy: float
    validation_accuracy: float
    train_macro_f1: float
    validation_macro_f1: float
    learning_rate: float

    def __post_init__(self) -> None:
        if self.epoch < 1:
            raise ValueError("epoch debe empezar en 1")

        numeric_values = {
            "train_loss": self.train_loss,
            "validation_loss": self.validation_loss,
            "train_accuracy": self.train_accuracy,
            "validation_accuracy": self.validation_accuracy,
            "train_macro_f1": self.train_macro_f1,
            "validation_macro_f1": self.validation_macro_f1,
            "learning_rate": self.learning_rate,
        }
        invalid = [name for name, value in numeric_values.items() if not math.isfinite(value)]
        if invalid:
            raise ValueError(f"Las métricas deben ser finitas: {invalid}")
        if self.train_loss < 0 or self.validation_loss < 0:
            raise ValueError("Las pérdidas no pueden ser negativas")
        for name in (
            "train_accuracy",
            "validation_accuracy",
            "train_macro_f1",
            "validation_macro_f1",
        ):
            value = numeric_values[name]
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} debe estar en el intervalo [0, 1]")
        if self.learning_rate < 0:
            raise ValueError("learning_rate no puede ser negativo")


class TrainingHistory:
    """Acumula una fila por época y exporta resultados reproducibles."""

    def __init__(self) -> None:
        self._records: list[EpochMetrics] = []

    @property
    def records(self) -> tuple[EpochMetrics, ...]:
        return tuple(self._records)

    def add(self, metrics: EpochMetrics) -> None:
        if self._records and metrics.epoch <= self._records[-1].epoch:
            raise ValueError("Las épocas deben registrarse en orden estrictamente creciente")
        self._records.append(metrics)

    def to_frame(self) -> pd.DataFrame:
        if not self._records:
            raise ValueError("No hay épocas registradas para exportar")
        return pd.DataFrame(asdict(record) for record in self._records)

    def export(self, output_dir: Path) -> dict[str, Path]:
        """Guarda CSV, curva de error y curva de macro-F1."""
        output_dir.mkdir(parents=True, exist_ok=True)
        frame = self.to_frame()

        history_path = output_dir / "history.csv"
        loss_path = output_dir / "error_por_epoca.png"
        macro_f1_path = output_dir / "macro_f1_por_epoca.png"

        frame.to_csv(history_path, index=False, encoding="utf-8")
        self._plot_lines(
            frame=frame,
            columns=("train_loss", "validation_loss"),
            labels=("Train", "Validation"),
            ylabel="Cross-entropy loss",
            title="Error por época",
            output_path=loss_path,
        )
        self._plot_lines(
            frame=frame,
            columns=("train_macro_f1", "validation_macro_f1"),
            labels=("Train", "Validation"),
            ylabel="Macro-F1",
            title="Macro-F1 por época",
            output_path=macro_f1_path,
        )

        return {
            "history": history_path,
            "loss_plot": loss_path,
            "macro_f1_plot": macro_f1_path,
        }

    @staticmethod
    def _plot_lines(
        frame: pd.DataFrame,
        columns: tuple[str, str],
        labels: tuple[str, str],
        ylabel: str,
        title: str,
        output_path: Path,
    ) -> None:
        figure, axis = plt.subplots(figsize=(8, 5))
        axis.plot(frame["epoch"], frame[columns[0]], marker="o", label=labels[0])
        axis.plot(frame["epoch"], frame[columns[1]], marker="o", label=labels[1])
        axis.set_xlabel("Época")
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(alpha=0.3)
        axis.legend()
        figure.tight_layout()
        figure.savefig(output_path, dpi=160)
        plt.close(figure)


class TensorBoardMonitor:
    """Publica métricas en TensorBoard; desactivado se comporta como no-op."""

    def __init__(self, log_dir: Path, enabled: bool = False) -> None:
        self.enabled = enabled
        self._writer = SummaryWriter(log_dir=str(log_dir)) if enabled else None

    def log(self, metrics: EpochMetrics) -> None:
        if self._writer is None:
            return

        self._writer.add_scalar("loss/train", metrics.train_loss, metrics.epoch)
        self._writer.add_scalar(
            "loss/validation",
            metrics.validation_loss,
            metrics.epoch,
        )
        self._writer.add_scalar(
            "accuracy/train",
            metrics.train_accuracy,
            metrics.epoch,
        )
        self._writer.add_scalar(
            "accuracy/validation",
            metrics.validation_accuracy,
            metrics.epoch,
        )
        self._writer.add_scalar(
            "macro_f1/train",
            metrics.train_macro_f1,
            metrics.epoch,
        )
        self._writer.add_scalar(
            "macro_f1/validation",
            metrics.validation_macro_f1,
            metrics.epoch,
        )
        self._writer.add_scalar(
            "learning_rate",
            metrics.learning_rate,
            metrics.epoch,
        )
        self._writer.flush()

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
