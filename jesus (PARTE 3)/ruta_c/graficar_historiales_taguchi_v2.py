"""Genera una figura temporal con todos los historiales Taguchi de Ruta C."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt

PART3_DIR = Path(__file__).resolve().parent.parent
SEARCH_DIR = PART3_DIR / "resultados_temporales" / "busquedas" / "ruta-c-taguchi-l9-v2-epochs10"
INPUT_PATH = SEARCH_DIR / "historiales_taguchi_l9_v2.npz"
OUTPUT_PATH = SEARCH_DIR / "historiales_taguchi_l9_v2.png"


def main() -> None:
    """Carga el NPZ y dibuja train y validation para todos los runs."""
    with np.load(INPUT_PATH) as data:
        epochs = data["epoch"]
        run_ids = data["run_ids"]
        matrix_rows = data["matrix_rows"]
        train_loss = data["train_loss"]
        validation_loss = data["validation_loss"]
        train_macro_f1 = data["train_macro_f1"]
        validation_macro_f1 = data["validation_macro_f1"]

    figure, axes = plt.subplots(2, 1, figsize=(16, 12), sharex=True)
    colors = plt.get_cmap("tab10")(np.linspace(0, 1, len(run_ids)))

    for index, (run_id, matrix_row, color) in enumerate(
        zip(run_ids, matrix_rows, colors, strict=True)
    ):
        valid = np.isfinite(epochs[index])
        label = f"L9-{int(matrix_row)} · {run_id}"
        axes[0].plot(
            epochs[index, valid],
            train_loss[index, valid],
            color=color,
            linestyle="-",
            marker="o",
            label=f"{label} · train",
        )
        axes[0].plot(
            epochs[index, valid],
            validation_loss[index, valid],
            color=color,
            linestyle="--",
            marker="x",
            label=f"{label} · validation",
        )
        axes[1].plot(
            epochs[index, valid],
            train_macro_f1[index, valid],
            color=color,
            linestyle="-",
            marker="o",
            label=f"{label} · train",
        )
        axes[1].plot(
            epochs[index, valid],
            validation_macro_f1[index, valid],
            color=color,
            linestyle="--",
            marker="x",
            label=f"{label} · validation",
        )

    axes[0].set_title("Ruta C · loss por época · matriz Taguchi L9")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[1].set_title("Ruta C · macro-F1 por época · matriz Taguchi L9")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Macro-F1")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend(
            loc="upper left",
            bbox_to_anchor=(1.01, 1.0),
            fontsize="x-small",
            frameon=True,
        )

    figure.suptitle(
        "Todas las configuraciones v2 · 10 épocas · MAX_LENGTH=512 · nivel 2",
        fontsize=14,
    )
    figure.tight_layout(rect=(0, 0, 0.78, 0.97))
    figure.savefig(OUTPUT_PATH, dpi=160, bbox_inches="tight")
    plt.close(figure)
    print(f"PNG exportado: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
