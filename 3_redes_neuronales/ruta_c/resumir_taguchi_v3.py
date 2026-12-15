"""Consolida los runs completos de v3 y genera resumen y figura temporal."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt

PART3 = Path(__file__).resolve().parent.parent
NAME = "ruta-c-taguchi-l9-v3-bs32"
SEARCH_DIR = PART3 / "resultados_temporales" / "busquedas" / NAME
RUNS_DIR = PART3 / "resultados" / "ruta_c" / "busquedas" / NAME
NPZ_PATH = SEARCH_DIR / "historiales_taguchi_l9_v3.npz"
PNG_PATH = SEARCH_DIR / "historiales_taguchi_l9_v3.png"
BEST_PATH = SEARCH_DIR / "mejor_configuracion_taguchi_v3.json"
METRICS = ("train_loss", "validation_loss", "train_macro_f1", "validation_macro_f1")


def main() -> None:
    summary = pd.read_csv(SEARCH_DIR / "resultados.csv").sort_values("matrix_row")
    successful = summary.loc[summary["status"] == "ok"].copy()
    if successful.empty:
        raise RuntimeError("No existen runs completados para exportar")
    if successful["matrix_row"].duplicated().any():
        raise ValueError("Hay filas completadas duplicadas; revisar reintentos antes de exportar")
    failed = sorted(set(range(1, 10)) - set(successful["matrix_row"].astype(int)))

    histories: list[pd.DataFrame] = []
    for run_id, expected_epochs in zip(
        successful["run_id"], successful["epochs"], strict=True
    ):
        path = RUNS_DIR / "runs" / str(run_id) / "history.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Falta el historial del run completado: {run_id}")
        history = pd.read_csv(path)
        if len(history) != int(expected_epochs) or list(history["epoch"]) != list(
            range(1, int(expected_epochs) + 1)
        ):
            raise ValueError(f"Historial incompleto o desordenado: {path}")
        histories.append(history)

    n_runs = len(histories)
    max_epochs = max(len(history) for history in histories)
    epoch = np.full((n_runs, max_epochs), np.nan, dtype=np.float32)
    curves = {
        name: np.full((n_runs, max_epochs), np.nan, dtype=np.float32)
        for name in METRICS
    }
    for index, history in enumerate(histories):
        length = len(history)
        epoch[index, :length] = history["epoch"].to_numpy(dtype=np.float32)
        for name in METRICS:
            curves[name][index, :length] = history[name].to_numpy(dtype=np.float32)

    metadata = {
        "format_version": 1,
        "route": "C",
        "search_name": NAME,
        "label_level": 2,
        "max_length": 512,
        "selection_metric": "validation_macro_f1",
        "padding_value": "NaN",
        "num_runs": n_runs,
        "max_epochs": max_epochs,
        "excluded_matrix_rows": failed,
        "source_summary": str(SEARCH_DIR / "resultados.csv"),
        "columns": list(METRICS),
    }
    np.savez_compressed(
        NPZ_PATH,
        epoch=epoch,
        run_ids=successful["run_id"].to_numpy(dtype=str),
        run_keys=successful["run_key"].to_numpy(dtype=str),
        matrix_rows=successful["matrix_row"].to_numpy(dtype=np.int16),
        learning_rate=successful["learning_rate"].to_numpy(dtype=np.float64),
        effective_batch_size=successful["effective_batch_size"].to_numpy(dtype=np.int16),
        epochs_config=successful["epochs"].to_numpy(dtype=np.int16),
        weight_decay=successful["weight_decay"].to_numpy(dtype=np.float64),
        seed=successful["seed"].to_numpy(dtype=np.int64),
        best_epoch=successful["best_epoch"].to_numpy(dtype=np.int16),
        best_validation_macro_f1=successful["validation_macro_f1"].to_numpy(dtype=np.float64),
        batch_size=successful["batch_size"].to_numpy(dtype=np.int16),
        gradient_accumulation_steps=successful["gradient_accumulation_steps"].to_numpy(dtype=np.int16),
        max_grad_norm=successful["max_grad_norm"].to_numpy(dtype=np.float32),
        train_loss=curves["train_loss"],
        validation_loss=curves["validation_loss"],
        train_macro_f1=curves["train_macro_f1"],
        validation_macro_f1=curves["validation_macro_f1"],
        metadata_json=np.array(json.dumps(metadata, ensure_ascii=False)),
    )

    best = successful.sort_values("validation_macro_f1", ascending=False).iloc[0]
    checkpoint = RUNS_DIR / "checkpoints" / str(best["run_id"]) / "best_checkpoint"
    best_info = {
        "status": "mejor_run_completado_de_taguchi_v3",
        "selection_split": "validation",
        "search_name": NAME,
        "completed_runs": n_runs,
        "excluded_matrix_rows": failed,
        "matrix_row": int(best["matrix_row"]),
        "run_id": str(best["run_id"]),
        "learning_rate": float(best["learning_rate"]),
        "weight_decay": float(best["weight_decay"]),
        "max_grad_norm": float(best["max_grad_norm"]),
        "batch_size": int(best["batch_size"]),
        "gradient_accumulation_steps": int(best["gradient_accumulation_steps"]),
        "effective_batch_size": int(best["effective_batch_size"]),
        "epochs": int(best["epochs"]),
        "best_epoch": int(best["best_epoch"]),
        "max_length": int(best["max_length"]),
        "seed": int(best["seed"]),
        "validation_loss": float(best["validation_loss"]),
        "validation_accuracy": float(best["validation_accuracy"]),
        "validation_macro_f1": float(best["validation_macro_f1"]),
        "train_macro_f1_at_best": float(best["train_macro_f1_at_best"]),
        "checkpoint": (
            str(checkpoint.relative_to(PART3.parent)).replace("\\", "/")
            if (checkpoint / "checkpoint_metadata.json").is_file() else None
        ),
    }
    BEST_PATH.write_text(
        json.dumps(best_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    fig, axes = plt.subplots(2, 1, figsize=(13, 10), sharex=True)
    colors = plt.get_cmap("tab10")(np.linspace(0, 1, n_runs))
    for index, (matrix_row, color) in enumerate(
        zip(successful["matrix_row"], colors, strict=True)
    ):
        valid = np.isfinite(epoch[index])
        label = f"L9-{int(matrix_row)}"
        for axis, train_key, validation_key in (
            (axes[0], "train_loss", "validation_loss"),
            (axes[1], "train_macro_f1", "validation_macro_f1"),
        ):
            axis.plot(
                epoch[index, valid], curves[train_key][index, valid],
                color=color, marker="o", label=f"{label} · train",
            )
            axis.plot(
                epoch[index, valid], curves[validation_key][index, valid],
                color=color, linestyle="--", marker="x", label=f"{label} · validation",
            )
    axes[0].set_ylabel("Cross-entropy loss")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_xlabel("Época")
    for axis in axes:
        axis.grid(alpha=0.3)
        axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize="small")
    fig.suptitle(
        f"Ruta C · Taguchi v3 · batch físico 32 · {n_runs}/9 runs completos "
        f"(excluidos: {failed})"
    )
    fig.tight_layout(rect=(0, 0, 0.8, 0.97))
    fig.savefig(PNG_PATH, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Historiales: {NPZ_PATH} ({n_runs}, {max_epochs})")
    print(f"Figura: {PNG_PATH}")
    print(f"Mejor run: {BEST_PATH} · macro-F1={best_info['validation_macro_f1']:.6f}")
    print(f"Filas sin run completo: {failed}")


if __name__ == "__main__":
    main()
