"""Consolida historiales de la matriz Taguchi de Ruta C en un NPZ comprimido."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PART3_DIR = Path(__file__).resolve().parent.parent
SEARCH_DIR = PART3_DIR / "resultados_temporales" / "busquedas" / "ruta-c-taguchi-l9-v2-epochs10"
SUMMARY_PATH = SEARCH_DIR / "resultados.csv"
HISTORY_ROOT = SEARCH_DIR / "runs"
OUTPUT_PATH = SEARCH_DIR / "historiales_taguchi_l9_v2.npz"

METRIC_COLUMNS = (
    "train_loss",
    "validation_loss",
    "train_macro_f1",
    "validation_macro_f1",
)


def main() -> None:
    """Lee los CSV por run y escribe una matriz densa con padding NaN."""
    summary = pd.read_csv(SUMMARY_PATH)
    summary = summary.loc[summary["status"] == "ok"].copy()
    summary = summary.sort_values("matrix_row").reset_index(drop=True)
    if summary.empty:
        raise RuntimeError(f"No hay runs correctos en {SUMMARY_PATH}")

    histories: list[pd.DataFrame] = []
    for run_id in summary["run_id"]:
        matches = list(HISTORY_ROOT.rglob(run_id + "/history.csv"))
        if len(matches) != 1:
            raise RuntimeError(
                f"Se esperaba exactamente un history.csv para {run_id}; "
                f"encontrados: {matches}"
            )
        histories.append(pd.read_csv(matches[0]))

    max_epochs = max(len(history) for history in histories)
    num_runs = len(histories)
    epoch = np.full((num_runs, max_epochs), np.nan, dtype=np.float32)
    metrics = {
        column: np.full((num_runs, max_epochs), np.nan, dtype=np.float32)
        for column in METRIC_COLUMNS
    }
    for run_index, history in enumerate(histories):
        length = len(history)
        epoch[run_index, :length] = history["epoch"].to_numpy(dtype=np.float32)
        for column in METRIC_COLUMNS:
            metrics[column][run_index, :length] = history[column].to_numpy(
                dtype=np.float32
            )

    metadata = {
        "format_version": 1,
        "route": "C",
        "search_name": "ruta-c-taguchi-l9-v2-epochs10",
        "label_level": 2,
        "max_length": 512,
        "selection_metric": "validation_macro_f1",
        "padding_value": "NaN",
        "num_runs": num_runs,
        "max_epochs": max_epochs,
        "source_summary": str(SUMMARY_PATH),
        "columns": list(METRIC_COLUMNS),
    }
    np.savez_compressed(
        OUTPUT_PATH,
        epoch=epoch,
        run_ids=summary["run_id"].to_numpy(dtype=str),
        run_keys=summary["run_key"].to_numpy(dtype=str),
        matrix_rows=summary["matrix_row"].to_numpy(dtype=np.int16),
        learning_rate=summary["learning_rate"].to_numpy(dtype=np.float64),
        effective_batch_size=summary["effective_batch_size"].to_numpy(dtype=np.int16),
        epochs_config=summary["epochs"].to_numpy(dtype=np.int16),
        weight_decay=summary["weight_decay"].to_numpy(dtype=np.float64),
        seed=summary["seed"].to_numpy(dtype=np.int64),
        best_epoch=summary["best_epoch"].to_numpy(dtype=np.int16),
        best_validation_macro_f1=summary["validation_macro_f1"].to_numpy(dtype=np.float64),
        train_loss=metrics["train_loss"],
        validation_loss=metrics["validation_loss"],
        train_macro_f1=metrics["train_macro_f1"],
        validation_macro_f1=metrics["validation_macro_f1"],
        metadata_json=np.array(json.dumps(metadata, ensure_ascii=False)),
    )
    print(f"NPZ exportado: {OUTPUT_PATH}")
    print(f"Runs: {num_runs}, épocas máximas: {max_epochs}")
    print("Formato documentado en doc/impl/EXPERIMENTOS_RUTA_C.md")


if __name__ == "__main__":
    main()
