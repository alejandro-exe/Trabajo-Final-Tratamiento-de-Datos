"""Consolida historiales de la matriz Taguchi de Ruta C en un NPZ comprimido."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PART3_DIR = Path(__file__).resolve().parent.parent
SEARCH_DIR = PART3_DIR / "resultados_temporales" / "busquedas" / "ruta-c-taguchi-l9-v1"
SUMMARY_PATH = SEARCH_DIR / "resultados.csv"
HISTORY_ROOT = SEARCH_DIR / "runs"
OUTPUT_PATH = SEARCH_DIR / "historiales_taguchi_l9.npz"
README_PATH = SEARCH_DIR / "README_HISTORIALES.md"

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
        "search_name": "ruta-c-taguchi-l9-v1",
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
    _write_readme(metadata)
    print(f"NPZ exportado: {OUTPUT_PATH}")
    print(f"Runs: {num_runs}, épocas máximas: {max_epochs}")
    print(f"Documentación: {README_PATH}")


def _write_readme(metadata: dict[str, object]) -> None:
    README_PATH.write_text(
        f"""# Historiales Taguchi L9 · Ruta C

Este directorio contiene el historial consolidado de la búsqueda
`ruta-c-taguchi-l9-v1`:

```text
historiales_taguchi_l9.npz
```

El archivo se generó a partir de los `history.csv` individuales de los runs
correctos. Se utiliza `numpy.savez_compressed`, por lo que no se duplican los
historiales en CSV dentro del artefacto consolidado.

## Contenido

Todas las matrices de métricas tienen forma:

```text
(num_runs, max_epochs) = ({metadata['num_runs']}, {metadata['max_epochs']})
```

Las posiciones posteriores al último epoch de un run se rellenan con `NaN`.

| Clave | Significado |
|---|---|
| `epoch` | Época de cada posición. |
| `run_ids` | Identificador del entrenamiento. |
| `run_keys` | Clave estable configuración-semilla. |
| `matrix_rows` | Fila L9 original, de 1 a 9. |
| `learning_rate` | Learning rate de cada run. |
| `effective_batch_size` | Batch efectivo. |
| `epochs_config` | Número de épocas configurado. |
| `weight_decay` | Weight decay. |
| `seed` | Semilla. |
| `best_epoch` | Época con mejor validation macro-F1. |
| `best_validation_macro_f1` | Mejor macro-F1 de validation. |
| `train_loss` | Loss de train frente a época. |
| `validation_loss` | Loss de validation frente a época. |
| `train_macro_f1` | Macro-F1 de train frente a época. |
| `validation_macro_f1` | Macro-F1 de validation frente a época. |
| `metadata_json` | Metadatos del formato y de la búsqueda. |

## Importación

```python
import numpy as np

with np.load("historiales_taguchi_l9.npz") as data:
    run_ids = data["run_ids"]
    epochs = data["epoch"]
    validation_loss = data["validation_loss"]
    validation_macro_f1 = data["validation_macro_f1"]
```

La selección se realizó únicamente con `validation_macro_f1`. `MAX_LENGTH=512`
se mantuvo fijo y no fue un factor de la matriz.
""",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
