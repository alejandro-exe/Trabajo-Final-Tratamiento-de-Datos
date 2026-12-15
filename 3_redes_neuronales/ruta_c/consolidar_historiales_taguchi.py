"""Une las tres matrices Taguchi sin mezclar sus filas homónimas."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PART3 = Path(__file__).resolve().parent.parent
ROOT = PART3 / "resultados_temporales" / "busquedas"
SOURCES = (
    ("ruta-c-taguchi-l9-v1", "historiales_taguchi_l9.npz"),
    ("ruta-c-taguchi-l9-v2-epochs10", "historiales_taguchi_l9_v2.npz"),
    ("ruta-c-taguchi-l9-v3-bs32", "historiales_taguchi_l9_v3.npz"),
)
OUTPUT = ROOT / SOURCES[1][0]
CURVES = ("epoch", "train_loss", "validation_loss", "train_macro_f1", "validation_macro_f1")
FIELDS = (
    "run_ids", "run_keys", "matrix_rows", "learning_rate", "effective_batch_size",
    "epochs_config", "weight_decay", "seed", "best_epoch", "best_validation_macro_f1",
)


def main() -> None:
    groups: list[dict[str, np.ndarray]] = []
    summaries: list[pd.DataFrame] = []
    excluded: dict[str, list[int]] = {}
    for order, (name, filename) in enumerate(SOURCES, start=1):
        directory = ROOT / name
        summary = pd.read_csv(directory / "resultados.csv")
        ok = summary.loc[summary["status"] == "ok"].sort_values("matrix_row")
        if ok.empty or ok["matrix_row"].duplicated().any():
            raise ValueError(f"Resumen sin runs válidos o con filas repetidas: {name}")
        excluded[name] = sorted(set(range(1, 10)) - set(ok["matrix_row"].astype(int)))
        with np.load(directory / filename, allow_pickle=False) as archive:
            group = {key: archive[key].copy() for key in (*CURVES, *FIELDS)}
        rows = ok["matrix_row"].to_numpy(dtype=np.int16)
        if not np.array_equal(group["matrix_rows"], rows) or not np.array_equal(
            group["run_ids"], ok["run_id"].to_numpy(dtype=str)
        ):
            raise ValueError(f"El NPZ no coincide con los runs completados: {name}")
        if not np.allclose(
            group["best_validation_macro_f1"], ok["validation_macro_f1"], rtol=0, atol=1e-9
        ):
            raise ValueError(f"Las métricas del NPZ no coinciden con el resumen: {name}")
        if any(group[key].shape[0] != len(ok) for key in (*CURVES, *FIELDS)):
            raise ValueError(f"Longitud inconsistente en {name}")
        if any(group[key].shape != group["epoch"].shape for key in CURVES):
            raise ValueError(f"Curvas de dimensiones inconsistentes en {name}")
        group["search_order"] = np.full(len(ok), order, dtype=np.int8)
        group["search_names"] = np.full(len(ok), name)
        group["batch_size"] = ok["batch_size"].to_numpy(dtype=np.int16)
        group["gradient_accumulation_steps"] = ok[
            "gradient_accumulation_steps"
        ].to_numpy(dtype=np.int16)
        group["max_grad_norm"] = (
            ok["max_grad_norm"].to_numpy(dtype=np.float32)
            if "max_grad_norm" in ok else np.full(len(ok), np.nan, dtype=np.float32)
        )
        groups.append(group)
        summaries.append(ok.assign(search_order=order, search_name=name))

    max_epochs = max(group["epoch"].shape[1] for group in groups)
    combined = {
        key: np.concatenate([group[key] for group in groups])
        for key in (*FIELDS, "search_order", "search_names", "batch_size",
                    "gradient_accumulation_steps", "max_grad_norm")
    }
    for key in CURVES:
        combined[key] = np.concatenate([
            np.pad(group[key], ((0, 0), (0, max_epochs - group[key].shape[1])),
                   constant_values=np.nan)
            for group in groups
        ])
    combined["metadata_json"] = np.array(json.dumps({
        "format_version": 1,
        "route": "C",
        "selection_metric": "validation_macro_f1",
        "search_order": {str(i): name for i, (name, _) in enumerate(SOURCES, 1)},
        "excluded_matrix_rows": excluded,
        "num_runs": len(combined["run_ids"]),
        "max_epochs": max_epochs,
        "padding_value": "NaN",
        "missing_max_grad_norm": "NaN (v1 y v2 no registraron clipping)",
        "columns": list(CURVES),
    }, ensure_ascii=False))
    np.savez_compressed(
            OUTPUT / "historiales_taguchi_l9_consolidados.npz", allow_pickle=False, **combined
        )

    summary = pd.concat(summaries, ignore_index=True)
    best = summary.loc[summary["validation_macro_f1"].idxmax()]
    source_best_files = (
        "mejor_configuracion_taguchi.json",
        "mejor_configuracion_taguchi_v2.json",
        "mejor_configuracion_taguchi_v3.json",
    )
    source_best = json.loads(
        (ROOT / str(best["search_name"]) / source_best_files[int(best["search_order"]) - 1])
        .read_text(encoding="utf-8")
    )
    if (source_best["run_id"] != best["run_id"] or
            not np.isclose(source_best["validation_macro_f1"], best["validation_macro_f1"])):
        raise ValueError("El ganador global no coincide con el ganador de su matriz")
    result = {
        **source_best,
        "status": "mejor_configuracion_de_las_tres_matrices_taguchi",
        "selection_split": "validation",
        "search_order": int(best["search_order"]),
        "search_name": str(best["search_name"]),
        "completed_runs_compared": len(summary),
        "excluded_matrix_rows": excluded,
    }
    exported = PART3 / "resultados" / "ruta_c" / "modelo_final_v2_l9_7"
    if exported.is_dir():
        exported_metadata = json.loads(
            (exported / "checkpoint_metadata.json").read_text(encoding="utf-8")
        )
        if exported_metadata["config"]["run_id"] == best["run_id"]:
            result["checkpoint"] = str(exported.relative_to(PART3.parent)).replace("\\", "/")
    if not (PART3.parent / result["checkpoint"]).is_dir():
        raise FileNotFoundError(f"No existe el checkpoint del ganador: {result['checkpoint']}")
    (OUTPUT / "mejor_configuracion_taguchi_global.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Historiales consolidados: {len(summary)} runs, {max_epochs} épocas; {OUTPUT}")
    print(f"Mejor validation macro-F1: matriz {int(best['search_order'])}, "
          f"L9-{int(best['matrix_row'])}, {best['validation_macro_f1']:.6f}")


if __name__ == "__main__":
    main()
