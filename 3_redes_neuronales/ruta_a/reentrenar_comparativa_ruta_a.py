"""Reentrena los finalistas y consolida métricas y tiempos en formatos compactos."""

from __future__ import annotations

import platform
import sys
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
import torch
from torch.optim import Adam

PART3_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PART3_DIR.parent
if str(PART3_DIR) not in sys.path:
    sys.path.insert(0, str(PART3_DIR))

from parte3 import (
    ActivationName,
    ClassWeighting,
    DataLoaderConfig,
    LossConfig,
    RouteAData,
    TrainingConfig,
    build_classification_loss,
    build_route_a_dataloaders,
    build_route_a_mlp,
    load_word2vec_data,
    resolve_device,
    seed_everything,
    train_classifier,
)
from ruta_a.exportar_modelos_seleccionados_ruta_a import (
    SELECTED_MODELS,
    SelectedModel,
)

OUTPUT_DIR = PART3_DIR / "resultados" / "ruta_a" / "comparativa_reentrenada"
TEMP_RUNS_DIR = (
    PART3_DIR / "resultados_temporales" / "comparativa_reentrenada_ruta_a"
)
REFERENCE_PATH = PART3_DIR / "resultados" / "ruta_a" / "modelos_seleccionados.csv"
SUMMARY_PATH = OUTPUT_DIR / "resumen.csv.gz"
HISTORIES_PATH = OUTPUT_DIR / "historias_y_tiempos.npz"
SEEDS = (42, 7, 17, 73, 101, 137)
EPOCHS = 30
LABEL_LEVEL = 2
METRIC_NAMES = (
    "train_loss",
    "validation_loss",
    "train_accuracy",
    "validation_accuracy",
    "train_macro_f1",
    "validation_macro_f1",
    "learning_rate",
)


def _train_one(data: RouteAData, selected: SelectedModel, seed: int):
    seed_everything(seed)
    dataloaders = build_route_a_dataloaders(
        data,
        DataLoaderConfig(
            batch_size=selected.batch_size,
            num_workers=0,
            pin_memory=None,
            seed=seed,
        ),
    )
    model = build_route_a_mlp(
        data,
        hidden_dims=selected.hidden_dims,
        activation=cast("ActivationName", selected.activation),
        dropout=selected.dropout,
    )
    device = resolve_device("auto")
    loss_function, _ = build_classification_loss(
        train_labels=data.splits["train"].label_indices,
        num_classes=len(data.classes.classes),
        config=LossConfig(
            class_weighting=cast("ClassWeighting", selected.class_weighting)
        ),
        device=device,
    )
    optimizer = Adam(
        model.parameters(),
        lr=selected.learning_rate,
        weight_decay=selected.weight_decay,
    )
    run_key = f"cfg-{selected.config_key}-s{seed}"
    result = train_classifier(
        model=model,
        train_loader=dataloaders.loaders["train"],
        validation_loader=dataloaders.loaders["validation"],
        loss_function=loss_function,
        optimizer=optimizer,
        config=TrainingConfig(
            epochs=EPOCHS,
            run_id=run_key,
            output_dir=TEMP_RUNS_DIR,
            device="auto",
            seed=seed,
            tensorboard_enabled=False,
        ),
    )
    return model, result


def main() -> None:
    """Ejecuta 18 runs homogéneos y escribe un CSV gzip y un NPZ comprimido."""
    data = load_word2vec_data(project_root=PROJECT_ROOT, level=LABEL_LEVEL)
    reference = pd.read_csv(REFERENCE_PATH)
    reference_scores = {
        (str(config_key), int(seed)): float(macro_f1)
        for config_key, seed, macro_f1 in zip(
            reference["config_key"],
            reference["seed"],
            reference["validation_macro_f1"],
            strict=True,
        )
    }
    rows: list[dict[str, object]] = []
    run_keys: list[str] = []
    config_keys: list[str] = []
    seeds: list[int] = []
    histories: list[np.ndarray] = []
    epoch_times: list[np.ndarray] = []
    total = len(SELECTED_MODELS) * len(SEEDS)
    position = 0

    for selected in SELECTED_MODELS:
        for seed in SEEDS:
            position += 1
            run_key = f"cfg-{selected.config_key}-s{seed}"
            print(f"[{position}/{total}] {run_key} · 30 épocas")
            model, result = _train_one(data, selected, seed)
            records = result.history.records
            best = max(records, key=lambda item: item.validation_macro_f1)
            final = records[-1]
            matrix = np.asarray(
                [
                    [float(getattr(record, metric)) for metric in METRIC_NAMES]
                    for record in records
                ],
                dtype=np.float64,
            )
            reference_score = reference_scores[(selected.config_key, seed)]
            rows.append(
                {
                    "run_key": run_key,
                    "config_key": selected.config_key,
                    "seed": seed,
                    "epochs": EPOCHS,
                    "hidden_dims": "x".join(map(str, selected.hidden_dims)),
                    "activation": selected.activation,
                    "dropout": selected.dropout,
                    "class_weighting": selected.class_weighting,
                    "optimizer": "adam",
                    "learning_rate": selected.learning_rate,
                    "weight_decay": selected.weight_decay,
                    "batch_size": selected.batch_size,
                    "num_parameters": model.num_parameters,
                    "best_epoch": best.epoch,
                    "best_validation_loss": best.validation_loss,
                    "best_validation_accuracy": best.validation_accuracy,
                    "best_validation_macro_f1": best.validation_macro_f1,
                    "final_validation_loss": final.validation_loss,
                    "final_validation_accuracy": final.validation_accuracy,
                    "final_validation_macro_f1": final.validation_macro_f1,
                    "reference_best_validation_macro_f1": reference_score,
                    "macro_f1_delta_vs_reference": (
                        best.validation_macro_f1 - reference_score
                    ),
                    "total_seconds": result.total_seconds,
                    "mean_epoch_seconds": float(np.mean(result.epoch_seconds)),
                    "min_epoch_seconds": float(np.min(result.epoch_seconds)),
                    "max_epoch_seconds": float(np.max(result.epoch_seconds)),
                    "max_cuda_memory_bytes": result.max_cuda_memory_bytes,
                    "device": str(result.device),
                    "python": platform.python_version(),
                    "pytorch": str(torch.__version__),
                    "cuda": torch.version.cuda,
                }
            )
            run_keys.append(run_key)
            config_keys.append(selected.config_key)
            seeds.append(seed)
            histories.append(matrix)
            epoch_times.append(np.asarray(result.epoch_seconds, dtype=np.float64))
            print(
                f"macro-F1={best.validation_macro_f1:.6f} · "
                f"tiempo={result.total_seconds:.2f}s"
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(
        SUMMARY_PATH,
        index=False,
        encoding="utf-8",
        compression="gzip",
    )
    np.savez_compressed(
        HISTORIES_PATH,
        run_keys=np.asarray(run_keys, dtype=str),
        config_keys=np.asarray(config_keys, dtype=str),
        seeds=np.asarray(seeds, dtype=np.int64),
        epochs=np.arange(1, EPOCHS + 1, dtype=np.int64),
        metric_names=np.asarray(METRIC_NAMES, dtype=str),
        metrics=np.stack(histories),
        epoch_seconds=np.stack(epoch_times),
    )
    print(f"Resumen DataFrame: {SUMMARY_PATH}")
    print(f"Historias NPZ: {HISTORIES_PATH}")


if __name__ == "__main__":
    main()
