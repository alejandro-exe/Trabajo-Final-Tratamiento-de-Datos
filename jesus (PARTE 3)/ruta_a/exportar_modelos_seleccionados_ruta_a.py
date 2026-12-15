"""Exporta explícitamente los modelos de Ruta A seleccionados manualmente."""

from __future__ import annotations

import csv
import platform
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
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
    build_route_a_run_id,
    evaluate_classifier,
    export_evaluation_artifacts,
    load_route_a_model_checkpoint,
    load_word2vec_data,
    resolve_device,
    save_checkpoint_atomic,
    seed_everything,
    train_classifier,
)

TEMP_RUNS_DIR = (
    PART3_DIR / "resultados_temporales" / "exportacion_modelos_seleccionados"
)
FIXED_OUTPUT_DIR = PART3_DIR / "resultados" / "ruta_a" / "finalistas_grid_v1"
MULTISEED_OUTPUT_DIR = (
    PART3_DIR / "resultados" / "ruta_a" / "robustez_semillas" / "modelos"
)
MANIFEST_PATH = (
    PART3_DIR / "resultados" / "ruta_a" / "modelos_seleccionados.csv"
)
LABEL_LEVEL = 2


@dataclass(frozen=True)
class SelectedModel:
    """Configuración y épocas seleccionadas después de revisar validation."""

    config_key: str
    hidden_dims: tuple[int, ...]
    activation: str
    dropout: float
    class_weighting: str
    learning_rate: float
    weight_decay: float
    batch_size: int
    selected_epochs: dict[int, int]


SELECTED_MODELS = (
    SelectedModel(
        config_key="5c7b893d22db3bd7",
        hidden_dims=(256,),
        activation="leaky_relu",
        dropout=0.3,
        class_weighting="balanced",
        learning_rate=1e-3,
        weight_decay=0.0,
        batch_size=512,
        selected_epochs={42: 27, 7: 27, 17: 20, 73: 28, 101: 29, 137: 23},
    ),
    SelectedModel(
        config_key="b04da2c8cae07856",
        hidden_dims=(256,),
        activation="relu",
        dropout=0.1,
        class_weighting="balanced",
        learning_rate=1e-3,
        weight_decay=0.0,
        batch_size=512,
        selected_epochs={42: 26, 7: 20, 17: 21, 73: 28, 101: 29, 137: 29},
    ),
    SelectedModel(
        config_key="7d439288b9539b7e",
        hidden_dims=(128,),
        activation="leaky_relu",
        dropout=0.3,
        class_weighting="none",
        learning_rate=1e-3,
        weight_decay=0.0,
        batch_size=256,
        selected_epochs={42: 27, 7: 28, 17: 19, 73: 29, 101: 24, 137: 26},
    ),
)


def _checkpoint_config(
    selected: SelectedModel,
    data: RouteAData,
    *,
    seed: int,
    epochs: int,
    run_id: str,
) -> dict[str, object]:
    model_config = {
        "input_dim": data.input_dim,
        "num_classes": len(data.classes.classes),
        "hidden_dims": list(selected.hidden_dims),
        "activation": selected.activation,
        "dropout": selected.dropout,
    }
    return {
        "route": "A",
        "label_level": LABEL_LEVEL,
        "config_key": selected.config_key,
        "run_id": run_id,
        "model": model_config,
        "representation": {
            "type": "fixed_word2vec",
            "input_dim": data.input_dim,
        },
        "loss": {"class_weighting": selected.class_weighting},
        "optimizer": {
            "name": "adam",
            "learning_rate": selected.learning_rate,
            "weight_decay": selected.weight_decay,
        },
        "training": {
            "batch_size": selected.batch_size,
            "epochs": epochs,
            "seed": seed,
            "selection": "manual_best_validation_macro_f1",
        },
        "environment": {
            "python": platform.python_version(),
            "pytorch": str(torch.__version__),
            "cuda": torch.version.cuda,
        },
    }


def _checkpoint_path(
    selected: SelectedModel,
    *,
    seed: int,
    epochs: int,
) -> tuple[Path, str]:
    artifact_id = f"cfg-{selected.config_key}-s{seed}-best-e{epochs}"
    if seed == 42:
        return FIXED_OUTPUT_DIR / artifact_id / "best_model.pt", artifact_id
    return MULTISEED_OUTPUT_DIR / artifact_id / "best_model.pt", artifact_id


def _export_one(
    data: RouteAData,
    selected: SelectedModel,
    *,
    seed: int,
    epochs: int,
) -> dict[str, object]:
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
    run_id = build_route_a_run_id(
        level=LABEL_LEVEL,
        hidden_dims=selected.hidden_dims,
        activation=selected.activation,
        dropout=selected.dropout,
        class_weighting=selected.class_weighting,
        optimizer_name="adam",
        learning_rate=selected.learning_rate,
        weight_decay=selected.weight_decay,
        batch_size=selected.batch_size,
        epochs=epochs,
        seed=seed,
    )
    result = train_classifier(
        model=model,
        train_loader=dataloaders.loaders["train"],
        validation_loader=dataloaders.loaders["validation"],
        loss_function=loss_function,
        optimizer=optimizer,
        config=TrainingConfig(
            epochs=epochs,
            run_id=run_id,
            storage_id=f"cfg-{selected.config_key}-s{seed}-e{epochs}",
            output_dir=TEMP_RUNS_DIR,
            device="auto",
            seed=seed,
            tensorboard_enabled=False,
        ),
    )

    checkpoint_path, artifact_id = _checkpoint_path(
        selected,
        seed=seed,
        epochs=epochs,
    )
    checkpoint_config = _checkpoint_config(
        selected,
        data,
        seed=seed,
        epochs=epochs,
        run_id=run_id,
    )
    save_checkpoint_atomic(
        path=checkpoint_path,
        model=model,
        optimizer=optimizer,
        epoch=epochs,
        validation_macro_f1=result.final_validation.macro_f1,
        classes=data.classes.classes,
        config=checkpoint_config,
    )

    loaded = load_route_a_model_checkpoint(
        checkpoint_path,
        map_location=device,
        expected_classes=data.classes.classes,
    )
    restored = evaluate_classifier(
        model=loaded.model,
        loader=dataloaders.loaders["validation"],
        loss_function=loss_function,
        device=device,
    )
    np.testing.assert_array_equal(restored.logits, result.final_validation.logits)
    if restored.macro_f1 != result.final_validation.macro_f1:
        raise RuntimeError("El modelo restaurado no reproduce el macro-F1 exportado")

    if seed == 42:
        export_evaluation_artifacts(
            output_dir=FIXED_OUTPUT_DIR,
            run_id=artifact_id,
            split=data.splits["validation"],
            classes=data.classes,
            result=restored,
            checkpoint_source=checkpoint_path,
        )

    return {
        "source_phase": "fixed_seed" if seed == 42 else "multiseed",
        "config_key": selected.config_key,
        "artifact_id": artifact_id,
        "run_id": run_id,
        "seed": seed,
        "selected_epoch": epochs,
        "hidden_dims": "x".join(map(str, selected.hidden_dims)),
        "activation": selected.activation,
        "dropout": selected.dropout,
        "class_weighting": selected.class_weighting,
        "optimizer": "adam",
        "learning_rate": selected.learning_rate,
        "weight_decay": selected.weight_decay,
        "batch_size": selected.batch_size,
        "validation_loss": restored.loss,
        "validation_accuracy": restored.accuracy,
        "validation_macro_f1": restored.macro_f1,
        "checkpoint": str(checkpoint_path.relative_to(PART3_DIR)),
        "restoration_verified": True,
    }


def main() -> None:
    """Reentrena las selecciones manuales, exporta y verifica 18 modelos."""
    data = load_word2vec_data(project_root=PROJECT_ROOT, level=LABEL_LEVEL)
    rows: list[dict[str, object]] = []
    total = sum(len(selected.selected_epochs) for selected in SELECTED_MODELS)
    position = 0
    for selected in SELECTED_MODELS:
        for seed, epochs in selected.selected_epochs.items():
            position += 1
            print(
                f"[{position}/{total}] {selected.config_key} · "
                f"seed={seed} · épocas={epochs}"
            )
            row = _export_one(
                data,
                selected,
                seed=seed,
                epochs=epochs,
            )
            rows.append(row)
            print(
                f"Exportado · macro-F1={row['validation_macro_f1']:.6f} · "
                f"{row['checkpoint']}"
            )
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Manifiesto: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
