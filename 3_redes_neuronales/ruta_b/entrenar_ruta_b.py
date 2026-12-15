"""Punto de entrada simple para entrenar y validar la Ruta B."""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from urllib import error, request

from torch.optim import AdamW

PART3_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PART3_DIR.parent
if str(PART3_DIR) not in sys.path:
    sys.path.insert(0, str(PART3_DIR))

from parte3 import (
    BestCheckpointConfig,
    DataLoaderConfig,
    LossConfig,
    TrainingConfig,
    build_classification_loss,
    build_route_b_dataloaders,
    build_route_b_mlp,
    build_route_b_run_id,
    evaluate_classifier,
    export_evaluation_artifacts,
    load_minilm_data,
    resolve_device,
    restore_checkpoint,
    seed_everything,
    train_classifier,
)

TEMP_RESULTS_DIR = PART3_DIR / "resultados_temporales"

# =============================================================================
# CONFIGURACIÓN EDITABLE
# Modifica directamente los valores de este bloque antes de ejecutar el archivo.
# =============================================================================

LABEL_LEVEL = 2
SEED = 42

DATALOADER_CONFIG = DataLoaderConfig(
    batch_size=512,
    num_workers=0,
    pin_memory=None,
    seed=SEED,
)

HIDDEN_DIMS = (256,)
ACTIVATION = "sigmoid"
DROPOUT = 0.1

LOSS_CONFIG = LossConfig(
    class_weighting="none",
)

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2
EPOCHS = 30

RUN_ID = build_route_b_run_id(
    level=LABEL_LEVEL,
    hidden_dims=HIDDEN_DIMS,
    activation=ACTIVATION,
    dropout=DROPOUT,
    class_weighting=LOSS_CONFIG.class_weighting,
    optimizer_name="adamw",
    learning_rate=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY,
    batch_size=DATALOADER_CONFIG.batch_size,
    epochs=EPOCHS,
    seed=SEED,
)

TRAINING_CONFIG = TrainingConfig(
    epochs=EPOCHS,
    run_id=RUN_ID,
    output_dir=PART3_DIR / "resultados" / "ruta_b",
    device="auto",
    seed=SEED,
    tensorboard_enabled=True,
    tensorboard_log_dir=TEMP_RESULTS_DIR / "tensorboard",
)

TENSORBOARD_URL = "http://localhost:6006"
EXPORT_FINAL_ARTIFACTS = True

# =============================================================================
# FIN DE LA CONFIGURACIÓN EDITABLE
# =============================================================================


def main() -> None:
    """Construye todos los componentes y ejecuta train + validation."""
    if TRAINING_CONFIG.tensorboard_enabled:
        _require_tensorboard(TENSORBOARD_URL)

    # La semilla debe fijarse antes de construir la MLP.
    seed_everything(TRAINING_CONFIG.seed)
    device = resolve_device(TRAINING_CONFIG.device)

    print("Cargando y validando MiniLM congelado...")
    data = load_minilm_data(
        project_root=PROJECT_ROOT,
        level=LABEL_LEVEL,
    )
    dataloaders = build_route_b_dataloaders(data, DATALOADER_CONFIG)

    model = build_route_b_mlp(
        data,
        hidden_dims=HIDDEN_DIMS,
        activation=ACTIVATION,
        dropout=DROPOUT,
    )
    loss_function, class_weight_info = build_classification_loss(
        train_labels=data.splits["train"].label_indices,
        num_classes=len(data.classes.classes),
        config=LOSS_CONFIG,
        device=device,
    )
    optimizer = AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    checkpoint_key = hashlib.sha256(RUN_ID.encode("utf-8")).hexdigest()[:16]
    checkpoint_path = (
        TRAINING_CONFIG.output_dir
        / "checkpoints"
        / "manual"
        / f"run-{checkpoint_key}"
        / "best_model.pt"
    )
    effective_training_config = replace(
        TRAINING_CONFIG,
        best_checkpoint=BestCheckpointConfig(
            path=checkpoint_path,
            classes=data.classes.classes,
            metadata={
                "route": "B",
                "label_level": LABEL_LEVEL,
                "run_id": RUN_ID,
                "model": model.config.to_dict(),
                "representation": "frozen_minilm",
                "minilm": {
                    "encoder": data.input_metadata.encoder,
                    "pooling": data.input_metadata.pooling,
                    "max_length": data.input_metadata.max_length,
                    "length_policy": data.input_metadata.length_policy,
                    "frozen": data.input_metadata.frozen,
                },
                "loss": {"class_weighting": LOSS_CONFIG.class_weighting},
                "optimizer": {
                    "name": "adamw",
                    "learning_rate": LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                },
                "training": {
                    "batch_size": DATALOADER_CONFIG.batch_size,
                    "epochs": EPOCHS,
                    "seed": SEED,
                    "selection": "best_validation_macro_f1",
                },
            },
        ),
    )

    _print_configuration(
        input_dim=data.input_dim,
        num_classes=len(data.classes.classes),
        device=str(device),
        class_weight_info=class_weight_info.to_dict(),
    )
    print("\nIniciando entrenamiento...")
    result = train_classifier(
        model=model,
        train_loader=dataloaders.loaders["train"],
        validation_loader=dataloaders.loaders["validation"],
        loss_function=loss_function,
        optimizer=optimizer,
        config=effective_training_config,
    )

    artifact_paths = None
    if EXPORT_FINAL_ARTIFACTS:
        restore_checkpoint(
            checkpoint_path,
            model,
            map_location=device,
            expected_classes=data.classes.classes,
        )
        best_validation = evaluate_classifier(
            model=model,
            loader=dataloaders.loaders["validation"],
            loss_function=loss_function,
            device=device,
        )
        artifact_paths = export_evaluation_artifacts(
            output_dir=TRAINING_CONFIG.output_dir,
            run_id=TRAINING_CONFIG.run_id,
            split=data.splits["validation"],
            classes=data.classes,
            result=best_validation,
            checkpoint_source=checkpoint_path,
        )
    final_metrics = result.history.records[-1]

    print("\nEntrenamiento de Ruta B terminado.")
    print(f"Dispositivo: {result.device}")
    print(f"Tiempo total: {result.total_seconds:.2f} s")
    print(f"Validation loss: {final_metrics.validation_loss:.6f}")
    print(f"Validation accuracy: {final_metrics.validation_accuracy:.6f}")
    print(f"Validation macro-F1: {final_metrics.validation_macro_f1:.6f}")
    print(f"Resultados de seguimiento: {result.run_dir}")
    print(
        f"Mejor checkpoint: {checkpoint_path} "
        f"(época {result.best_epoch}, "
        f"macro-F1={result.best_validation_macro_f1:.6f})"
    )
    if artifact_paths is not None:
        print(f"Predicciones: {artifact_paths.predictions}")
    else:
        print("Artefactos finales desactivados para esta ejecución exploratoria.")
    print(
        "El entrenamiento conserva el mejor checkpoint por macro-F1; "
        "la elección entre configuraciones sigue siendo manual."
    )


def _require_tensorboard(url: str) -> None:
    """Impide entrenar con monitor activo si el servidor no está abierto."""
    try:
        with request.urlopen(url, timeout=2) as response:
            if response.status >= 400:
                raise RuntimeError(
                    f"TensorBoard respondió con estado HTTP {response.status}"
                )
    except (OSError, error.URLError) as connection_error:
        command = (
            'python -m tensorboard.main --logdir '
            '"jesus (PARTE 3)/resultados_temporales/tensorboard" --port 6006'
        )
        raise RuntimeError(
            "TensorBoard no está disponible en "
            f"{url}. Inícialo primero con:\n{command}"
        ) from connection_error


def _print_configuration(
    *,
    input_dim: int,
    num_classes: int,
    device: str,
    class_weight_info: dict[str, object],
) -> None:
    payload = {
        "label_level": LABEL_LEVEL,
        "input_dim": input_dim,
        "num_classes": num_classes,
        "hidden_dims": HIDDEN_DIMS,
        "activation": ACTIVATION,
        "dropout": DROPOUT,
        "batch_size": DATALOADER_CONFIG.batch_size,
        "class_weighting": LOSS_CONFIG.class_weighting,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "epochs": TRAINING_CONFIG.epochs,
        "run_id": TRAINING_CONFIG.run_id,
        "device": device,
        "seed": TRAINING_CONFIG.seed,
        "tensorboard_enabled": TRAINING_CONFIG.tensorboard_enabled,
        "export_final_artifacts": EXPORT_FINAL_ARTIFACTS,
        "class_weights": class_weight_info,
    }
    print("Configuración efectiva:")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
