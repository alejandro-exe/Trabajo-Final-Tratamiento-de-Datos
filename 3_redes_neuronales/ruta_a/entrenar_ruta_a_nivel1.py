"""Entrena la ejecución representativa de Ruta A para nivel 1."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path
from urllib import error, request

import torch
from torch.optim import Adam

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
    build_route_a_dataloaders,
    build_route_a_mlp,
    build_route_a_run_id,
    evaluate_classifier,
    export_evaluation_artifacts,
    load_word2vec_data,
    resolve_device,
    restore_checkpoint,
    seed_everything,
    train_classifier,
)

OUTPUT_DIR = PART3_DIR / "resultados" / "ruta_a" / "nivel_1"
MODEL_ID = "ruta-a-nivel1-final-s42"
CHECKPOINT_PATH = OUTPUT_DIR / MODEL_ID / "best_model.pt"
SELECTION_PATH = PART3_DIR / "resultados" / "ruta_a" / "seleccion_final.json"
TENSORBOARD_DIR = (
    PART3_DIR / "resultados_temporales" / "tensorboard" / "ruta-a-nivel1-final"
)
TENSORBOARD_URL = "http://localhost:6006"

LABEL_LEVEL = 1
SEED = 42
HIDDEN_DIMS = (128,)
ACTIVATION = "leaky_relu"
DROPOUT = 0.3
CLASS_WEIGHTING = "none"
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.0
BATCH_SIZE = 256
EPOCHS = 30


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_tensorboard() -> None:
    try:
        with request.urlopen(TENSORBOARD_URL, timeout=2) as response:
            if response.status >= 400:
                raise RuntimeError(
                    f"TensorBoard respondió con estado HTTP {response.status}"
                )
    except (OSError, error.URLError) as connection_error:
        raise RuntimeError(
            f"TensorBoard no está disponible en {TENSORBOARD_URL}. "
            "Inícialo antes de entrenar."
        ) from connection_error


def _freeze_selection(run_id: str, epoch: int, macro_f1: float) -> None:
    with SELECTION_PATH.open("r", encoding="utf-8") as file:
        selection = json.load(file)
    selection["models"]["level_1"] = {
        "status": "selected",
        "model_id": MODEL_ID,
        "run_id": run_id,
        "checkpoint": CHECKPOINT_PATH.relative_to(PART3_DIR).as_posix(),
        "checkpoint_sha256": _sha256(CHECKPOINT_PATH),
        "selected_epoch": epoch,
        "seed": SEED,
        "validation_macro_f1": macro_f1,
        "selection_reason": (
            "Representative level-2 configuration reused for the mandatory "
            "level-1 end-to-end validation."
        ),
    }
    with SELECTION_PATH.open("w", encoding="utf-8") as file:
        json.dump(selection, file, ensure_ascii=False, indent=2)


def main() -> None:
    """Entrena nivel 1, restaura la mejor época y exporta validation."""
    _require_tensorboard()
    seed_everything(SEED)
    device = resolve_device("auto")
    data = load_word2vec_data(project_root=PROJECT_ROOT, level=LABEL_LEVEL)
    if len(data.classes.classes) != 6:
        raise RuntimeError("Nivel 1 debe contener exactamente seis clases")
    dataloaders = build_route_a_dataloaders(
        data,
        DataLoaderConfig(batch_size=BATCH_SIZE, num_workers=0, seed=SEED),
    )
    model = build_route_a_mlp(
        data,
        hidden_dims=HIDDEN_DIMS,
        activation=ACTIVATION,
        dropout=DROPOUT,
    )
    loss_function, _ = build_classification_loss(
        train_labels=data.splits["train"].label_indices,
        num_classes=len(data.classes.classes),
        config=LossConfig(class_weighting=CLASS_WEIGHTING),
        device=device,
    )
    optimizer = Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    run_id = build_route_a_run_id(
        level=LABEL_LEVEL,
        hidden_dims=HIDDEN_DIMS,
        activation=ACTIVATION,
        dropout=DROPOUT,
        class_weighting=CLASS_WEIGHTING,
        optimizer_name="adam",
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        seed=SEED,
    )
    metadata = {
        "route": "A",
        "label_level": LABEL_LEVEL,
        "run_id": run_id,
        "model": model.config.to_dict(),
        "representation": {"type": "fixed_word2vec", "input_dim": data.input_dim},
        "loss": {"class_weighting": CLASS_WEIGHTING},
        "optimizer": {
            "name": "adam",
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
        },
        "training": {
            "batch_size": BATCH_SIZE,
            "epochs": EPOCHS,
            "seed": SEED,
            "selection": "best_validation_macro_f1",
        },
        "environment": {
            "python": platform.python_version(),
            "pytorch": str(torch.__version__),
            "cuda": torch.version.cuda,
        },
    }
    result = train_classifier(
        model=model,
        train_loader=dataloaders.loaders["train"],
        validation_loader=dataloaders.loaders["validation"],
        loss_function=loss_function,
        optimizer=optimizer,
        config=TrainingConfig(
            epochs=EPOCHS,
            run_id=run_id,
            storage_id=MODEL_ID,
            output_dir=OUTPUT_DIR / "entrenamiento",
            device="auto",
            seed=SEED,
            tensorboard_enabled=True,
            tensorboard_log_dir=TENSORBOARD_DIR,
            best_checkpoint=BestCheckpointConfig(
                path=CHECKPOINT_PATH,
                classes=data.classes.classes,
                metadata=metadata,
            ),
        ),
    )
    restore_checkpoint(
        CHECKPOINT_PATH,
        model,
        map_location=device,
        expected_classes=data.classes.classes,
    )
    validation = evaluate_classifier(
        model=model,
        loader=dataloaders.loaders["validation"],
        loss_function=loss_function,
        device=device,
    )
    if validation.macro_f1 != result.best_validation_macro_f1:
        raise RuntimeError("El checkpoint no reproduce el mejor macro-F1")
    export_evaluation_artifacts(
        output_dir=OUTPUT_DIR,
        run_id=MODEL_ID,
        split=data.splits["validation"],
        classes=data.classes,
        result=validation,
        checkpoint_source=CHECKPOINT_PATH,
    )
    evidence = {
        "route": "A",
        "label_level": LABEL_LEVEL,
        "model_id": MODEL_ID,
        "run_id": run_id,
        "checkpoint_sha256": _sha256(CHECKPOINT_PATH),
        "selected_epoch": result.best_epoch,
        "validation_loss": validation.loss,
        "validation_accuracy": validation.accuracy,
        "validation_macro_f1": validation.macro_f1,
        "num_classes": validation.num_classes,
        "restoration_verified": True,
        "test_consulted": False,
    }
    evidence_path = OUTPUT_DIR / MODEL_ID / "verificacion_validation.json"
    with evidence_path.open("w", encoding="utf-8") as file:
        json.dump(evidence, file, ensure_ascii=False, indent=2)
    _freeze_selection(run_id, result.best_epoch, validation.macro_f1)
    print(
        f"Nivel 1 cerrado · época={result.best_epoch} · "
        f"macro-F1={validation.macro_f1:.6f}"
    )
    print(f"Checkpoint: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
