"""Ejecuta una prueba reducida real de entrenamiento de la Ruta B."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import cast

from torch.optim import AdamW

PARTE_3 = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PARTE_3.parent
if str(PARTE_3) not in sys.path:
    sys.path.insert(0, str(PARTE_3))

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
    load_route_b_model_checkpoint,
    resolve_device,
    restore_checkpoint,
    seed_everything,
    train_classifier,
)
from parte3.data import LabelLevel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nivel", type=int, choices=(1, 2), default=2)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("epochs debe ser positivo")

    level = cast(LabelLevel, args.nivel)
    seed_everything(args.seed)
    device = resolve_device(args.device)
    data = load_minilm_data(PROJECT_ROOT, level=level)
    loaders = build_route_b_dataloaders(
        data,
        DataLoaderConfig(batch_size=args.batch_size, seed=args.seed),
    )
    model = build_route_b_mlp(
        data,
        hidden_dims=(128,),
        activation="sigmoid",
        dropout=0.1,
    )
    loss_function, class_weight_info = build_classification_loss(
        train_labels=data.splits["train"].label_indices,
        num_classes=len(data.classes.classes),
        config=LossConfig(class_weighting="none"),
        device=device,
    )
    optimizer = AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    run_id = build_route_b_run_id(
        level=level,
        hidden_dims=(128,),
        activation="sigmoid",
        dropout=0.1,
        class_weighting="none",
        optimizer_name="adamw",
        learning_rate=1e-3,
        weight_decay=1e-2,
        batch_size=args.batch_size,
        epochs=args.epochs,
        seed=args.seed,
    )
    short_id = hashlib.sha256(run_id.encode("utf-8")).hexdigest()[:16]
    output_dir = PARTE_3 / "resultados" / "ruta_b" / "checkpoints" / "pruebas"
    checkpoint = output_dir / f"nivel_{level}" / f"run-{short_id}" / "best_model.pt"
    training = TrainingConfig(
        epochs=args.epochs,
        run_id=run_id,
        storage_id=f"nivel_{level}-run-{short_id}",
        output_dir=PARTE_3 / "resultados_temporales" / "pruebas_ruta_b" / "runs",
        device=args.device,
        seed=args.seed,
        tensorboard_enabled=True,
        tensorboard_log_dir=(
            PARTE_3 / "resultados_temporales" / "tensorboard" / "pruebas_ruta_b"
        ),
        best_checkpoint=BestCheckpointConfig(
            path=checkpoint,
            classes=data.classes.classes,
            metadata={
                "route": "B",
                "representation": "frozen_minilm",
                "label_level": level,
                "run_id": run_id,
                "model": model.config.to_dict(),
                "minilm": {
                    "encoder": data.input_metadata.encoder,
                    "pooling": data.input_metadata.pooling,
                    "max_length": data.input_metadata.max_length,
                    "length_policy": data.input_metadata.length_policy,
                    "frozen": data.input_metadata.frozen,
                },
                "loss": {"class_weighting": "none"},
                "optimizer": {
                    "name": "adamw",
                    "learning_rate": 1e-3,
                    "weight_decay": 1e-2,
                },
                "training": {
                    "batch_size": args.batch_size,
                    "epochs": args.epochs,
                    "seed": args.seed,
                    "selection": "best_validation_macro_f1",
                },
                "test_run": True,
            },
        ),
    )

    result = train_classifier(
        model=model,
        train_loader=loaders.loaders["train"],
        validation_loader=loaders.loaders["validation"],
        loss_function=loss_function,
        optimizer=optimizer,
        config=training,
    )
    restored = load_route_b_model_checkpoint(
        checkpoint,
        map_location=device,
        expected_classes=data.classes.classes,
    )
    restored_result = evaluate_classifier(
        model=restored.model,
        loader=loaders.loaders["validation"],
        loss_function=loss_function,
        device=device,
    )
    restore_checkpoint(
        checkpoint,
        model,
        map_location=device,
        expected_classes=data.classes.classes,
    )

    if result.best_epoch != restored.metadata.epoch:
        raise RuntimeError("La época restaurada no coincide con la mejor época")
    if result.best_validation_macro_f1 != restored.metadata.validation_macro_f1:
        raise RuntimeError("El macro-F1 restaurado no coincide con el checkpoint")
    if restored_result.num_examples != len(data.splits["validation"]):
        raise RuntimeError("La evaluación restaurada no cubre validation completa")
    artifact_paths = export_evaluation_artifacts(
        output_dir=(
            PARTE_3
            / "resultados_temporales"
            / "pruebas_ruta_b"
            / "inferencia"
            / f"nivel_{level}"
        ),
        run_id=f"run-{short_id}",
        split=data.splits["validation"],
        classes=data.classes,
        result=restored_result,
        checkpoint_source=checkpoint,
    )

    print("Prueba reducida de Ruta B completada")
    print(f"Nivel: {level} · clases: {len(data.classes.classes)}")
    print(f"Dispositivo: {result.device}")
    print(f"TensorBoard: {result.tensorboard_dir}")
    print(f"Checkpoint persistente: {checkpoint}")
    print(f"Artefactos validation: {artifact_paths.predictions.parent}")
    print(
        f"Mejor época: {result.best_epoch} · "
        f"validation macro-F1: {result.best_validation_macro_f1:.6f}"
    )
    print(
        f"Restauración validada · logits de validation: "
        f"{restored_result.num_examples} ejemplos"
    )
    print(f"Pesos de clase: {class_weight_info.strategy}")


if __name__ == "__main__":
    main()
