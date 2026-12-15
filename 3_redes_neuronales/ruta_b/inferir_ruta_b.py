"""Carga un checkpoint de Ruta B y exporta inferencia sin reentrenar."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any, cast

import torch

PART3_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PART3_DIR.parent
if str(PART3_DIR) not in sys.path:
    sys.path.insert(0, str(PART3_DIR))

from parte3 import (
    ClassWeighting,
    DataLoaderConfig,
    DeviceRequest,
    LossConfig,
    build_classification_loss,
    build_route_b_dataloaders,
    evaluate_classifier,
    export_evaluation_artifacts,
    load_minilm_data,
    load_route_b_model_checkpoint,
    resolve_device,
)
from parte3.data import LabelLevel, SplitName

DEFAULT_OUTPUT_DIR = PART3_DIR / "resultados" / "ruta_b" / "inferencia_final"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _nested_mapping(config: dict[str, Any], key: str) -> dict[str, Any]:
    value = config.get(key)
    if not isinstance(value, dict):
        raise TypeError(f"El checkpoint no contiene config[{key!r}] válida")
    return value


def run_inference(
    *,
    checkpoint: Path,
    split_name: SplitName,
    output_dir: Path,
    device_request: DeviceRequest,
) -> Path:
    """Restaura el modelo, valida su contrato y exporta un split completo."""
    if split_name not in {"validation", "test"}:
        raise ValueError("split debe ser 'validation' o 'test'")
    device = resolve_device(device_request)
    loaded = load_route_b_model_checkpoint(checkpoint, map_location=device)
    config = loaded.metadata.config
    if config.get("route") != "B":
        raise ValueError("El checkpoint no pertenece a la Ruta B")
    label_level = cast("LabelLevel", int(config["label_level"]))
    training_config = _nested_mapping(config, "training")
    loss_config = _nested_mapping(config, "loss")

    data = load_minilm_data(project_root=PROJECT_ROOT, level=label_level)
    if data.classes.classes != loaded.metadata.classes:
        raise ValueError("El mapa de clases de los datos no coincide con el checkpoint")
    if data.input_dim != loaded.model.config.input_dim:
        raise ValueError("La dimensión MiniLM no coincide con la MLP restaurada")

    dataloaders = build_route_b_dataloaders(
        data,
        DataLoaderConfig(
            batch_size=int(training_config["batch_size"]),
            num_workers=0,
            pin_memory=None,
            seed=int(training_config["seed"]),
        ),
    )
    loss_function, _ = build_classification_loss(
        train_labels=data.splits["train"].label_indices,
        num_classes=len(data.classes.classes),
        config=LossConfig(
            class_weighting=cast(
                "ClassWeighting",
                str(loss_config["class_weighting"]),
            )
        ),
        device=device,
    )
    result = evaluate_classifier(
        model=loaded.model,
        loader=dataloaders.loaders[split_name],
        loss_function=loss_function,
        device=device,
    )

    model_id = checkpoint.parent.name
    paths = export_evaluation_artifacts(
        output_dir=output_dir / f"nivel_{label_level}",
        run_id=model_id,
        split=data.splits[split_name],
        classes=data.classes,
        result=result,
        checkpoint_source=checkpoint,
    )
    evidence = {
        "route": "B",
        "label_level": label_level,
        "model_id": model_id,
        "run_id": config.get("run_id"),
        "checkpoint_source": checkpoint.as_posix(),
        "checkpoint_sha256": _sha256(checkpoint),
        "split": split_name,
        "device": str(device),
        "epoch": loaded.metadata.epoch,
        "checkpoint_validation_macro_f1": loaded.metadata.validation_macro_f1,
        "loss": result.loss,
        "accuracy": result.accuracy,
        "macro_f1": result.macro_f1,
        "num_examples": result.num_examples,
        "num_classes": result.num_classes,
        "input_dim": loaded.model.config.input_dim,
        "classes_match": True,
        "input_dim_matches": True,
        "restored_without_training": True,
    }
    evidence_path = paths.metrics.parent / f"verificacion_{split_name}.json"
    with evidence_path.open("w", encoding="utf-8") as file:
        json.dump(evidence, file, ensure_ascii=False, indent=2)
    _write_reproducibility_artifacts(
        run_dir=paths.metrics.parent,
        config=config,
        input_dim=loaded.model.config.input_dim,
        classes=loaded.metadata.classes,
        checkpoint=checkpoint,
        evidence=evidence,
    )
    print(f"Artefactos: {paths.metrics.parent}")
    print(f"Evidencia: {evidence_path}")
    print(
        f"{split_name}: loss={result.loss:.6f}, "
        f"accuracy={result.accuracy:.6f}, macro-F1={result.macro_f1:.6f}"
    )
    return evidence_path


def _write_reproducibility_artifacts(
    *,
    run_dir: Path,
    config: dict[str, Any],
    input_dim: int,
    classes: tuple[str, ...],
    checkpoint: Path,
    evidence: dict[str, Any],
) -> None:
    """Completa el paquete autocontenido consumible por Parte 4."""
    with (run_dir / "config.json").open("w", encoding="utf-8") as file:
        json.dump(config, file, ensure_ascii=False, indent=2)
        file.write("\n")
    environment = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "cuda_available": bool(torch.cuda.is_available()),
    }
    with (run_dir / "environment.json").open("w", encoding="utf-8") as file:
        json.dump(environment, file, ensure_ascii=False, indent=2)
        file.write("\n")
    input_contract = {
        "representation": "frozen_minilm",
        "input_dim": input_dim,
        "dtype": "float32",
        "encoder": config["minilm"]["encoder"],
        "pooling": config["minilm"]["pooling"],
        "max_length": config["minilm"]["max_length"],
        "length_policy": config["minilm"]["length_policy"],
        "frozen": config["minilm"]["frozen"],
        "classes": list(classes),
    }
    with (run_dir / "input_contract.json").open("w", encoding="utf-8") as file:
        json.dump(input_contract, file, ensure_ascii=False, indent=2)
        file.write("\n")
    reproduction = {
        "checkpoint": checkpoint.as_posix(),
        "restored_without_training": True,
        "logits_and_predictions_exported": True,
        "comparison": "checkpoint restaurado y evaluado en proceso de inferencia independiente",
        "evidence": evidence,
    }
    with (run_dir / "reproduction_check.json").open("w", encoding="utf-8") as file:
        json.dump(reproduction, file, ensure_ascii=False, indent=2)
        file.write("\n")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Restaura un checkpoint de Ruta B y evalúa sin entrenar."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_inference(
        checkpoint=args.checkpoint,
        split_name=cast("SplitName", args.split),
        output_dir=args.output_dir,
        device_request=cast("DeviceRequest", args.device),
    )


if __name__ == "__main__":
    main()
