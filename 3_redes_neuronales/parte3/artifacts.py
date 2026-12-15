"""Exportación reproducible de predicciones, scores y matrices de confusión."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.metrics import confusion_matrix

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from .data import ClassMapping, SplitData
from .evaluation import EvaluationResult


@dataclass(frozen=True)
class EvaluationArtifactPaths:
    """Rutas producidas para una partición evaluada."""

    predictions: Path
    logits: Path
    probabilities: Path
    metrics: Path
    confusion_csv: Path
    confusion_png: Path
    classes: Path
    checkpoint: Path | None


def export_evaluation_artifacts(
    output_dir: Path,
    run_id: str,
    split: SplitData,
    classes: ClassMapping,
    result: EvaluationResult,
    checkpoint_source: Path | None = None,
) -> EvaluationArtifactPaths:
    """Exporta una partición alineada por índice y con orden de clases explícito."""
    if not run_id.strip():
        raise ValueError("run_id no puede estar vacío")
    if run_id in {".", ".."} or "/" in run_id or "\\" in run_id:
        raise ValueError("run_id debe ser un nombre de directorio simple")
    if result.num_classes != len(classes.classes):
        raise ValueError("Los logits no tienen una columna por clase canónica")
    if result.num_examples != len(split):
        raise ValueError("La evaluación no contiene todas las filas del split")

    order = np.argsort(result.row_indices)
    sorted_indices = result.row_indices[order]
    expected_indices = np.arange(len(split), dtype=np.int64)
    if not np.array_equal(sorted_indices, expected_indices):
        raise ValueError("Los índices evaluados no cubren el split exactamente una vez")

    labels = result.labels[order]
    predictions = result.predictions[order]
    logits = result.logits[order]
    probabilities = result.probabilities()[order]
    if not np.array_equal(labels, split.label_indices):
        raise ValueError("Las etiquetas evaluadas no coinciden con el split de origen")

    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    stem = split.name
    paths = EvaluationArtifactPaths(
        predictions=run_dir / f"predicciones_{stem}.csv",
        logits=run_dir / f"logits_{stem}.npy",
        probabilities=run_dir / f"probabilidades_{stem}.npy",
        metrics=run_dir / f"metricas_{stem}.csv",
        confusion_csv=run_dir / f"matriz_confusion_{stem}.csv",
        confusion_png=run_dir / f"matriz_confusion_{stem}.png",
        classes=run_dir / "classes.json",
        checkpoint=run_dir / "best_model.pt" if checkpoint_source is not None else None,
    )
    if checkpoint_source is not None:
        if not checkpoint_source.is_file():
            raise FileNotFoundError(f"No existe el checkpoint: {checkpoint_source}")
        assert paths.checkpoint is not None
        if checkpoint_source.resolve() != paths.checkpoint.resolve():
            shutil.copy2(checkpoint_source, paths.checkpoint)

    true_codes = classes.decode(labels)
    predicted_codes = classes.decode(predictions)
    prediction_frame = pd.DataFrame(
        {
            "run_id": run_id,
            "split": stem,
            "row_index": expected_indices,
            "projectID": split.project_ids,
            "true_label_index": labels,
            "true_label_code": true_codes,
            "predicted_label_index": predictions,
            "predicted_label_code": predicted_codes,
        }
    )
    prediction_frame.to_csv(paths.predictions, index=False, encoding="utf-8")
    np.save(paths.logits, logits, allow_pickle=False)
    np.save(paths.probabilities, probabilities, allow_pickle=False)

    pd.DataFrame(
        [
            {
                "run_id": run_id,
                "split": stem,
                "n_examples": result.num_examples,
                "loss": result.loss,
                "accuracy": result.accuracy,
                "macro_f1": result.macro_f1,
            }
        ]
    ).to_csv(paths.metrics, index=False, encoding="utf-8")

    class_indices = np.arange(len(classes.classes))
    matrix = confusion_matrix(labels, predictions, labels=class_indices)
    matrix_frame = pd.DataFrame(
        matrix,
        index=pd.Index(classes.classes, name="true_label"),
        columns=pd.Index(classes.classes, name="predicted_label"),
    )
    matrix_frame.to_csv(paths.confusion_csv, encoding="utf-8")
    _plot_confusion_matrix(matrix, classes.classes, stem, paths.confusion_png)

    with paths.classes.open("w", encoding="utf-8") as file:
        json.dump(
            {"level": classes.level, "classes": list(classes.classes)},
            file,
            ensure_ascii=False,
            indent=2,
        )
        file.write("\n")

    return paths


def _plot_confusion_matrix(
    matrix: NDArray[np.int64],
    class_codes: tuple[str, ...],
    split_name: str,
    output_path: Path,
) -> None:
    """Representa todas las clases sin omitir filas o columnas vacías."""
    side = min(18.0, max(7.0, len(class_codes) * 0.38))
    figure, axis = plt.subplots(figsize=(side, side))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    positions = np.arange(len(class_codes))
    axis.set(
        xticks=positions,
        yticks=positions,
        xticklabels=class_codes,
        yticklabels=class_codes,
        xlabel="Clase predicha",
        ylabel="Clase real",
        title=f"Matriz de confusión · {split_name}",
    )
    axis.tick_params(axis="x", labelrotation=90, labelsize=7)
    axis.tick_params(axis="y", labelsize=7)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
