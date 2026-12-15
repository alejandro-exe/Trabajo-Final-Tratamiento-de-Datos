"""Pruebas de exportación de artefactos de evaluación."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

PARTE_3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PARTE_3))

from parte3.artifacts import export_evaluation_artifacts
from parte3.data import ClassMapping, SplitData
from parte3.evaluation import evaluate_classifier
from parte3.loaders import VectorClassificationDataset


class DeterministicClassifier(nn.Module):
    """Clasificador mínimo para la integración reducida del exportador."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 3, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(
                torch.tensor(
                    [
                        [2.0, 0.0],
                        [0.0, 2.0],
                        [-1.0, -1.0],
                    ]
                )
            )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features)


def make_validation_split() -> SplitData:
    labels = np.asarray([0, 1, 0, 1], dtype=np.int64)
    codes = np.asarray(["A", "B", "A", "B"], dtype=str)
    return SplitData(
        name="validation",
        project_ids=np.asarray(["p0", "p1", "p2", "p3"], dtype=str),
        level1_codes=np.full(4, "L1", dtype=str),
        level2_codes=codes,
        label_codes=codes,
        label_indices=labels,
        features=np.asarray(
            [[2.0, 0.0], [0.0, 2.0], [1.0, 0.0], [0.0, 1.0]],
            dtype=np.float32,
        ),
    )


class ArtifactTests(unittest.TestCase):
    def test_export_copies_selected_model_checkpoint(self) -> None:
        split = make_validation_split()
        classes = ClassMapping(level=2, classes=("A", "B", "C"))
        loader = DataLoader(
            VectorClassificationDataset(split),
            batch_size=2,
            shuffle=False,
        )
        result = evaluate_classifier(
            DeterministicClassifier(),
            loader,
            nn.CrossEntropyLoss(),
            torch.device("cpu"),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "selected.pt"
            source.write_bytes(b"checkpoint-content")
            paths = export_evaluation_artifacts(
                root / "exports",
                run_id="run-with-model",
                split=split,
                classes=classes,
                result=result,
                checkpoint_source=source,
            )

            assert paths.checkpoint is not None
            self.assertEqual(paths.checkpoint.name, "best_model.pt")
            self.assertEqual(paths.checkpoint.read_bytes(), b"checkpoint-content")

    def test_reduced_evaluation_exports_all_required_artifacts(self) -> None:
        split = make_validation_split()
        classes = ClassMapping(level=2, classes=("A", "B", "C"))
        loader = DataLoader(
            VectorClassificationDataset(split),
            batch_size=2,
            shuffle=False,
        )
        result = evaluate_classifier(
            DeterministicClassifier(),
            loader,
            nn.CrossEntropyLoss(),
            torch.device("cpu"),
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            paths = export_evaluation_artifacts(
                Path(temp_dir),
                run_id="run-test-001",
                split=split,
                classes=classes,
                result=result,
            )

            # Deben existir todos los archivos tabulares, binarios y gráficos.
            exported_paths = [
                path for path in vars(paths).values() if path is not None
            ]
            self.assertTrue(all(path.is_file() for path in exported_paths))
            self.assertIsNone(paths.checkpoint)
            # Cada run debe quedar aislado de los demás experimentos.
            self.assertTrue(
                all(path.parent.name == "run-test-001" for path in exported_paths)
            )
            predictions = pd.read_csv(paths.predictions, dtype={"projectID": str})
            logits = np.load(paths.logits, allow_pickle=False)
            probabilities = np.load(paths.probabilities, allow_pickle=False)
            confusion = pd.read_csv(paths.confusion_csv, index_col=0)
            with paths.classes.open("r", encoding="utf-8") as file:
                class_payload = json.load(file)

        # Las predicciones deben seguir el orden original de projectID.
        self.assertEqual(predictions["projectID"].tolist(), ["p0", "p1", "p2", "p3"])
        self.assertEqual(predictions["run_id"].unique().tolist(), ["run-test-001"])
        # Los scores deben mantener una columna por clase canónica.
        self.assertEqual(logits.shape, (4, 3))
        self.assertEqual(probabilities.shape, (4, 3))
        np.testing.assert_allclose(
            probabilities.sum(axis=1),
            1.0,
            rtol=1e-6,
            atol=1e-6,
        )
        # La matriz incluye incluso la clase C ausente en esta muestra.
        self.assertEqual(confusion.shape, (3, 3))
        self.assertEqual(class_payload, {"level": 2, "classes": ["A", "B", "C"]})


if __name__ == "__main__":
    unittest.main()
