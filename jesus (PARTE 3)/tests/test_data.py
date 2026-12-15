# ruff: noqa: I001
"""Pruebas del contrato de datos de la ruta A."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


PARTE_3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PARTE_3))

from parte3.data import DataContractError, load_word2vec_data


class RouteADataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        results = self.root / "dani (PARTE 2)" / "resultados"
        self.common = results / "comun"
        self.word2vec = results / "word2vec"
        self.part1 = self.root / "andrea (PARTE 1)" / "resultados_persona1"
        self.common.mkdir(parents=True)
        self.word2vec.mkdir(parents=True)
        self.part1.mkdir(parents=True)

        (self.common / "clases.json").write_text(
            json.dumps({"level1": ["21", "23"], "level2": ["101", "33"]}),
            encoding="utf-8",
        )
        self._write_split("train", ["p1", "p2"], ["101", "33"])
        self._write_split("validation", ["p3"], ["33"])
        self._write_split("test", ["p4"], ["101"])
        self._write_source_splits()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_split(
        self,
        split: str,
        project_ids: list[str],
        level2_codes: list[str],
    ) -> None:
        frame = pd.DataFrame(
            {
                "projectID": project_ids,
                "y_level1_code": ["21"] * len(project_ids),
                "y_level2_code": level2_codes,
            }
        )
        frame.to_csv(self.common / f"indices_{split}.csv", index=False)

        if split == "train" and len(project_ids) == 2:
            # Dos filas simétricas producen media 0 y desviación 1 por columna.
            features = np.vstack(
                (
                    -np.ones((1, 100), dtype=np.float32),
                    np.ones((1, 100), dtype=np.float32),
                )
            )
        else:
            features = np.zeros((len(project_ids), 100), dtype=np.float32)
        np.save(self.word2vec / f"word2vec_{split}.npy", features)

    def _write_source_splits(self) -> None:
        source = pd.DataFrame(
            {
                "projectID": ["p1", "p2", "p3", "p4"],
                "split": ["train", "train", "validation", "test"],
                "y_level1_code": ["21", "21", "21", "21"],
                "y_level2_code": ["101", "33", "33", "101"],
            }
        )
        source.to_csv(self.part1 / "splits.csv", index=False)

    def _load(self, **overrides: Any):
        options = {
            "expected_split_sizes": None,
            "require_all_classes": False,
        }
        options.update(overrides)
        return load_word2vec_data(self.root, **options)

    def test_loads_and_encodes_canonical_class_order(self) -> None:
        data = self._load()

        # La dimensión del modelo debe proceder de los vectores Word2Vec.
        self.assertEqual(data.input_dim, 100)
        # El cargador debe conservar el orden de clases definido en clases.json.
        self.assertEqual(data.classes.classes, ("101", "33"))
        # Los códigos deben convertirse en índices contiguos según ese orden.
        np.testing.assert_array_equal(
            data.splits["train"].label_indices,
            np.array([0, 1], dtype=np.int64),
        )
        # Las entradas de nn.Linear deben quedar normalizadas a float32.
        self.assertEqual(data.splits["train"].features.dtype, np.float32)
        # Los datos sintéticos estandarizados deben superar el control de escalado.
        self.assertAlmostEqual(data.train_scaling.max_abs_mean, 0.0)
        self.assertAlmostEqual(data.train_scaling.max_abs_std_from_one, 0.0)

    def test_rejects_row_mismatch(self) -> None:
        np.save(
            self.word2vec / "word2vec_validation.npy",
            np.zeros((2, 100), dtype=np.float32),
        )

        # Una matriz con más filas que su índice debe invalidar el contrato.
        with self.assertRaisesRegex(DataContractError, "filas desalineado"):
            self._load()

    def test_rejects_ids_shared_between_splits(self) -> None:
        self._write_split("test", ["p1"], ["101"])

        # Un proyecto no puede pertenecer simultáneamente a dos particiones.
        with self.assertRaisesRegex(DataContractError, "comparten projectID"):
            self._load()

    def test_rejects_unknown_labels(self) -> None:
        self._write_split("validation", ["p3"], ["999"])

        # Toda etiqueta debe poder interpretarse con el mapa canónico de clases.
        with self.assertRaisesRegex(DataContractError, "fuera de clases.json"):
            self._load()

    def test_rejects_unexpected_split_size(self) -> None:
        expected_sizes = {"train": 3, "validation": 1, "test": 1}

        # Matriz e índice pueden coincidir entre sí y aun estar incompletos.
        with self.assertRaisesRegex(DataContractError, "Tamaño inesperado en train"):
            self._load(expected_split_sizes=expected_sizes)

    def test_rejects_mismatch_with_part1(self) -> None:
        source_path = self.part1 / "splits.csv"
        source = pd.read_csv(source_path, dtype=str)
        source.loc[source["projectID"] == "p3", "y_level2_code"] = "101"
        source.to_csv(source_path, index=False)

        # Las etiquetas de Parte 2 deben coincidir fila a fila con la fuente común.
        with self.assertRaisesRegex(DataContractError, "no coincide fila a fila"):
            self._load()

    def test_rejects_unscaled_train_vectors(self) -> None:
        np.save(
            self.word2vec / "word2vec_train.npy",
            np.zeros((2, 100), dtype=np.float32),
        )

        # Una desviación nula indica que no se recibió la matriz estandarizada.
        with self.assertRaisesRegex(DataContractError, "no parece estandarizado"):
            self._load()

    def test_rejects_missing_classes_when_coverage_is_required(self) -> None:
        # Validation solo contiene una de las dos clases del fixture.
        with self.assertRaisesRegex(DataContractError, "Faltan clases en validation"):
            self._load(require_all_classes=True)


if __name__ == "__main__":
    unittest.main()
