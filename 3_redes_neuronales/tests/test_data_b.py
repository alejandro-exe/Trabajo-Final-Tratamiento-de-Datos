"""Pruebas del contrato de datos de la Ruta B."""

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

from parte3.data import DataContractError
from parte3.data_b import load_minilm_data


class RouteBDataTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        results = self.root / "dani (PARTE 2)" / "resultados"
        self.common = results / "comun"
        self.minilm = results / "contextuales" / "minilm"
        self.part1 = self.root / "andrea (PARTE 1)" / "resultados_persona1"
        self.common.mkdir(parents=True)
        self.minilm.mkdir(parents=True)
        self.part1.mkdir(parents=True)

        (self.common / "clases.json").write_text(
            json.dumps({"level1": ["21", "29"], "level2": ["101", "33"]}),
            encoding="utf-8",
        )
        (self.minilm / "configuracion_minilm.json").write_text(
            json.dumps(
                {
                    "representacion": "minilm",
                    "encoder": "sentence-transformers/all-MiniLM-L6-v2",
                    "pooling": "media con attention_mask",
                    "longitud_maxima": 512,
                    "politica_longitud": "truncar al final",
                    "pesos": "congelados, sin fine-tuning",
                }
            ),
            encoding="utf-8",
        )
        self._write_split("train", ["p1", "p2"], ["21", "29"], ["101", "33"])
        self._write_split("validation", ["p3"], ["21"], ["33"])
        self._write_split("test", ["p4"], ["29"], ["101"])
        self._write_source_splits()

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _write_split(
        self,
        split: str,
        project_ids: list[str],
        level1_codes: list[str],
        level2_codes: list[str],
        *,
        dtype: Any = np.float32,
        dimension: int = 384,
    ) -> None:
        pd.DataFrame(
            {
                "projectID": project_ids,
                "y_level1_code": level1_codes,
                "y_level2_code": level2_codes,
            }
        ).to_csv(self.common / f"indices_{split}.csv", index=False)
        values = np.arange(len(project_ids) * dimension, dtype=dtype).reshape(
            len(project_ids), dimension
        )
        np.save(self.minilm / f"minilm_{split}.npy", values)

    def _write_source_splits(self) -> None:
        pd.DataFrame(
            {
                "projectID": ["p1", "p2", "p3", "p4"],
                "split": ["train", "train", "validation", "test"],
                "y_level1_code": ["21", "29", "21", "29"],
                "y_level2_code": ["101", "33", "33", "101"],
            }
        ).to_csv(self.part1 / "splits.csv", index=False)

    def _load(self, **overrides: Any):
        options = {
            "expected_split_sizes": None,
            "require_all_classes": False,
        }
        options.update(overrides)
        return load_minilm_data(self.root, **options)

    def test_loads_level2_without_transforming_embeddings(self) -> None:
        data = self._load()

        self.assertEqual(data.input_dim, 384)
        self.assertEqual(data.classes.classes, ("101", "33"))
        self.assertEqual(data.splits["train"].features.dtype, np.float32)
        self.assertTrue(data.splits["train"].features.flags.c_contiguous)
        np.testing.assert_array_equal(
            data.splits["train"].label_indices,
            np.array([0, 1], dtype=np.int64),
        )
        self.assertTrue(data.input_metadata.frozen)
        self.assertEqual(data.input_metadata.max_length, 512)
        self.assertEqual(
            data.input_metadata.encoder,
            "sentence-transformers/all-MiniLM-L6-v2",
        )

    def test_loads_level1_with_six_class_contract_parameterized(self) -> None:
        data = self._load(level=1)

        self.assertEqual(data.classes.level, 1)
        self.assertEqual(data.classes.classes, ("21", "29"))
        np.testing.assert_array_equal(
            data.splits["train"].label_indices,
            np.array([0, 1], dtype=np.int64),
        )

    def test_does_not_require_word2vec_standardization(self) -> None:
        for split, rows in (("train", 2), ("validation", 1), ("test", 1)):
            np.save(
                self.minilm / f"minilm_{split}.npy",
                np.zeros((rows, 384), dtype=np.float32),
            )

        data = self._load()

        self.assertEqual(float(data.splits["train"].features.std()), 0.0)

    def test_rejects_wrong_dimension(self) -> None:
        self._write_split("validation", ["p3"], ["21"], ["33"], dimension=100)

        with self.assertRaisesRegex(DataContractError, "Dimensión MiniLM inesperada"):
            self._load()

    def test_rejects_non_float32_embeddings(self) -> None:
        self._write_split(
            "validation",
            ["p3"],
            ["21"],
            ["33"],
            dtype=np.dtype(np.float64),
        )

        with self.assertRaisesRegex(DataContractError, "deben ser float32"):
            self._load()

    def test_rejects_non_finite_embeddings(self) -> None:
        values = np.zeros((1, 384), dtype=np.float32)
        values[0, 0] = np.nan
        np.save(self.minilm / "minilm_validation.npy", values)

        with self.assertRaisesRegex(DataContractError, "NaN o infinitos"):
            self._load()

    def test_rejects_row_mismatch(self) -> None:
        np.save(
            self.minilm / "minilm_validation.npy",
            np.zeros((2, 384), dtype=np.float32),
        )

        with self.assertRaisesRegex(DataContractError, "filas desalineado"):
            self._load()

    def test_rejects_ids_shared_between_splits(self) -> None:
        self._write_split("test", ["p1"], ["29"], ["101"])

        with self.assertRaisesRegex(DataContractError, "comparten projectID"):
            self._load()

    def test_rejects_mismatch_with_part1(self) -> None:
        source_path = self.part1 / "splits.csv"
        source = pd.read_csv(source_path, dtype=str)
        source.loc[source["projectID"] == "p3", "y_level2_code"] = "101"
        source.to_csv(source_path, index=False)

        with self.assertRaisesRegex(DataContractError, "no coincide fila a fila"):
            self._load()

    def test_rejects_configuration_without_frozen_encoder(self) -> None:
        config_path = self.minilm / "configuracion_minilm.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["pesos"] = "ajustados con fine-tuning"
        config_path.write_text(json.dumps(config), encoding="utf-8")

        with self.assertRaisesRegex(DataContractError, "no acredita pesos MiniLM"):
            self._load()

    def test_rejects_missing_classes_when_coverage_is_required(self) -> None:
        with self.assertRaisesRegex(DataContractError, "Faltan clases en validation"):
            self._load(require_all_classes=True)


if __name__ == "__main__":
    unittest.main()
