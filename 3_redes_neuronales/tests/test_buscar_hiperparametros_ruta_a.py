"""Pruebas de generación y muestreo de la búsqueda de Ruta A."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

PARTE_3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PARTE_3))

from ruta_a.buscar_hiperparametros_ruta_a import (
    SearchCombination,
    SeededRun,
    generate_combinations,
    select_combinations,
)


class HyperparameterSearchTests(unittest.TestCase):
    def test_generates_full_cartesian_product(self) -> None:
        combinations = generate_combinations(
            hidden_dims_options=((64,), (128,)),
            activation_options=("relu", "gelu"),
            dropout_options=(0.0, 0.2),
            class_weighting_options=("none", "balanced"),
            optimizer_options=("adamw",),
            learning_rate_options=(1e-3, 3e-4),
            weight_decay_options=(0.0,),
            batch_size_options=(128, 256),
        )

        # 2×2×2×2×1×2×1×2 configuraciones deben aparecer exactamente una vez.
        self.assertEqual(len(combinations), 64)
        self.assertEqual(len(set(combinations)), 64)

    def test_seeded_runs_have_distinct_resumable_keys(self) -> None:
        combination = SearchCombination(
            hidden_dims=(256,),
            activation="relu",
            dropout=0.1,
            class_weighting="balanced",
            optimizer="adam",
            learning_rate=1e-3,
            weight_decay=0.0,
            batch_size=512,
        )

        first = SeededRun(combination, seed=7)
        second = SeededRun(combination, seed=17)

        self.assertEqual(first.key, f"cfg-{combination.key}-s7")
        self.assertNotEqual(first.key, second.key)

    def test_selection_is_reproducible_and_limited(self) -> None:
        combinations = generate_combinations(
            hidden_dims_options=((64,), (128,), (256,)),
            activation_options=("relu", "gelu"),
            dropout_options=(0.0, 0.2),
            class_weighting_options=("none",),
            optimizer_options=("adamw",),
            learning_rate_options=(1e-3,),
            weight_decay_options=(0.0,),
            batch_size_options=(256,),
        )

        first = select_combinations(combinations, max_runs=5, seed=17)
        second = select_combinations(combinations, max_runs=5, seed=17)
        different = select_combinations(combinations, max_runs=5, seed=18)

        # La misma semilla debe permitir reanudar exactamente el mismo plan.
        self.assertEqual(first, second)
        self.assertEqual(len(first), 5)
        # Otra semilla debe explorar otra muestra del espacio.
        self.assertNotEqual(first, different)


if __name__ == "__main__":
    unittest.main()
