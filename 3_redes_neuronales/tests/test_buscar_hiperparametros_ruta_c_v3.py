"""Valida la matriz L9 con acumulación variable y batch físico fijo."""

from __future__ import annotations

import sys
import unittest
from collections import Counter
from itertools import combinations
from pathlib import Path

PART3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PART3))

from ruta_c.buscar_hiperparametros_ruta_c_v3 import (
    BATCH_SIZE,
    EPOCHS,
    TAGUCHI_L9,
    _build_run_id,
    generate_combinations,
)


class TaguchiAccumulationTests(unittest.TestCase):
    def test_l9_balances_every_pair_of_factors(self) -> None:
        self.assertEqual(len(TAGUCHI_L9), 9)
        for first, second in combinations(range(4), 2):
            pairs = Counter((row[first], row[second]) for row in TAGUCHI_L9)
            self.assertEqual(len(pairs), 9)
            self.assertEqual(set(pairs.values()), {1})

    def test_batch_is_fixed_and_run_ids_distinguish_all_rows(self) -> None:
        rows = generate_combinations()
        self.assertEqual(BATCH_SIZE, 32)
        self.assertEqual(EPOCHS, 10)
        self.assertEqual({row.gradient_accumulation_steps for row in rows}, {1, 2, 4})
        self.assertEqual({BATCH_SIZE * row.gradient_accumulation_steps for row in rows}, {32, 64, 128})
        self.assertEqual(len({_build_run_id(row, 42) for row in rows}), 9)
        for row in rows:
            run_id = _build_run_id(row, 42)
            self.assertIn(f"acc{row.gradient_accumulation_steps}", run_id)
            self.assertIn("bs32", run_id)
            self.assertIn("clip", run_id)


if __name__ == "__main__":
    unittest.main()
