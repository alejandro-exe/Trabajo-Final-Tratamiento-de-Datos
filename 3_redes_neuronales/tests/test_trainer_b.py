"""Pruebas de identificadores reversibles de Ruta B."""

from __future__ import annotations

import sys
import unittest
from datetime import UTC, datetime
from pathlib import Path

PARTE_3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PARTE_3))

from parte3.trainer_b import build_route_b_run_id, parse_route_b_run_id


class RouteBRunIdTests(unittest.TestCase):
    def test_build_and_parse_round_trip(self) -> None:
        timestamp = datetime(2026, 11, 15, 12, 34, 56, tzinfo=UTC)
        run_id = build_route_b_run_id(
            level=1,
            hidden_dims=(256, 128),
            activation="gelu",
            dropout=0.15,
            class_weighting="balanced",
            optimizer_name="adamw",
            learning_rate=3e-4,
            weight_decay=1e-3,
            batch_size=128,
            epochs=3,
            seed=42,
            timestamp=timestamp,
        )

        parsed = parse_route_b_run_id(run_id)

        self.assertTrue(run_id.startswith("rb-"))
        self.assertEqual(parsed.level, 1)
        self.assertEqual(parsed.hidden_dims, (256, 128))
        self.assertEqual(parsed.activation, "gelu")
        self.assertEqual(parsed.class_weighting, "balanced")
        self.assertEqual(parsed.learning_rate, 3e-4)
        self.assertEqual(parsed.epochs, 3)
        self.assertEqual(parsed.timestamp, timestamp)

    def test_rejects_route_a_id(self) -> None:
        with self.assertRaisesRegex(ValueError, "Ruta B"):
            parse_route_b_run_id("ra-l2-h128-relu-d0p3-cwnone-optadamw-lr0p001-wd0-bs256-e1-s42-20261115T123456Z")


if __name__ == "__main__":
    unittest.main()
