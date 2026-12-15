"""Verifica workers aislados y compatibilidad de IDs históricos de Ruta C."""

from __future__ import annotations

import multiprocessing
import sys
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

PART3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PART3))

from ruta_c import buscar_hiperparametros_ruta_c as v1
from ruta_c import buscar_hiperparametros_ruta_c_v2 as v2
from ruta_c.busqueda_comun import SearchJob, SearchSettings, _init_worker, run_one


class ParallelSearchTests(unittest.TestCase):
    def test_two_spawn_workers_return_isolated_errors(self) -> None:
        """Entradas inválidas terminan antes de cargar datos y modelos."""
        context = multiprocessing.get_context("spawn")
        positions = context.Queue()
        positions.put(1)
        positions.put(2)
        settings = SearchSettings(
            name="smoke", project_root=PART3.parent, part3_dir=PART3,
            output_dir=PART3 / "resultados_temporales" / "smoke",
            tensorboard_enabled=False,
        )
        jobs = [
            SearchJob(row, str(row), f"invalid-{row}", 42, 2e-5, 0.0, 0, 1, 1, 1.0)
            for row in (1, 2)
        ]
        try:
            with ProcessPoolExecutor(
                max_workers=2, mp_context=context,
                initializer=_init_worker, initargs=(positions,),
            ) as pool:
                results = list(pool.map(run_one, jobs, [settings] * len(jobs)))
            for job, (row, error_trace) in zip(jobs, results, strict=True):
                self.assertEqual(row["run_key"], job.key)
                self.assertEqual(row["status"], "error")
                self.assertIn("positivos", error_trace)
        finally:
            positions.close()

    def test_legacy_keys_and_ids_remain_unchanged(self) -> None:
        for version, expected_key, expected_run in (
            (v1, "f10eeddd745e4043", "rc-grid-v1-l2-r07-lr5em05-ebs8-e5-wd0p1-ml512-s42"),
            (v2, "71b08ac03f4aada2", "rc-grid-v1-l2-r07-lr5em05-ebs8-e10-wd0p1-ml512-s42"),
        ):
            combination = version.generate_combinations()[6]
            self.assertEqual(combination.key, expected_key)
            self.assertEqual(version._build_run_id(combination, 42), expected_run)


if __name__ == "__main__":
    unittest.main()
