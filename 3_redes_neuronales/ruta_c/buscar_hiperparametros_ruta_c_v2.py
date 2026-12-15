"""Segunda matriz Taguchi L9 de Ruta C, diez épocas y batch físico 8."""

from __future__ import annotations

import sys
from pathlib import Path

PART3_DIR = Path(__file__).resolve().parent.parent
if str(PART3_DIR) not in sys.path:
    sys.path.insert(0, str(PART3_DIR))

from ruta_c.busqueda_comun import (
    LegacyCombination,
    SearchSettings,
    build_legacy_run_id,
    execute_search,
    generate_legacy_combinations,
    make_legacy_jobs,
)

SEARCH_NAME = "ruta-c-taguchi-l9-v2-epochs10"
LABEL_LEVEL = 2
SEEDS = (42,)
MAX_WORKERS = 2
BATCH_SIZE = 8
MAX_LENGTH = 512
MAX_GRAD_NORM = 1.0
EPOCHS = 10
LEARNING_RATE_LEVELS = (1e-5, 2e-5, 5e-5)
EFFECTIVE_BATCH_SIZE_LEVELS = (8, 16, 32)
EPOCHS_LEVELS = (EPOCHS,)
WEIGHT_DECAY_LEVELS = (0.0, 1e-2, 1e-1)
TAGUCHI_L9 = (
    (1, 1, 1, 1), (1, 2, 1, 2), (1, 3, 1, 3),
    (2, 1, 1, 2), (2, 2, 1, 3), (2, 3, 1, 1),
    (3, 1, 1, 3), (3, 2, 1, 1), (3, 3, 1, 2),
)

SearchCombination = LegacyCombination


def generate_combinations() -> list[SearchCombination]:
    return generate_legacy_combinations(
        TAGUCHI_L9, LEARNING_RATE_LEVELS, EFFECTIVE_BATCH_SIZE_LEVELS,
        EPOCHS_LEVELS, WEIGHT_DECAY_LEVELS,
    )


def _build_run_id(combination: SearchCombination, seed: int) -> str:
    return build_legacy_run_id(combination, seed, LABEL_LEVEL, MAX_LENGTH)


def main() -> None:
    search_dir = PART3_DIR / "resultados_temporales" / "busquedas" / SEARCH_NAME
    settings = SearchSettings(
        name=SEARCH_NAME, project_root=PART3_DIR.parent, part3_dir=PART3_DIR,
        output_dir=search_dir / "runs", level=LABEL_LEVEL,
        max_length=MAX_LENGTH, max_workers=MAX_WORKERS,
    )
    jobs = make_legacy_jobs(
        generate_combinations(), SEEDS, batch_size=BATCH_SIZE,
        max_grad_norm=MAX_GRAD_NORM, level=LABEL_LEVEL, max_length=MAX_LENGTH,
    )
    execute_search(settings, jobs)


if __name__ == "__main__":
    main()
