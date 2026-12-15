"""Taguchi L9 con batch físico 32 y acumulación como factor."""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path

PART3_DIR = Path(__file__).resolve().parent.parent
if str(PART3_DIR) not in sys.path:
    sys.path.insert(0, str(PART3_DIR))

from ruta_c.busqueda_comun import (
    SearchJob,
    SearchSettings,
    configuration_key,
    execute_search,
    number_token,
)

SEARCH_NAME = "ruta-c-taguchi-l9-v3-bs32"
LABEL_LEVEL = 2
SEEDS = (42,)
MAX_WORKERS = 2
BATCH_SIZE = 32
EPOCHS = 10
MAX_LENGTH = 512
LEARNING_RATE_LEVELS = (1e-5, 2e-5, 5e-5)
WEIGHT_DECAY_LEVELS = (0.0, 1e-2, 1e-1)
MAX_GRAD_NORM_LEVELS = (0.5, 1.0, 2.0)
GRADIENT_ACCUMULATION_LEVELS = (1, 2, 4)
TAGUCHI_L9 = (
    (1, 1, 1, 1), (1, 2, 2, 2), (1, 3, 3, 3),
    (2, 1, 2, 3), (2, 2, 3, 1), (2, 3, 1, 2),
    (3, 1, 3, 2), (3, 2, 1, 3), (3, 3, 2, 1),
)


@dataclass(frozen=True)
class SearchCombination:
    matrix_row: int
    learning_rate: float
    gradient_accumulation_steps: int
    weight_decay: float
    max_grad_norm: float

    @property
    def key(self) -> str:
        return configuration_key(asdict(self))


def generate_combinations() -> list[SearchCombination]:
    return [
        SearchCombination(
            row, LEARNING_RATE_LEVELS[lr - 1],
            GRADIENT_ACCUMULATION_LEVELS[acc - 1],
            WEIGHT_DECAY_LEVELS[wd - 1], MAX_GRAD_NORM_LEVELS[clip - 1],
        )
        for row, (lr, wd, clip, acc) in enumerate(TAGUCHI_L9, start=1)
    ]


def _build_run_id(combination: SearchCombination, seed: int) -> str:
    return "-".join((
        "rc-grid-v3", f"l{LABEL_LEVEL}", f"r{combination.matrix_row:02d}",
        f"lr{number_token(combination.learning_rate)}", f"bs{BATCH_SIZE}",
        f"acc{combination.gradient_accumulation_steps}", f"e{EPOCHS}",
        f"wd{number_token(combination.weight_decay)}",
        f"clip{number_token(combination.max_grad_norm)}", f"ml{MAX_LENGTH}", f"s{seed}",
    ))


def main() -> None:
    settings = SearchSettings(
        name=SEARCH_NAME, project_root=PART3_DIR.parent, part3_dir=PART3_DIR,
        output_dir=PART3_DIR / "resultados" / "ruta_c" / "busquedas" / SEARCH_NAME,
        level=LABEL_LEVEL, max_length=MAX_LENGTH,
        max_workers=MAX_WORKERS, include_clip=True,
    )
    jobs = [
        SearchJob(
            matrix_row=combo.matrix_row, config_key=combo.key,
            run_id=_build_run_id(combo, seed), seed=seed,
            learning_rate=combo.learning_rate, weight_decay=combo.weight_decay,
            batch_size=BATCH_SIZE, accumulation=combo.gradient_accumulation_steps,
            epochs=EPOCHS, max_grad_norm=combo.max_grad_norm,
        )
        for combo in generate_combinations() for seed in SEEDS
    ]
    execute_search(settings, jobs)


if __name__ == "__main__":
    main()
