"""Búsqueda reanudable de hiperparámetros para la Ruta B."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import random
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast
from urllib import error, request

import pandas as pd
import torch
from torch.optim import SGD, Adam, AdamW, Optimizer, RMSprop

PART3_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PART3_DIR.parent
if str(PART3_DIR) not in sys.path:
    sys.path.insert(0, str(PART3_DIR))

from parte3 import (
    ActivationName,
    BestCheckpointConfig,
    ClassWeighting,
    DataLoaderConfig,
    DeviceRequest,
    LossConfig,
    TrainingConfig,
    build_classification_loss,
    build_route_b_dataloaders,
    build_route_b_mlp,
    build_route_b_run_id,
    load_minilm_data,
    resolve_device,
    seed_everything,
    train_classifier,
)

TEMP_RESULTS_DIR = PART3_DIR / "resultados_temporales"

# =============================================================================
# ESPACIO DE BÚSQUEDA EDITABLE
# Se selecciona un subconjunto reproducible del producto cartesiano. Cada pareja
# configuración-semilla tiene una clave propia, por lo que la ejecución es reanudable.
# =============================================================================

SEARCH_NAME = "ruta-b-grid-v1"
LABEL_LEVEL = 2
SEEDS = (7, 17, 73, 101, 137)
EPOCHS = 30
RETRY_FAILED = True
CONTINUE_ON_ERROR = True

HIDDEN_DIMS_OPTIONS = (
    (64,),
    (128,),
    (256,),
    (128, 64),
    (256, 128),
)
# Decisiones fijadas: no se comparan activaciones, optimizadores, learning rate
# ni weight decay. Sigmoid se mantiene para obtener superficies más suaves.
ACTIVATION_OPTIONS = ("sigmoid",)
DROPOUT_OPTIONS = (0.1, )
CLASS_WEIGHTING_OPTIONS = ("none",)
OPTIMIZER_OPTIONS = ("adamw",)
LEARNING_RATE_OPTIONS = (1e-3,)
WEIGHT_DECAY_OPTIONS = (1e-2,)
BATCH_SIZE_OPTIONS = (512,)
SEARCH_SEED = 42
MAX_CONFIGURATIONS = 18

DEVICE: DeviceRequest = "auto"
NUM_WORKERS = 0
# Esta grid se ejecuta sin TensorBoard; los historiales se consolidan al finalizar.
TENSORBOARD_ENABLED = False
TENSORBOARD_URL = "http://localhost:6006"

# Todos los resultados de búsqueda son temporales y están ignorados por Git.
SEARCH_DIR = TEMP_RESULTS_DIR / "busquedas" / SEARCH_NAME
RUNS_DIR = SEARCH_DIR / "runs"
SUMMARY_PATH = SEARCH_DIR / "resultados.csv"
LEADERBOARD_PATH = SEARCH_DIR / "ranking.csv"
ERROR_LOG_PATH = SEARCH_DIR / "errores.log"
TENSORBOARD_DIR = TEMP_RESULTS_DIR / "tensorboard" / SEARCH_NAME
CHECKPOINTS_DIR = PART3_DIR / "resultados" / "ruta_b" / "checkpoints" / SEARCH_NAME

# =============================================================================
# FIN DEL ESPACIO EDITABLE
# =============================================================================


@dataclass(frozen=True)
class SearchCombination:
    """Una combinación completa y hashable del espacio de búsqueda."""

    hidden_dims: tuple[int, ...]
    activation: str
    dropout: float
    class_weighting: str
    optimizer: str
    learning_rate: float
    weight_decay: float
    batch_size: int

    @property
    def key(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class SeededRun:
    """Una configuración finalista evaluada con una semilla concreta."""

    combination: SearchCombination
    seed: int

    def __post_init__(self) -> None:
        if self.seed < 0:
            raise ValueError("seed no puede ser negativa")

    @property
    def key(self) -> str:
        return f"cfg-{self.combination.key}-s{self.seed}"


def generate_combinations(
    *,
    hidden_dims_options: tuple[tuple[int, ...], ...],
    activation_options: tuple[str, ...],
    dropout_options: tuple[float, ...],
    class_weighting_options: tuple[str, ...],
    optimizer_options: tuple[str, ...],
    learning_rate_options: tuple[float, ...],
    weight_decay_options: tuple[float, ...],
    batch_size_options: tuple[int, ...],
) -> list[SearchCombination]:
    """Materializa una vez el producto cartesiano editable."""
    return [
        SearchCombination(*values)
        for values in itertools.product(
            hidden_dims_options,
            activation_options,
            dropout_options,
            class_weighting_options,
            optimizer_options,
            learning_rate_options,
            weight_decay_options,
            batch_size_options,
        )
    ]


def select_combinations(
    combinations: list[SearchCombination],
    *,
    max_runs: int | None,
    seed: int,
) -> list[SearchCombination]:
    """Baraja de forma reproducible y limita sin reemplazo."""
    if max_runs is not None and max_runs < 1:
        raise ValueError("max_runs debe ser positivo o None")
    selected = list(combinations)
    random.Random(seed).shuffle(selected)
    return selected if max_runs is None else selected[:max_runs]


def main() -> None:
    """Ejecuta o reanuda la búsqueda y actualiza el ranking tras cada run."""
    if TENSORBOARD_ENABLED:
        _require_tensorboard(TENSORBOARD_URL)

    all_combinations = generate_combinations(
        hidden_dims_options=HIDDEN_DIMS_OPTIONS,
        activation_options=ACTIVATION_OPTIONS,
        dropout_options=DROPOUT_OPTIONS,
        class_weighting_options=CLASS_WEIGHTING_OPTIONS,
        optimizer_options=OPTIMIZER_OPTIONS,
        learning_rate_options=LEARNING_RATE_OPTIONS,
        weight_decay_options=WEIGHT_DECAY_OPTIONS,
        batch_size_options=BATCH_SIZE_OPTIONS,
    )
    selected_combinations = select_combinations(
        all_combinations,
        max_runs=MAX_CONFIGURATIONS,
        seed=SEARCH_SEED,
    )
    plan = [
        SeededRun(combination, seed)
        for combination in selected_combinations
        for seed in SEEDS
    ]
    completed = _completed_keys(SUMMARY_PATH, retry_failed=RETRY_FAILED)
    pending = [run for run in plan if run.key not in completed]

    print(f"Configuraciones seleccionadas: {len(selected_combinations):,}")
    print(f"Semillas por configuración: {len(SEEDS):,}")
    print(f"Runs seleccionados: {len(plan):,}")
    print(f"Ya registrados: {len(plan) - len(pending):,}")
    print(f"Pendientes en esta ejecución: {len(pending):,}")
    print(f"Resumen incremental: {SUMMARY_PATH}")
    print(f"Ranking: {LEADERBOARD_PATH}")
    if not pending:
        print("No quedan configuraciones pendientes para este SEARCH_NAME.")
        return

    SEARCH_DIR.mkdir(parents=True, exist_ok=True)
    seed_everything(SEEDS[0])
    device = resolve_device(DEVICE)
    print(f"Cargando MiniLM congelado una sola vez en {device}...")
    data = load_minilm_data(project_root=PROJECT_ROOT, level=LABEL_LEVEL)
    search_start = time.perf_counter()

    for position, seeded_run in enumerate(pending, start=1):
        combination = seeded_run.combination
        seed = seeded_run.seed
        run_start = time.perf_counter()
        print(
            f"\n[{position}/{len(pending)}] {seeded_run.key} · "
            f"{_combination_description(combination, seed=seed)}"
        )
        try:
            seed_everything(seed)
            dataloaders = build_route_b_dataloaders(
                data,
                DataLoaderConfig(
                    batch_size=combination.batch_size,
                    num_workers=NUM_WORKERS,
                    pin_memory=None,
                    seed=seed,
                ),
            )
            model = build_route_b_mlp(
                data,
                hidden_dims=combination.hidden_dims,
                activation=cast("ActivationName", combination.activation),
                dropout=combination.dropout,
            )
            loss_function, _ = build_classification_loss(
                train_labels=data.splits["train"].label_indices,
                num_classes=len(data.classes.classes),
                config=LossConfig(
                    class_weighting=cast(
                        "ClassWeighting",
                        combination.class_weighting,
                    )
                ),
                device=device,
            )
            optimizer = _build_optimizer(combination, model)
            run_id = build_route_b_run_id(
                level=LABEL_LEVEL,
                hidden_dims=combination.hidden_dims,
                activation=combination.activation,
                dropout=combination.dropout,
                class_weighting=combination.class_weighting,
                optimizer_name=combination.optimizer,
                learning_rate=combination.learning_rate,
                weight_decay=combination.weight_decay,
                batch_size=combination.batch_size,
                epochs=EPOCHS,
                seed=seed,
            )
            result = train_classifier(
                model=model,
                train_loader=dataloaders.loaders["train"],
                validation_loader=dataloaders.loaders["validation"],
                loss_function=loss_function,
                optimizer=optimizer,
                config=TrainingConfig(
                    epochs=EPOCHS,
                    run_id=run_id,
                    storage_id=seeded_run.key,
                    output_dir=RUNS_DIR,
                    device=DEVICE,
                    seed=seed,
                    tensorboard_enabled=TENSORBOARD_ENABLED,
                    tensorboard_log_dir=TENSORBOARD_DIR,
                    best_checkpoint=BestCheckpointConfig(
                        path=CHECKPOINTS_DIR / seeded_run.key / "best_model.pt",
                        classes=data.classes.classes,
                        metadata={
                            "route": "B",
                            "label_level": LABEL_LEVEL,
                            "config_key": combination.key,
                            "run_id": run_id,
                            "model": model.config.to_dict(),
                            "representation": "frozen_minilm",
                            "minilm": {
                                "encoder": data.input_metadata.encoder,
                                "pooling": data.input_metadata.pooling,
                                "max_length": data.input_metadata.max_length,
                                "length_policy": data.input_metadata.length_policy,
                                "frozen": data.input_metadata.frozen,
                            },
                            "loss": {
                                "class_weighting": combination.class_weighting,
                            },
                            "optimizer": {
                                "name": combination.optimizer,
                                "learning_rate": combination.learning_rate,
                                "weight_decay": combination.weight_decay,
                            },
                            "training": {
                                "batch_size": combination.batch_size,
                                "epochs": EPOCHS,
                                "seed": seed,
                                "selection": "best_validation_macro_f1",
                            },
                        },
                    ),
                ),
            )
            best = max(
                result.history.records,
                key=lambda metrics: metrics.validation_macro_f1,
            )
            row = _result_row(
                combination=combination,
                seed=seed,
                run_id=run_id,
                status="ok",
                best_epoch=best.epoch,
                validation_loss=best.validation_loss,
                validation_accuracy=best.validation_accuracy,
                validation_macro_f1=best.validation_macro_f1,
                train_macro_f1=best.train_macro_f1,
                elapsed_seconds=result.total_seconds,
                device=str(result.device),
                error_message="",
            )
            print(
                f"OK · best epoch={best.epoch} · "
                f"macro-F1={best.validation_macro_f1:.6f}"
            )
        except Exception as exception:
            elapsed = time.perf_counter() - run_start
            row = _result_row(
                combination=combination,
                seed=seed,
                run_id="",
                status="error",
                best_epoch="",
                validation_loss="",
                validation_accuracy="",
                validation_macro_f1="",
                train_macro_f1="",
                elapsed_seconds=elapsed,
                device=str(device),
                error_message=f"{type(exception).__name__}: {exception}",
            )
            _append_error(combination, seed, exception)
            print(f"ERROR · {row['error_message']}")
            if not CONTINUE_ON_ERROR:
                raise
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        _append_summary(row)
        _update_leaderboard()
        elapsed_search = time.perf_counter() - search_start
        average = elapsed_search / position
        remaining = average * (len(pending) - position)
        print(
            f"Progreso guardado · media={average:.1f}s/run · "
            f"ETA={_format_duration(remaining)}"
        )

    print("\nBúsqueda terminada.")
    print(f"Ranking final: {LEADERBOARD_PATH}")
    _print_winner()


def _build_optimizer(
    combination: SearchCombination,
    model: torch.nn.Module,
) -> Optimizer:
    parameters = model.parameters()
    if combination.optimizer == "adamw":
        return AdamW(
            parameters,
            lr=combination.learning_rate,
            weight_decay=combination.weight_decay,
        )
    if combination.optimizer == "adam":
        return Adam(
            parameters,
            lr=combination.learning_rate,
            weight_decay=combination.weight_decay,
        )
    if combination.optimizer == "rmsprop":
        return RMSprop(
            parameters,
            lr=combination.learning_rate,
            weight_decay=combination.weight_decay,
            momentum=0.9,
        )
    if combination.optimizer == "sgd":
        return SGD(
            parameters,
            lr=combination.learning_rate,
            weight_decay=combination.weight_decay,
            momentum=0.9,
            nesterov=True,
        )
    raise ValueError(f"Optimizador no soportado: {combination.optimizer}")


def _result_row(
    *,
    combination: SearchCombination,
    seed: int,
    run_id: str,
    status: str,
    best_epoch: int | str,
    validation_loss: float | str,
    validation_accuracy: float | str,
    validation_macro_f1: float | str,
    train_macro_f1: float | str,
    elapsed_seconds: float,
    device: str,
    error_message: str,
) -> dict[str, object]:
    return {
        "run_key": f"cfg-{combination.key}-s{seed}",
        "config_key": combination.key,
        "status": status,
        "run_id": run_id,
        "hidden_dims": "x".join(map(str, combination.hidden_dims)),
        "activation": combination.activation,
        "dropout": combination.dropout,
        "class_weighting": combination.class_weighting,
        "optimizer": combination.optimizer,
        "learning_rate": combination.learning_rate,
        "weight_decay": combination.weight_decay,
        "batch_size": combination.batch_size,
        "epochs": EPOCHS,
        "seed": seed,
        "best_epoch": best_epoch,
        "validation_loss": validation_loss,
        "validation_accuracy": validation_accuracy,
        "validation_macro_f1": validation_macro_f1,
        "train_macro_f1_at_best": train_macro_f1,
        "elapsed_seconds": elapsed_seconds,
        "device": device,
        "error_message": error_message,
    }


def _append_summary(row: dict[str, object]) -> None:
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_header = not SUMMARY_PATH.exists()
    with SUMMARY_PATH.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        file.flush()


def _completed_keys(path: Path, *, retry_failed: bool) -> set[str]:
    if not path.is_file():
        return set()
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if retry_failed:
        frame = frame.loc[frame["status"] == "ok"]
    return set(frame["run_key"])


def _update_leaderboard() -> None:
    frame = pd.read_csv(SUMMARY_PATH)
    successful = frame.loc[frame["status"] == "ok"].copy()
    if successful.empty:
        return
    successful["validation_macro_f1"] = pd.to_numeric(
        successful["validation_macro_f1"]
    )
    successful["validation_accuracy"] = pd.to_numeric(
        successful["validation_accuracy"]
    )
    configuration_columns = [
        "config_key",
        "hidden_dims",
        "activation",
        "dropout",
        "class_weighting",
        "optimizer",
        "learning_rate",
        "weight_decay",
        "batch_size",
        "epochs",
    ]
    ranking = successful.groupby(configuration_columns, as_index=False).agg(
        runs_completed=("seed", "count"),
        macro_f1_mean=("validation_macro_f1", "mean"),
        macro_f1_std=("validation_macro_f1", "std"),
        macro_f1_min=("validation_macro_f1", "min"),
        macro_f1_max=("validation_macro_f1", "max"),
        accuracy_mean=("validation_accuracy", "mean"),
    )
    ranking["macro_f1_std"] = ranking["macro_f1_std"].fillna(0.0)
    ranking = ranking.sort_values(
        ["macro_f1_mean", "macro_f1_min"],
        ascending=[False, False],
    )
    temporary = LEADERBOARD_PATH.with_suffix(".tmp")
    ranking.to_csv(temporary, index=False, encoding="utf-8")
    temporary.replace(LEADERBOARD_PATH)


def _append_error(
    combination: SearchCombination,
    seed: int,
    exception: Exception,
) -> None:
    ERROR_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with ERROR_LOG_PATH.open("a", encoding="utf-8") as file:
        file.write(f"\n--- cfg-{combination.key}-s{seed} ---\n")
        file.write(_combination_description(combination, seed=seed))
        file.write("\n")
        traceback.print_exception(exception, file=file)


def _print_winner() -> None:
    if not LEADERBOARD_PATH.is_file():
        print("No hubo runs correctos.")
        return
    winner = pd.read_csv(LEADERBOARD_PATH).iloc[0]
    print(
        "Mejor configuración por promedio: "
        f"macro-F1={winner['macro_f1_mean']:.6f} "
        f"± {winner['macro_f1_std']:.6f} · "
        f"config_key={winner['config_key']} · "
        f"runs={int(winner['runs_completed'])}"
    )


def _combination_description(
    combination: SearchCombination,
    *,
    seed: int,
) -> str:
    return (
        f"seed={seed}, hidden={combination.hidden_dims}, "
        f"activation={combination.activation}, "
        f"dropout={combination.dropout}, weights={combination.class_weighting}, "
        f"optimizer={combination.optimizer}, lr={combination.learning_rate}, "
        f"wd={combination.weight_decay}, batch={combination.batch_size}"
    )


def _format_duration(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def _require_tensorboard(url: str) -> None:
    try:
        with request.urlopen(url, timeout=2) as response:
            if response.status >= 400:
                raise RuntimeError(
                    f"TensorBoard respondió con estado HTTP {response.status}"
                )
    except (OSError, error.URLError) as connection_error:
        command = (
            'python -m tensorboard.main --logdir '
            '"jesus (PARTE 3)/resultados_temporales/tensorboard" --port 6006'
        )
        raise RuntimeError(
            f"TensorBoard no está disponible en {url}. Inícialo con:\n{command}"
        ) from connection_error


if __name__ == "__main__":
    main()
