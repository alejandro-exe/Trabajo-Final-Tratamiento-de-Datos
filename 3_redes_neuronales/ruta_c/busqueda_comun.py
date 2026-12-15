"""Ejecución, reanudación y persistencia compartidas de búsquedas Ruta C."""

from __future__ import annotations

import csv
import hashlib
import json
import multiprocessing
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib import error, request

import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoTokenizer

from parte3.data import LabelLevel
from parte3.data_c import load_text_data
from parte3.loaders import DataLoaderConfig
from parte3.loaders_c import build_route_c_dataloaders
from parte3.model_c import build_route_c_model
from parte3.trainer_c import RouteCTrainingConfig, train_route_c

_WORKER_POSITION = 0


@dataclass(frozen=True)
class SearchSettings:
    name: str
    project_root: Path
    part3_dir: Path
    output_dir: Path
    level: LabelLevel = 2
    checkpoint: str = "sentence-transformers/all-MiniLM-L6-v2"
    max_length: int = 512
    device: str = "auto"
    use_bf16: bool = True
    tensorboard_enabled: bool = True
    tensorboard_url: str = "http://localhost:6006"
    retry_failed: bool = True
    continue_on_error: bool = True
    max_workers: int = 2
    include_clip: bool = False

    @property
    def search_dir(self) -> Path:
        return self.part3_dir / "resultados_temporales" / "busquedas" / self.name

    @property
    def tensorboard_dir(self) -> Path:
        return self.part3_dir / "resultados_temporales" / "tensorboard" / self.name

    @property
    def summary_path(self) -> Path:
        return self.search_dir / "resultados.csv"

    @property
    def leaderboard_path(self) -> Path:
        return self.search_dir / "ranking.csv"

    @property
    def error_log_path(self) -> Path:
        return self.search_dir / "errores.log"


@dataclass(frozen=True)
class SearchJob:
    matrix_row: int
    config_key: str
    run_id: str
    seed: int
    learning_rate: float
    weight_decay: float
    batch_size: int
    accumulation: int
    epochs: int
    max_grad_norm: float

    @property
    def key(self) -> str:
        return f"cfg-{self.config_key}-s{self.seed}"

    @property
    def effective_batch_size(self) -> int:
        return self.batch_size * self.accumulation


@dataclass(frozen=True)
class LegacyCombination:
    """Esquema histórico de las filas v1 y v2; no alterar sus hashes."""

    matrix_row: int
    learning_rate: float
    effective_batch_size: int
    epochs: int
    weight_decay: float

    @property
    def key(self) -> str:
        return configuration_key(asdict(self))


def generate_legacy_combinations(
    matrix: tuple[tuple[int, int, int, int], ...],
    learning_rates: tuple[float, ...],
    effective_batches: tuple[int, ...],
    epochs: tuple[int, ...],
    weight_decays: tuple[float, ...],
) -> list[LegacyCombination]:
    return [
        LegacyCombination(
            row, learning_rates[lr - 1], effective_batches[batch - 1],
            epochs[epoch - 1], weight_decays[wd - 1],
        )
        for row, (lr, batch, epoch, wd) in enumerate(matrix, start=1)
    ]


def build_legacy_run_id(
    combination: LegacyCombination, seed: int, level: int, max_length: int,
) -> str:
    return "-".join((
        "rc-grid-v1", f"l{level}", f"r{combination.matrix_row:02d}",
        f"lr{number_token(combination.learning_rate)}",
        f"ebs{combination.effective_batch_size}", f"e{combination.epochs}",
        f"wd{number_token(combination.weight_decay)}", f"ml{max_length}", f"s{seed}",
    ))


def make_legacy_jobs(
    combinations: list[LegacyCombination], seeds: tuple[int, ...],
    *, batch_size: int, max_grad_norm: float, level: int, max_length: int,
) -> list[SearchJob]:
    if any(combo.effective_batch_size % batch_size for combo in combinations):
        raise ValueError("El batch efectivo debe ser múltiplo de BATCH_SIZE")
    return [
        SearchJob(
            matrix_row=combo.matrix_row, config_key=combo.key,
            run_id=build_legacy_run_id(combo, seed, level, max_length), seed=seed,
            learning_rate=combo.learning_rate, weight_decay=combo.weight_decay,
            batch_size=batch_size,
            accumulation=combo.effective_batch_size // batch_size,
            epochs=combo.epochs, max_grad_norm=max_grad_norm,
        )
        for combo in combinations for seed in seeds
    ]


def configuration_key(values: dict[str, object]) -> str:
    """Mantiene el hash histórico de los diccionarios de cada versión."""
    payload = json.dumps(values, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def number_token(value: float) -> str:
    return format(value, ".8g").replace(".", "p").replace("-", "m").replace("+", "")


def _init_worker(positions: multiprocessing.Queue) -> None:
    global _WORKER_POSITION
    _WORKER_POSITION = positions.get()


def run_one(job: SearchJob, settings: SearchSettings) -> tuple[dict[str, object], str]:
    """Ejecuta una configuración completa; solo escribe en rutas exclusivas."""
    started = time.perf_counter()
    try:
        if job.accumulation < 1 or job.batch_size < 1 or job.max_grad_norm <= 0:
            raise ValueError("Batch, acumulación y clipping deben ser positivos")
        torch.manual_seed(job.seed)
        data = load_text_data(settings.project_root, level=settings.level)
        tokenizer = AutoTokenizer.from_pretrained(settings.checkpoint, use_fast=True)
        loaders = build_route_c_dataloaders(
            data,
            tokenizer,
            DataLoaderConfig(batch_size=job.batch_size, seed=job.seed),
            max_length=settings.max_length,
        )
        model = build_route_c_model(data, settings.checkpoint)
        metadata = {
            "route": "C", "label_level": settings.level,
            "run_id": job.run_id, "config_key": job.config_key,
            "matrix_row": job.matrix_row,
            "pretrained_checkpoint": settings.checkpoint,
            "max_length": settings.max_length,
            "truncation": True, "padding": "dynamic",
            "training": {
                "batch_size": job.batch_size,
                "effective_batch_size": job.effective_batch_size,
                "gradient_accumulation_steps": job.accumulation,
                "epochs": job.epochs,
                "learning_rate": job.learning_rate,
                "weight_decay": job.weight_decay,
                "max_grad_norm": job.max_grad_norm,
                "seed": job.seed,
                "selection": "best_validation_macro_f1",
            },
        }
        result = train_route_c(
            model=model, tokenizer=tokenizer,
            train_loader=loaders.loaders["train"],
            validation_loader=loaders.loaders["validation"],
            config=RouteCTrainingConfig(
                epochs=job.epochs,
                learning_rate=job.learning_rate,
                weight_decay=job.weight_decay,
                gradient_accumulation_steps=job.accumulation,
                max_grad_norm=job.max_grad_norm,
                seed=job.seed,
                device=settings.device,
                use_bf16=settings.use_bf16,
                output_dir=settings.output_dir,
                run_id=job.run_id,
                tensorboard_enabled=settings.tensorboard_enabled,
                tensorboard_log_dir=settings.tensorboard_dir,
                progress_position=_WORKER_POSITION,
            ),
            checkpoint_metadata=metadata,
        )
        best = result.history.loc[result.history["validation_macro_f1"].idxmax()]
        return _result_row(
            job, settings, status="ok", elapsed_seconds=time.perf_counter() - started,
            best_epoch=int(best["epoch"]),
            validation_loss=float(best["validation_loss"]),
            validation_accuracy=float(best["validation_accuracy"]),
            validation_macro_f1=float(best["validation_macro_f1"]),
            train_macro_f1=float(best["train_macro_f1"]),
            device=str(result.device), error_message="",
        ), ""
    except Exception as exception:  # noqa: BLE001 - frontera del proceso: devolver error serializable
        return _result_row(
            job, settings, status="error", elapsed_seconds=time.perf_counter() - started,
            error_message=f"{type(exception).__name__}: {exception}",
        ), traceback.format_exc()
    finally:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _result_row(
    job: SearchJob,
    settings: SearchSettings,
    *,
    status: str,
    elapsed_seconds: float,
    best_epoch: int | str = "",
    validation_loss: float | str = "",
    validation_accuracy: float | str = "",
    validation_macro_f1: float | str = "",
    train_macro_f1: float | str = "",
    device: str = "",
    error_message: str = "",
) -> dict[str, object]:
    row: dict[str, object] = {
        "run_key": job.key,
        "config_key": job.config_key,
        "matrix_row": job.matrix_row,
        "status": status,
        "run_id": job.run_id,
        "learning_rate": job.learning_rate,
        "effective_batch_size": job.effective_batch_size,
        "batch_size": job.batch_size,
        "gradient_accumulation_steps": job.accumulation,
        "epochs": job.epochs,
        "weight_decay": job.weight_decay,
    }
    if settings.include_clip:
        row["max_grad_norm"] = job.max_grad_norm
    row.update({
        "max_length": settings.max_length,
        "seed": job.seed,
        "best_epoch": best_epoch,
        "validation_loss": validation_loss,
        "validation_accuracy": validation_accuracy,
        "validation_macro_f1": validation_macro_f1,
        "train_macro_f1_at_best": train_macro_f1,
        "elapsed_seconds": elapsed_seconds,
        "device": device,
        "error_message": error_message,
    })
    return row


def _completed_keys(settings: SearchSettings) -> set[str]:
    if not settings.summary_path.is_file():
        return set()
    frame = pd.read_csv(settings.summary_path, dtype=str, keep_default_na=False)
    if settings.retry_failed:
        frame = frame.loc[frame["status"] == "ok"]
    return set(frame["run_key"])


def _append_summary(settings: SearchSettings, row: dict[str, object]) -> None:
    settings.search_dir.mkdir(parents=True, exist_ok=True)
    write_header = not settings.summary_path.exists()
    with settings.summary_path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
        file.flush()


def _update_leaderboard(settings: SearchSettings) -> None:
    frame = pd.read_csv(settings.summary_path)
    successful = frame.loc[frame["status"] == "ok"].copy()
    if successful.empty:
        return
    successful["validation_macro_f1"] = pd.to_numeric(successful["validation_macro_f1"])
    successful["validation_accuracy"] = pd.to_numeric(successful["validation_accuracy"])
    grouping = [
        "config_key", "matrix_row", "learning_rate", "effective_batch_size",
        "batch_size", "gradient_accumulation_steps", "epochs", "weight_decay",
    ]
    if settings.include_clip:
        grouping.append("max_grad_norm")
    grouping.append("max_length")
    ranking = successful.groupby(grouping, as_index=False).agg(
        runs_completed=("seed", "count"),
        macro_f1_mean=("validation_macro_f1", "mean"),
        macro_f1_std=("validation_macro_f1", "std"),
        macro_f1_min=("validation_macro_f1", "min"),
        macro_f1_max=("validation_macro_f1", "max"),
        accuracy_mean=("validation_accuracy", "mean"),
    )
    ranking["macro_f1_std"] = ranking["macro_f1_std"].fillna(0.0)
    ranking = ranking.sort_values(
        ["macro_f1_mean", "macro_f1_min"], ascending=[False, False]
    )
    temporary = settings.leaderboard_path.with_suffix(".tmp")
    ranking.to_csv(temporary, index=False, encoding="utf-8")
    temporary.replace(settings.leaderboard_path)


def _append_error(settings: SearchSettings, job: SearchJob, error_trace: str) -> None:
    settings.search_dir.mkdir(parents=True, exist_ok=True)
    with settings.error_log_path.open("a", encoding="utf-8") as file:
        file.write(f"\n--- {job.key} ---\n{error_trace}\n")


def _require_tensorboard(settings: SearchSettings) -> None:
    try:
        with request.urlopen(settings.tensorboard_url, timeout=2) as response:
            if response.status >= 400:
                raise RuntimeError(f"TensorBoard respondió con HTTP {response.status}")
    except (OSError, error.URLError) as connection_error:
        command = (
            "python -m tensorboard.main --logdir "
            f'"{settings.tensorboard_dir.resolve()}" --port 6006'
        )
        raise RuntimeError(
            f"TensorBoard no está disponible en {settings.tensorboard_url}. "
            f"Inícialo con:\n{command}"
        ) from connection_error


def execute_search(settings: SearchSettings, jobs: list[SearchJob]) -> None:
    """Distribuye runs pendientes; solo el padre actualiza los CSV globales."""
    completed = _completed_keys(settings)
    pending = [job for job in jobs if job.key not in completed]
    print(f"Matriz Taguchi: {settings.name} · nivel={settings.level}")
    print(f"Runs totales: {len(jobs)}, ya registrados: {len(jobs) - len(pending)}")
    print(f"Pendientes: {len(pending)} · TensorBoard: {settings.tensorboard_dir.resolve()}")
    print(f"Resumen: {settings.summary_path} · modelos: {settings.output_dir}")
    if not pending:
        print("No quedan configuraciones pendientes para este SEARCH_NAME.")
        _print_winner(settings)
        return
    if settings.max_workers < 1:
        raise ValueError("max_workers debe ser positivo")
    if len({job.key for job in jobs}) != len(jobs):
        raise ValueError("Hay claves de configuración repetidas")
    if len({job.run_id for job in jobs}) != len(jobs):
        raise ValueError("Hay identificadores de run repetidos")
    if settings.tensorboard_enabled:
        _require_tensorboard(settings)
    settings.search_dir.mkdir(parents=True, exist_ok=True)
    context = multiprocessing.get_context("spawn")
    positions = context.Queue()
    for slot in range(1, min(settings.max_workers, len(pending)) + 1):
        positions.put(slot)
    try:
        with ProcessPoolExecutor(
            max_workers=min(settings.max_workers, len(pending)),
            mp_context=context,
            initializer=_init_worker,
            initargs=(positions,),
        ) as pool:
            futures = {pool.submit(run_one, job, settings): job for job in pending}
            with tqdm(total=len(pending), desc="Runs Ruta C", unit="run", position=0) as progress:
                for future in as_completed(futures):
                    job = futures[future]
                    try:
                        row, error_trace = future.result()
                    except Exception as exception:  # noqa: BLE001 - capturar caída del worker
                        row = _result_row(
                            job, settings, status="error", elapsed_seconds=0.0,
                            error_message=f"{type(exception).__name__}: {exception}",
                        )
                        error_trace = traceback.format_exc()
                    if error_trace:
                        _append_error(settings, job, error_trace)
                    _append_summary(settings, row)
                    _update_leaderboard(settings)
                    progress.update(1)
                    tqdm.write(
                        f"L9-{job.matrix_row} {row['status']} · "
                        f"validation macro-F1={row['validation_macro_f1']} · "
                        f"tiempo={float(str(row['elapsed_seconds'])):.1f}s"
                    )
                    if error_trace and not settings.continue_on_error:
                        raise RuntimeError(f"Falló {job.key}: {row['error_message']}")
    finally:
        positions.close()
    print("Búsqueda Taguchi terminada.")
    _print_winner(settings)


def _print_winner(settings: SearchSettings) -> None:
    if not settings.leaderboard_path.is_file():
        print("No hubo runs correctos.")
        return
    winner = pd.read_csv(settings.leaderboard_path).iloc[0]
    print(
        "Mejor configuración por validation macro-F1: "
        f"{winner['macro_f1_mean']:.6f} · fila L9={int(winner['matrix_row'])} · "
        f"lr={winner['learning_rate']} · "
        f"batch efectivo={int(winner['effective_batch_size'])} · "
        f"epochs={int(winner['epochs'])} · wd={winner['weight_decay']}"
    )
