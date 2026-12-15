"""Carga y valida las entradas compartidas de la ruta MLP sobre Word2Vec."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray

SplitName = Literal["train", "validation", "test"]
LabelLevel = Literal[1, 2]
SPLITS: tuple[SplitName, ...] = ("train", "validation", "test")
EXPECTED_SPLIT_SIZES: Mapping[SplitName, int] = {
    "train": 22_387,
    "validation": 4_797,
    "test": 4_798,
}
DEFAULT_SCALING_TOLERANCE = 1e-4


class DataContractError(ValueError):
    """Indica que un artefacto no respeta el contrato entre las partes 2 y 3."""


@dataclass(frozen=True)
class RouteAPaths:
    """Rutas de los artefactos necesarios para la MLP sobre Word2Vec."""

    classes: Path
    indices_dir: Path
    vectors_dir: Path
    source_splits: Path

    @classmethod
    def from_project_root(cls, project_root: Path) -> RouteAPaths:
        results = project_root / "dani (PARTE 2)" / "resultados"
        return cls(
            classes=results / "comun" / "clases.json",
            indices_dir=results / "comun",
            vectors_dir=results / "word2vec",
            source_splits=(
                project_root
                / "andrea (PARTE 1)"
                / "resultados_persona1"
                / "splits.csv"
            ),
        )

    def indices(self, split: SplitName) -> Path:
        return self.indices_dir / f"indices_{split}.csv"

    def vectors(self, split: SplitName) -> Path:
        return self.vectors_dir / f"word2vec_{split}.npy"


@dataclass(frozen=True)
class ClassMapping:
    """Orden canónico y conversión entre códigos EuroSciVoc e índices."""

    level: LabelLevel
    classes: tuple[str, ...]

    @classmethod
    def from_json(cls, path: Path, level: LabelLevel) -> ClassMapping:
        if not path.is_file():
            raise FileNotFoundError(f"No existe el archivo de clases: {path}")

        with path.open("r", encoding="utf-8") as file:
            payload = json.load(file)

        key = f"level{level}"
        raw_classes = payload.get(key)
        if not isinstance(raw_classes, list) or not raw_classes:
            raise DataContractError(f"{path} no contiene una lista válida en {key!r}")

        classes = tuple(str(code) for code in raw_classes)
        if len(classes) != len(set(classes)):
            raise DataContractError(f"Hay clases duplicadas en {path}, clave {key!r}")

        return cls(level=level, classes=classes)

    @property
    def code_to_index(self) -> dict[str, int]:
        return {code: index for index, code in enumerate(self.classes)}

    def encode(self, codes: NDArray[np.str_]) -> NDArray[np.int64]:
        mapping = self.code_to_index
        unknown = sorted(set(codes.tolist()) - set(mapping))
        if unknown:
            raise DataContractError(
                f"Hay etiquetas de nivel {self.level} fuera de clases.json: {unknown}"
            )
        return np.fromiter(
            (mapping[code] for code in codes),
            dtype=np.int64,
            count=len(codes),
        )

    def decode(self, indices: NDArray[np.integer]) -> NDArray[np.str_]:
        if np.any(indices < 0) or np.any(indices >= len(self.classes)):
            raise DataContractError("Hay índices de clase fuera del rango válido")
        values = np.asarray(self.classes, dtype=str)
        return values[indices]


@dataclass(frozen=True)
class SplitData:
    """Vectores, identificadores y etiquetas alineados de una partición."""

    name: SplitName
    project_ids: NDArray[np.str_]
    level1_codes: NDArray[np.str_]
    level2_codes: NDArray[np.str_]
    label_codes: NDArray[np.str_]
    label_indices: NDArray[np.int64]
    features: NDArray[np.float32]

    def __len__(self) -> int:
        return len(self.project_ids)


@dataclass(frozen=True)
class TrainScalingStats:
    """Resumen de la estandarización de las características de train."""

    max_abs_mean: float
    min_std: float
    max_std: float
    max_abs_std_from_one: float


@dataclass(frozen=True)
class RouteAData:
    """Datos validados de las tres particiones de la ruta A."""

    classes: ClassMapping
    splits: dict[SplitName, SplitData]
    input_dim: int
    train_scaling: TrainScalingStats


def _load_split(
    paths: RouteAPaths,
    split: SplitName,
    classes: ClassMapping,
    expected_dimension: int,
) -> SplitData:
    indices_path = paths.indices(split)
    vectors_path = paths.vectors(split)
    if not indices_path.is_file():
        raise FileNotFoundError(f"No existe el índice de {split}: {indices_path}")
    if not vectors_path.is_file():
        raise FileNotFoundError(f"No existen los vectores de {split}: {vectors_path}")

    required_columns = {"projectID", "y_level1_code", "y_level2_code"}
    indices = pd.read_csv(
        indices_path,
        dtype={column: str for column in required_columns},
    )
    missing_columns = required_columns - set(indices.columns)
    if missing_columns:
        raise DataContractError(
            f"Faltan columnas en {indices_path}: {sorted(missing_columns)}"
        )
    if indices.empty:
        raise DataContractError(f"La partición {split} está vacía")
    if indices.loc[:, list(required_columns)].isna().to_numpy().any():
        raise DataContractError(f"Hay IDs o etiquetas ausentes en {indices_path}")
    if not indices["projectID"].is_unique:
        raise DataContractError(f"Hay projectID duplicados dentro de {split}")

    features = np.load(vectors_path, allow_pickle=False)
    if features.ndim != 2:
        raise DataContractError(
            f"Los vectores de {split} deben tener dos dimensiones: {features.shape}"
        )
    if features.shape[0] != len(indices):
        raise DataContractError(
            f"Número de filas desalineado en {split}: "
            f"vectores={features.shape[0]}, índices={len(indices)}"
        )
    if features.shape[1] != expected_dimension:
        raise DataContractError(
            f"Dimensión Word2Vec inesperada en {split}: "
            f"esperada={expected_dimension}, recibida={features.shape[1]}"
        )
    if not np.issubdtype(features.dtype, np.floating):
        raise DataContractError(
            f"Los vectores de {split} no son de tipo flotante: {features.dtype}"
        )
    if not np.isfinite(features).all():
        raise DataContractError(f"Hay NaN o infinitos en los vectores de {split}")

    project_ids = indices["projectID"].astype(str).to_numpy(dtype=str)
    level1_codes = indices["y_level1_code"].astype(str).to_numpy(dtype=str)
    level2_codes = indices["y_level2_code"].astype(str).to_numpy(dtype=str)
    label_codes = level1_codes if classes.level == 1 else level2_codes
    label_indices = classes.encode(label_codes)

    return SplitData(
        name=split,
        project_ids=project_ids,
        level1_codes=level1_codes,
        level2_codes=level2_codes,
        label_codes=label_codes,
        label_indices=label_indices,
        features=np.ascontiguousarray(features, dtype=np.float32),
    )


def _validate_disjoint_ids(splits: Mapping[SplitName, SplitData]) -> None:
    ids = {name: set(data.project_ids.tolist()) for name, data in splits.items()}
    for index, left in enumerate(SPLITS):
        for right in SPLITS[index + 1 :]:
            overlap = ids[left] & ids[right]
            if overlap:
                examples = sorted(overlap)[:5]
                raise DataContractError(
                    f"Los splits {left} y {right} comparten projectID: {examples}"
                )


def _validate_expected_sizes(
    splits: Mapping[SplitName, SplitData],
    expected_sizes: Mapping[SplitName, int] | None,
) -> None:
    if expected_sizes is None:
        return
    for split in SPLITS:
        expected = expected_sizes.get(split)
        if expected is None:
            raise ValueError(f"Falta el tamaño esperado para {split}")
        actual = len(splits[split])
        if actual != expected:
            raise DataContractError(
                f"Tamaño inesperado en {split}: esperado={expected}, recibido={actual}"
            )


def _validate_class_coverage(
    splits: Mapping[SplitName, SplitData],
    classes: ClassMapping,
    required: bool,
) -> None:
    if not required:
        return
    expected = set(classes.classes)
    for split, data in splits.items():
        missing = sorted(expected - set(data.label_codes.tolist()))
        if missing:
            raise DataContractError(f"Faltan clases en {split}: {missing}")


def _validate_against_part1(
    path: Path,
    splits: Mapping[SplitName, SplitData],
) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"No existe el splits.csv de Parte 1: {path}")

    required_columns = {"projectID", "split", "y_level1_code", "y_level2_code"}
    source = pd.read_csv(
        path,
        dtype={column: str for column in required_columns},
        usecols=list(required_columns),
    )
    if source.loc[:, list(required_columns)].isna().to_numpy().any():
        raise DataContractError(f"Hay valores ausentes en {path}")
    if not source["projectID"].is_unique:
        raise DataContractError(f"Hay projectID duplicados en {path}")
    unknown_splits = sorted(set(source["split"]) - set(SPLITS))
    if unknown_splits:
        raise DataContractError(f"Hay particiones desconocidas en Parte 1: {unknown_splits}")

    for split, actual in splits.items():
        expected = source.loc[source["split"] == split].reset_index(drop=True)
        comparisons = {
            "projectID": actual.project_ids,
            "y_level1_code": actual.level1_codes,
            "y_level2_code": actual.level2_codes,
        }
        for column, received in comparisons.items():
            reference = expected[column].astype(str).to_numpy(dtype=str)
            if not np.array_equal(reference, received):
                raise DataContractError(
                    f"{column} de {split} no coincide fila a fila entre Parte 1 y Parte 2"
                )


def _scaling_stats(features: NDArray[np.float32]) -> TrainScalingStats:
    means = features.mean(axis=0, dtype=np.float64)
    stds = features.std(axis=0, dtype=np.float64)
    return TrainScalingStats(
        max_abs_mean=float(np.abs(means).max()),
        min_std=float(stds.min()),
        max_std=float(stds.max()),
        max_abs_std_from_one=float(np.abs(stds - 1.0).max()),
    )


def _validate_train_scaling(
    stats: TrainScalingStats,
    tolerance: float | None,
) -> None:
    if tolerance is None:
        return
    if tolerance <= 0:
        raise ValueError("scaling_tolerance debe ser positiva o None")
    if stats.max_abs_mean > tolerance:
        raise DataContractError(
            "Word2Vec train no parece centrado: "
            f"max_abs_mean={stats.max_abs_mean:.6g}, tolerancia={tolerance}"
        )
    if stats.max_abs_std_from_one > tolerance:
        raise DataContractError(
            "Word2Vec train no parece estandarizado: "
            f"max_abs_std_from_one={stats.max_abs_std_from_one:.6g}, "
            f"tolerancia={tolerance}"
        )


def load_word2vec_data(
    project_root: Path,
    level: LabelLevel = 2,
    expected_dimension: int = 100,
    expected_split_sizes: Mapping[SplitName, int] | None = EXPECTED_SPLIT_SIZES,
    require_all_classes: bool = True,
    validate_part1: bool = True,
    scaling_tolerance: float | None = DEFAULT_SCALING_TOLERANCE,
) -> RouteAData:
    """Carga Word2Vec sin reordenar filas y falla ante cualquier incoherencia."""
    if level not in (1, 2):
        raise ValueError("level debe ser 1 o 2")
    if expected_dimension <= 0:
        raise ValueError("expected_dimension debe ser positiva")

    paths = RouteAPaths.from_project_root(project_root.resolve())
    classes = ClassMapping.from_json(paths.classes, level)
    splits: dict[SplitName, SplitData] = {
        split: _load_split(paths, split, classes, expected_dimension)
        for split in SPLITS
    }

    _validate_disjoint_ids(splits)
    _validate_expected_sizes(splits, expected_split_sizes)
    _validate_class_coverage(splits, classes, require_all_classes)
    if validate_part1:
        _validate_against_part1(paths.source_splits, splits)

    train_scaling = _scaling_stats(splits["train"].features)
    _validate_train_scaling(train_scaling, scaling_tolerance)

    return RouteAData(
        classes=classes,
        splits=splits,
        input_dim=expected_dimension,
        train_scaling=train_scaling,
    )
