"""Carga y valida las entradas de la MLP sobre MiniLM congelado."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .data import (
    EXPECTED_SPLIT_SIZES,
    SPLITS,
    ClassMapping,
    DataContractError,
    LabelLevel,
    SplitData,
    SplitName,
)

DEFAULT_MINILM_DIMENSION = 384


@dataclass(frozen=True)
class RouteBPaths:
    """Rutas de los artefactos necesarios para la MLP sobre MiniLM."""

    classes: Path
    indices_dir: Path
    vectors_dir: Path
    encoder_config: Path
    source_splits: Path

    @classmethod
    def from_project_root(cls, project_root: Path) -> RouteBPaths:
        results = project_root / "dani (PARTE 2)" / "resultados"
        vectors_dir = results / "contextuales" / "minilm"
        return cls(
            classes=results / "comun" / "clases.json",
            indices_dir=results / "comun",
            vectors_dir=vectors_dir,
            encoder_config=vectors_dir / "configuracion_minilm.json",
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
        return self.vectors_dir / f"minilm_{split}.npy"


@dataclass(frozen=True)
class MiniLMInputMetadata:
    """Contrato del encoder congelado usado para generar los embeddings."""

    encoder: str
    pooling: str
    max_length: int
    length_policy: str
    frozen: bool


@dataclass(frozen=True)
class RouteBData:
    """Datos validados de las tres particiones de la Ruta B."""

    classes: ClassMapping
    splits: dict[SplitName, SplitData]
    input_dim: int
    input_metadata: MiniLMInputMetadata


def _required_string(payload: Mapping[str, Any], key: str, path: Path) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value.strip():
        raise DataContractError(f"{path} no contiene un valor válido en {key!r}")
    return value


def _load_input_metadata(path: Path) -> MiniLMInputMetadata:
    if not path.is_file():
        raise FileNotFoundError(f"No existe la configuración de MiniLM: {path}")

    with path.open("r", encoding="utf-8") as file:
        payload = json.load(file)
    if not isinstance(payload, dict):
        raise DataContractError(f"La configuración de MiniLM no es un objeto: {path}")

    representation = _required_string(payload, "representacion", path)
    if representation.lower() != "minilm":
        raise DataContractError(
            f"Representación inesperada en {path}: {representation!r}"
        )

    max_length = payload.get("longitud_maxima")
    if not isinstance(max_length, int) or isinstance(max_length, bool) or max_length <= 0:
        raise DataContractError(f"{path} no contiene una longitud_maxima positiva")

    weights = _required_string(payload, "pesos", path)
    frozen = "congelado" in weights.lower() and "fine-tuning" in weights.lower()
    if not frozen:
        raise DataContractError(
            f"La configuración no acredita pesos MiniLM congelados: {weights!r}"
        )

    return MiniLMInputMetadata(
        encoder=_required_string(payload, "encoder", path),
        pooling=_required_string(payload, "pooling", path),
        max_length=max_length,
        length_policy=_required_string(payload, "politica_longitud", path),
        frozen=True,
    )


def _load_split(
    paths: RouteBPaths,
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
            f"Dimensión MiniLM inesperada en {split}: "
            f"esperada={expected_dimension}, recibida={features.shape[1]}"
        )
    if features.dtype != np.float32:
        raise DataContractError(
            f"Los vectores MiniLM de {split} deben ser float32: {features.dtype}"
        )
    if not np.isfinite(features).all():
        raise DataContractError(f"Hay NaN o infinitos en los vectores de {split}")

    project_ids = indices["projectID"].astype(str).to_numpy(dtype=str)
    level1_codes = indices["y_level1_code"].astype(str).to_numpy(dtype=str)
    level2_codes = indices["y_level2_code"].astype(str).to_numpy(dtype=str)
    label_codes = level1_codes if classes.level == 1 else level2_codes

    return SplitData(
        name=split,
        project_ids=project_ids,
        level1_codes=level1_codes,
        level2_codes=level2_codes,
        label_codes=label_codes,
        label_indices=classes.encode(label_codes),
        features=np.ascontiguousarray(features),
    )


def _validate_disjoint_ids(splits: Mapping[SplitName, SplitData]) -> None:
    ids = {name: set(data.project_ids.tolist()) for name, data in splits.items()}
    for index, left in enumerate(SPLITS):
        for right in SPLITS[index + 1 :]:
            overlap = ids[left] & ids[right]
            if overlap:
                raise DataContractError(
                    f"Los splits {left} y {right} comparten projectID: "
                    f"{sorted(overlap)[:5]}"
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


def load_minilm_data(
    project_root: Path,
    level: LabelLevel = 2,
    expected_dimension: int = DEFAULT_MINILM_DIMENSION,
    expected_split_sizes: Mapping[SplitName, int] | None = EXPECTED_SPLIT_SIZES,
    require_all_classes: bool = True,
    validate_part1: bool = True,
) -> RouteBData:
    """Carga MiniLM congelado sin reordenar ni transformar sus vectores."""
    if level not in (1, 2):
        raise ValueError("level debe ser 1 o 2")
    if expected_dimension <= 0:
        raise ValueError("expected_dimension debe ser positiva")

    paths = RouteBPaths.from_project_root(project_root.resolve())
    classes = ClassMapping.from_json(paths.classes, level)
    input_metadata = _load_input_metadata(paths.encoder_config)
    splits: dict[SplitName, SplitData] = {
        split: _load_split(paths, split, classes, expected_dimension)
        for split in SPLITS
    }

    _validate_disjoint_ids(splits)
    _validate_expected_sizes(splits, expected_split_sizes)
    _validate_class_coverage(splits, classes, require_all_classes)
    if validate_part1:
        _validate_against_part1(paths.source_splits, splits)

    return RouteBData(
        classes=classes,
        splits=splits,
        input_dim=expected_dimension,
        input_metadata=input_metadata,
    )
