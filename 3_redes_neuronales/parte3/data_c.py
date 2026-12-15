"""Carga y validación de textos originales para la Ruta C."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .data import SPLITS, ClassMapping, DataContractError, LabelLevel, SplitName


@dataclass(frozen=True)
class RouteCPaths:
    prepared_projects: Path
    source_splits: Path
    classes: Path

    @classmethod
    def from_project_root(cls, project_root: Path) -> RouteCPaths:
        return cls(
            prepared_projects=project_root / "andrea (PARTE 1)" / "resultados_persona1" / "prepared_projects.csv",
            source_splits=project_root / "andrea (PARTE 1)" / "resultados_persona1" / "splits.csv",
            classes=project_root / "dani (PARTE 2)" / "resultados" / "comun" / "clases.json",
        )

@dataclass(frozen=True)
class TextSplitData:
    name: SplitName
    project_ids: np.ndarray
    summaries: np.ndarray
    label_codes: np.ndarray
    label_indices: np.ndarray
    row_indices: np.ndarray

    def __len__(self) -> int:
        return len(self.project_ids)

@dataclass(frozen=True)
class RouteCData:
    classes: ClassMapping
    splits: dict[SplitName, TextSplitData]
    label_level: LabelLevel


def load_text_data(project_root: Path, level: LabelLevel = 2) -> RouteCData:
    paths = RouteCPaths.from_project_root(project_root)
    for path in (paths.prepared_projects, paths.source_splits, paths.classes):
        if not path.is_file():
            raise FileNotFoundError(f"No existe la entrada de Ruta C: {path}")
    classes = ClassMapping.from_json(paths.classes, level)
    projects = pd.read_csv(paths.prepared_projects, dtype={"projectID": str})
    splits = pd.read_csv(paths.source_splits, dtype={"projectID": str, "split": str})
    required_projects = {"projectID", "summary", f"y_level{level}_code"}
    required_splits = {"projectID", "split"}
    if not required_projects <= set(projects.columns):
        raise DataContractError(f"Faltan columnas textuales: {required_projects - set(projects.columns)}")
    if not required_splits <= set(splits.columns):
        raise DataContractError(f"Faltan columnas de splits: {required_splits - set(splits.columns)}")
    if not projects["projectID"].is_unique:
        raise DataContractError("Hay projectID duplicados en prepared_projects.csv")
    if projects.empty or splits.empty:
        raise DataContractError("Las entradas textuales no pueden estar vacías")
    merged = splits[["projectID", "split"]].merge(
        projects[["projectID", "summary", f"y_level{level}_code"]],
        on="projectID", how="left", sort=False, validate="one_to_one",
    )
    if bool(merged[["summary", f"y_level{level}_code"]].isna().to_numpy().any()):
        raise DataContractError("Hay proyectos del split sin texto o etiqueta")
    if (merged["summary"].astype(str).str.strip() == "").any():
        raise DataContractError("Hay summaries vacíos")
    result: dict[SplitName, TextSplitData] = {}
    for split in SPLITS:
        frame = merged[merged["split"] == split].reset_index(drop=True)
        codes = np.asarray(frame[f"y_level{level}_code"].astype(str), dtype=str)
        result[split] = TextSplitData(
            name=split,
            project_ids=np.asarray(frame["projectID"].astype(str), dtype=str),
            summaries=np.asarray(frame["summary"].astype(str), dtype=str),
            label_codes=codes,
            label_indices=classes.encode(codes),
            row_indices=np.arange(len(frame), dtype=np.int64),
        )
    return RouteCData(classes=classes, splits=result, label_level=level)
