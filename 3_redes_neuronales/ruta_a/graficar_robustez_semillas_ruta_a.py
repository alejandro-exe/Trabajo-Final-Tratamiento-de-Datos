"""Genera una figura limpia de la prueba multisemilla de Ruta A."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

import matplotlib.pyplot as plt

PART3_DIR = Path(__file__).resolve().parent.parent
SEARCH_DIR = (
    PART3_DIR / "resultados_temporales" / "busquedas" / "ruta-a-seeds-v1"
)
RUNS_DIR = SEARCH_DIR / "runs"
RESULTS_PATH = SEARCH_DIR / "resultados.csv"
OUTPUT_DIR = PART3_DIR / "resultados" / "ruta_a" / "robustez_semillas"
CURVES_PATH = OUTPUT_DIR / "curvas_agregadas.csv"
FIGURE_PATH = OUTPUT_DIR / "robustez_semillas_validation.png"
FIGURE_PDF_PATH = OUTPUT_DIR / "robustez_semillas_validation.pdf"
METADATA_PATH = OUTPUT_DIR / "figura_metadata.json"

EXPECTED_CONFIG_KEYS = (
    "5c7b893d22db3bd7",
    "b04da2c8cae07856",
    "7d439288b9539b7e",
)
EXPECTED_SEEDS = (7, 17, 73, 101, 137)

CONFIG_STYLES = {
    "5c7b893d22db3bd7": {
        "label": "256 · LeakyReLU · balanceada · dropout 0,3",
        "color": "#0072B2",
        "linestyle": "-",
    },
    "b04da2c8cae07856": {
        "label": "256 · ReLU · balanceada · dropout 0,1",
        "color": "#D55E00",
        "linestyle": "-",
    },
    "7d439288b9539b7e": {
        "label": "128 · LeakyReLU · sin ponderar · dropout 0,3",
        "color": "#009E73",
        "linestyle": "--",
    },
}


def load_histories() -> pd.DataFrame:
    """Carga y valida las 15 trayectorias registradas por la búsqueda."""
    if not RESULTS_PATH.is_file():
        raise FileNotFoundError(f"No existe el resumen de búsqueda: {RESULTS_PATH}")

    results = pd.read_csv(RESULTS_PATH)
    results = results.loc[
        (results["status"] == "ok")
        & results["config_key"].isin(EXPECTED_CONFIG_KEYS)
        & results["seed"].isin(EXPECTED_SEEDS)
    ].copy()
    duplicated = results.duplicated(["config_key", "seed"], keep=False)
    if duplicated.any():
        repeated = results.loc[duplicated, ["config_key", "seed"]].to_dict("records")
        raise ValueError(f"Hay runs duplicados para configuración-semilla: {repeated}")

    expected_pairs = {
        (config_key, seed)
        for config_key in EXPECTED_CONFIG_KEYS
        for seed in EXPECTED_SEEDS
    }
    observed_pairs = set(zip(results["config_key"], results["seed"], strict=True))
    if observed_pairs != expected_pairs:
        missing = sorted(expected_pairs - observed_pairs)
        raise ValueError(f"Faltan ejecuciones multisemilla: {missing}")

    histories: list[pd.DataFrame] = []
    for row in results.itertuples(index=False):
        history_path = RUNS_DIR / row.run_key / "history.csv"
        if not history_path.is_file():
            raise FileNotFoundError(f"No existe el historial: {history_path}")
        history = pd.read_csv(history_path)
        required = {"epoch", "validation_loss", "validation_macro_f1"}
        missing_columns = required - set(history.columns)
        if missing_columns:
            raise ValueError(
                f"Columnas ausentes en {history_path}: {sorted(missing_columns)}"
            )
        history = history.loc[:, sorted(required)].copy()
        history["config_key"] = row.config_key
        history["seed"] = int(row.seed)
        histories.append(history)

    return pd.concat(histories, ignore_index=True)


def aggregate_histories(histories: pd.DataFrame) -> pd.DataFrame:
    """Calcula media y desviación por configuración y época."""
    aggregated = histories.groupby(["config_key", "epoch"], as_index=False).agg(
        validation_loss_mean=("validation_loss", "mean"),
        validation_loss_std=("validation_loss", "std"),
        validation_macro_f1_mean=("validation_macro_f1", "mean"),
        validation_macro_f1_std=("validation_macro_f1", "std"),
        seeds=("seed", "nunique"),
    )
    if not (aggregated["seeds"] == len(EXPECTED_SEEDS)).all():
        raise ValueError("No todas las épocas contienen las cinco semillas")
    return aggregated


def plot_curves(curves: pd.DataFrame) -> None:
    """Dibuja medias y bandas de una desviación estándar."""
    plt.style.use("seaborn-v0_8-whitegrid")
    figure, (loss_axis, f1_axis) = plt.subplots(
        2,
        1,
        figsize=(11.5, 8.5),
        sharex=True,
    )
    figure.subplots_adjust(
        left=0.08,
        right=0.98,
        bottom=0.08,
        top=0.78,
        hspace=0.12,
    )

    for config_key in EXPECTED_CONFIG_KEYS:
        values = curves.loc[curves["config_key"] == config_key].sort_values("epoch")
        style = CONFIG_STYLES[config_key]
        epochs = values["epoch"].to_numpy(dtype=float)

        for axis, metric in (
            (loss_axis, "validation_loss"),
            (f1_axis, "validation_macro_f1"),
        ):
            mean = values[f"{metric}_mean"].to_numpy(dtype=float)
            std = values[f"{metric}_std"].to_numpy(dtype=float)
            axis.plot(
                epochs,
                mean,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=2.2,
                label=style["label"],
            )
            axis.fill_between(
                epochs,
                mean - std,
                mean + std,
                color=style["color"],
                alpha=0.14,
                linewidth=0,
            )

    loss_axis.set_title("Pérdida de validación", loc="left", fontweight="bold")
    loss_axis.set_ylabel("Cross-entropy")
    loss_axis.text(
        0.01,
        0.04,
        "La loss ponderada y la no ponderada optimizan objetivos distintos.",
        transform=loss_axis.transAxes,
        fontsize=9,
        color="0.35",
    )

    f1_axis.set_title("Macro-F1 de validación", loc="left", fontweight="bold")
    f1_axis.set_xlabel("Época")
    f1_axis.set_ylabel("Macro-F1")
    f1_axis.set_xticks(np.arange(1, 31, 2))

    for axis in (loss_axis, f1_axis):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", alpha=0.28)
        axis.grid(axis="x", alpha=0.12)

    handles, labels = f1_axis.get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.92),
        ncols=3,
        frameon=False,
        fontsize=9,
        title="Configuración · media ± 1 desviación estándar (5 semillas)",
    )
    figure.suptitle(
        "Ruta A · Robustez de los tres finalistas entre semillas",
        y=0.98,
        fontsize=15,
        fontweight="bold",
    )
    figure.savefig(FIGURE_PATH, dpi=220, bbox_inches="tight")
    figure.savefig(FIGURE_PDF_PATH, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    """Exporta los datos agregados y la figura lista para el informe."""
    histories = load_histories()
    curves = aggregate_histories(histories)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    curves.to_csv(CURVES_PATH, index=False, encoding="utf-8")
    plot_curves(curves)

    metadata = {
        "source": str(SEARCH_DIR.relative_to(PART3_DIR)),
        "config_keys": list(EXPECTED_CONFIG_KEYS),
        "seeds": list(EXPECTED_SEEDS),
        "aggregation": "mean ± sample standard deviation",
        "figure_png": FIGURE_PATH.name,
        "figure_pdf": FIGURE_PDF_PATH.name,
        "curves_csv": CURVES_PATH.name,
    }
    with METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)

    print(f"Figura PNG: {FIGURE_PATH}")
    print(f"Figura PDF: {FIGURE_PDF_PATH}")
    print(f"Curvas agregadas: {CURVES_PATH}")


if __name__ == "__main__":
    main()
