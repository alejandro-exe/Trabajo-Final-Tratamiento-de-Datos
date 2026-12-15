"""Valida las entradas de la MLP sobre Word2Vec antes de entrenar."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PARTE_3 = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PARTE_3.parent
if str(PARTE_3) not in sys.path:
    sys.path.insert(0, str(PARTE_3))

from parte3.data import SPLITS, load_word2vec_data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--project-root",
        type=Path,
        default=PROJECT_ROOT,
        help="Raíz que contiene las carpetas de las partes 1, 2 y 3.",
    )
    parser.add_argument(
        "--nivel",
        type=int,
        choices=(1, 2),
        default=2,
        help="Nivel taxonómico cuyas etiquetas se validan.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = load_word2vec_data(args.project_root, level=args.nivel)

    print("Entradas de la ruta A validadas correctamente")
    print(f"Nivel: {data.classes.level}")
    print(f"Clases: {len(data.classes.classes)}")
    print(f"Orden: {list(data.classes.classes)}")
    print(f"Dimensión de entrada: {data.input_dim}")
    print("Coincidencia fila a fila con splits.csv de Parte 1: OK")
    print("Cobertura de todas las clases en cada split: OK")
    for split in SPLITS:
        values = data.splits[split]
        print(
            f"{split}: filas={len(values)}, forma={values.features.shape}, "
            f"dtype={values.features.dtype}, clases={len(set(values.label_codes))}"
        )
    scaling = data.train_scaling
    print(
        "Escalado de train: "
        f"max_abs_mean={scaling.max_abs_mean:.3e}, "
        f"std=[{scaling.min_std:.9f}, {scaling.max_std:.9f}], "
        f"max_abs_std_from_one={scaling.max_abs_std_from_one:.3e}"
    )


if __name__ == "__main__":
    main()
