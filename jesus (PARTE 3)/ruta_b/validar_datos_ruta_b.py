"""Valida los embeddings MiniLM congelados antes de entrenar la Ruta B."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PARTE_3 = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PARTE_3.parent
if str(PARTE_3) not in sys.path:
    sys.path.insert(0, str(PARTE_3))

from parte3.data import SPLITS
from parte3.data_b import load_minilm_data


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
    data = load_minilm_data(args.project_root, level=args.nivel)

    print("Entradas de la Ruta B validadas correctamente")
    print(f"Nivel: {data.classes.level}")
    print(f"Clases: {len(data.classes.classes)}")
    print(f"Orden: {list(data.classes.classes)}")
    print(f"Dimensión de entrada: {data.input_dim}")
    print(f"Encoder congelado: {data.input_metadata.encoder}")
    print(f"Pooling: {data.input_metadata.pooling}")
    print(f"Longitud máxima: {data.input_metadata.max_length}")
    print(f"Política de longitud: {data.input_metadata.length_policy}")
    print("Coincidencia fila a fila con splits.csv de Parte 1: OK")
    print("Cobertura de todas las clases en cada split: OK")
    for split in SPLITS:
        values = data.splits[split]
        print(
            f"{split}: filas={len(values)}, forma={values.features.shape}, "
            f"dtype={values.features.dtype}, clases={len(set(values.label_codes))}"
        )


if __name__ == "__main__":
    main()
