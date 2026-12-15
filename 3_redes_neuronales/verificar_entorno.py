# ruff: noqa: I001
"""Verifica el intérprete, el LSP, los artefactos previos y CUDA.

Ejecutar desde la raíz del proyecto con:
    .venv/Scripts/python.exe "jesus (PARTE 3)/verificar_entorno.py"
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path


PARTE_3 = Path(__file__).resolve().parent
RAIZ = PARTE_3.parent
PARTE_1 = RAIZ / "andrea (PARTE 1)"
PARTE_2 = RAIZ / "dani (PARTE 2)"
DATOS_PARTE_1 = PARTE_1 / "resultados_persona1"
RESULTADOS_PARTE_2 = PARTE_2 / "resultados"

# La carpeta de Parte 2 aún no es un paquete Python válido. Esta inserción
# permite reutilizar sus módulos sin renombrar ni copiar trabajo anterior.
sys.path.insert(0, str(PARTE_2))

import numpy as np
import pandas as pd
import torch
import transformers
from preprocesamiento import tokenizar


def comprobar_interprete() -> None:
    """Comprueba que la ejecución usa el entorno virtual del proyecto."""
    ejecutable = Path(sys.executable).resolve()
    venv = (RAIZ / ".venv").resolve()
    if venv not in ejecutable.parents:
        raise RuntimeError(
            f"Intérprete incorrecto: {ejecutable}. Debe pertenecer a {venv}."
        )
    print(f"[OK] Intérprete: {ejecutable}")


def comprobar_imports() -> None:
    """Usa imports externos y una función real procedente de Parte 2."""
    tokens = tokenizar("European research projects use machine learning models.")
    if not tokens:
        raise RuntimeError("La función tokenizar de Parte 2 no produjo tokens.")

    print(f"[OK] NumPy: {np.__version__}")
    print(f"[OK] pandas: {pd.__version__}")
    print(f"[OK] Transformers: {transformers.__version__}")
    print(f"[OK] Import de Parte 2; tokens de prueba: {tokens}")


def comprobar_artefactos() -> None:
    """Valida acceso y alineación básica de archivos de Partes 1 y 2."""
    proyectos_path = DATOS_PARTE_1 / "prepared_projects.csv"
    indices_path = RESULTADOS_PARTE_2 / "comun" / "indices_train.csv"
    vectores_path = RESULTADOS_PARTE_2 / "word2vec" / "word2vec_train.npy"

    for ruta in (proyectos_path, indices_path, vectores_path):
        if not ruta.is_file():
            raise FileNotFoundError(f"No se encontró el artefacto requerido: {ruta}")

    proyecto = pd.read_csv(
        proyectos_path,
        usecols=["projectID", "summary", "y_level2_code"],
        dtype={"projectID": str, "y_level2_code": str},
        nrows=1,
    )
    indices = pd.read_csv(
        indices_path,
        dtype={"projectID": str, "y_level1_code": str, "y_level2_code": str},
    )
    vectores = np.load(vectores_path, mmap_mode="r")

    if proyecto.empty or not str(proyecto.at[0, "summary"]).strip():
        raise RuntimeError("No se pudo leer un resumen válido de Parte 1.")
    if vectores.shape != (len(indices), 100):
        raise RuntimeError(
            "Word2Vec e índices de train no están alineados: "
            f"vectores={vectores.shape}, índices={len(indices)}."
        )

    print(f"[OK] Lectura de Parte 1: {proyectos_path.name}")
    print(f"[OK] Parte 2 alineada: Word2Vec {vectores.shape}")


def comprobar_cuda(stress_seconds: int = 0) -> None:
    """Ejecuta una multiplicación real y, opcionalmente, carga sostenida."""
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA no está disponible. Comprueba el intérprete y la instalación cu128."
        )

    device = torch.device("cuda:0")
    a = torch.randn((2048, 2048), device=device)
    b = torch.randn((2048, 2048), device=device)
    resultado = a @ b
    torch.cuda.synchronize()

    if resultado.device.type != "cuda":
        raise RuntimeError("La operación de prueba no se ejecutó en CUDA.")

    propiedades = torch.cuda.get_device_properties(device)
    print(f"[OK] PyTorch: {torch.__version__}")
    print(f"[OK] Runtime CUDA: {torch.version.cuda}")
    print(f"[OK] GPU: {propiedades.name}")
    print(f"[OK] Capacidad de cómputo: {propiedades.major}.{propiedades.minor}")
    print(f"[OK] BF16: {torch.cuda.is_bf16_supported()}")
    print(f"[OK] Operación CUDA: {tuple(resultado.shape)} en {resultado.device}")

    if stress_seconds > 0:
        print(f"[INFO] Carga CUDA sostenida durante {stress_seconds} segundos...")
        limite = time.perf_counter() + stress_seconds
        iteraciones = 0
        while time.perf_counter() < limite:
            resultado = a @ b
            iteraciones += 1
        torch.cuda.synchronize()
        print(f"[OK] Carga sostenida completada: {iteraciones} multiplicaciones")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stress-seconds",
        type=int,
        default=0,
        help="Segundos de carga CUDA sostenida para observar con nvidia-smi.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.stress_seconds < 0:
        raise ValueError("--stress-seconds no puede ser negativo")

    print("Verificación del entorno de la Parte 3\n")
    comprobar_interprete()
    comprobar_imports()
    comprobar_artefactos()
    comprobar_cuda(args.stress_seconds)
    print("\nEntorno, imports, artefactos y GPU verificados correctamente.")


if __name__ == "__main__":
    main()
