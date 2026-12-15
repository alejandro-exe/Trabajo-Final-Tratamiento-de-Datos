"""Punto de entrada manual para entrenar Ruta C con TensorBoard activo."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib import error, request

from transformers import AutoTokenizer

PART3 = Path(__file__).resolve().parent.parent
PROJECT = PART3.parent
if str(PART3) not in sys.path:
    sys.path.insert(0, str(PART3))

from parte3.data_c import load_text_data
from parte3.loaders import DataLoaderConfig
from parte3.loaders_c import build_route_c_dataloaders
from parte3.model_c import build_route_c_model, model_metadata
from parte3.trainer_c import RouteCTrainingConfig, train_route_c

# =============================================================================
# CONFIGURACIÓN EDITABLE
# Modifica únicamente este bloque antes de lanzar el entrenamiento.
# No es necesario pasar argumentos por línea de comandos.
# =============================================================================

LABEL_LEVEL = 2
PRETRAINED_CHECKPOINT = "sentence-transformers/all-MiniLM-L6-v2"

# Mejor configuración de validation en la matriz Taguchi v2 (fila L9-7).
EPOCHS = 10
BATCH_SIZE = 32
GRADIENT_ACCUMULATION_STEPS = 1
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.1
MAX_LENGTH = 512
MAX_GRAD_NORM = 1.0

SEED = 42
DEVICE = "auto"  # "auto", "cuda" o "cpu"
USE_BF16 = True

TENSORBOARD_ENABLED = True
TENSORBOARD_URL = "http://localhost:6006"
TENSORBOARD_LOG_DIR = PART3 / "resultados_temporales" / "tensorboard" / "ruta_c"
OUTPUT_DIR = PART3 / "resultados" / "ruta_c"

# RUN_ID se calcula automáticamente después de este bloque.

# =============================================================================
# FIN DE LA CONFIGURACIÓN EDITABLE
# =============================================================================


def _number_token(value: float) -> str:
    """Representa números de forma estable y legible para el nombre del run."""
    return format(value, ".8g").replace(".", "p").replace("-", "m").replace("+", "")


def _checkpoint_token(value: str) -> str:
    """Convierte el identificador del checkpoint en un token seguro para rutas."""
    return value.replace("/", "_").replace("\\", "_").replace(" ", "_")


def build_route_c_run_id() -> str:
    """Construye un identificador reversible a partir de la configuración efectiva."""
    precision = "bf16" if USE_BF16 else "fp32"
    return "-".join(
        (
            "rc",
            f"l{LABEL_LEVEL}",
            _checkpoint_token(PRETRAINED_CHECKPOINT),
            f"e{EPOCHS}",
            f"bs{BATCH_SIZE}",
            f"acc{GRADIENT_ACCUMULATION_STEPS}",
            f"lr{_number_token(LEARNING_RATE)}",
            f"wd{_number_token(WEIGHT_DECAY)}",
            f"ml{MAX_LENGTH}",
            f"clip{_number_token(MAX_GRAD_NORM)}",
            f"{precision}",
            f"s{SEED}",
        )
    )


RUN_ID = build_route_c_run_id()


def _require_tensorboard(url: str) -> None:
    """Exige que TensorBoard esté disponible antes de iniciar el entrenamiento."""
    try:
        with request.urlopen(url, timeout=2) as response:
            if response.status >= 400:
                raise RuntimeError(f"TensorBoard respondió con HTTP {response.status}")
    except (OSError, error.URLError) as connection_error:
        command = (
            'python -m tensorboard.main --logdir '
            '"jesus (PARTE 3)/resultados_temporales/tensorboard/ruta_c" --port 6006'
        )
        raise RuntimeError(
            f"TensorBoard no está disponible en {url}. Inícialo primero con:\n{command}"
        ) from connection_error


def main() -> None:
    """Carga datos, construye el Transformer y ejecuta un run reproducible."""
    if TENSORBOARD_ENABLED:
        _require_tensorboard(TENSORBOARD_URL)
    if LABEL_LEVEL not in (1, 2):
        raise ValueError("LABEL_LEVEL debe ser 1 o 2")
    if EPOCHS < 1 or BATCH_SIZE < 1 or GRADIENT_ACCUMULATION_STEPS < 1:
        raise ValueError("epochs, batch size y acumulación deben ser positivos")
    if LEARNING_RATE <= 0 or WEIGHT_DECAY < 0:
        raise ValueError("learning rate y weight decay no son válidos")
    if not RUN_ID.strip():
        raise ValueError("RUN_ID no puede estar vacío")

    print("Configuración efectiva:")
    print(json.dumps({
        "label_level": LABEL_LEVEL,
        "checkpoint": PRETRAINED_CHECKPOINT,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
        "effective_batch_size": BATCH_SIZE * GRADIENT_ACCUMULATION_STEPS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "max_length": MAX_LENGTH,
        "max_grad_norm": MAX_GRAD_NORM,
        "seed": SEED,
        "device": DEVICE,
        "use_bf16": USE_BF16,
        "tensorboard_enabled": TENSORBOARD_ENABLED,
        "run_id": RUN_ID,
    }, ensure_ascii=False, indent=2))

    data = load_text_data(PROJECT, level=LABEL_LEVEL)
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_CHECKPOINT, use_fast=True)
    loaders = build_route_c_dataloaders(
        data,
        tokenizer,
        DataLoaderConfig(batch_size=BATCH_SIZE, seed=SEED),
        max_length=MAX_LENGTH,
    )
    model = build_route_c_model(data, PRETRAINED_CHECKPOINT)
    metadata = {
        **model_metadata(model, PRETRAINED_CHECKPOINT, MAX_LENGTH),
        "label_level": LABEL_LEVEL,
        "run_id": RUN_ID,
        "classes": list(data.classes.classes),
        "training": {
            "batch_size": BATCH_SIZE,
            "gradient_accumulation_steps": GRADIENT_ACCUMULATION_STEPS,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "max_grad_norm": MAX_GRAD_NORM,
            "seed": SEED,
        },
    }
    result = train_route_c(
        model=model,
        tokenizer=tokenizer,
        train_loader=loaders.loaders["train"],
        validation_loader=loaders.loaders["validation"],
        config=RouteCTrainingConfig(
            epochs=EPOCHS,
            learning_rate=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
            gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
            max_grad_norm=MAX_GRAD_NORM,
            seed=SEED,
            device=DEVICE,
            use_bf16=USE_BF16,
            output_dir=OUTPUT_DIR,
            run_id=RUN_ID,
            tensorboard_enabled=TENSORBOARD_ENABLED,
            tensorboard_log_dir=TENSORBOARD_LOG_DIR,
        ),
        checkpoint_metadata=metadata,
    )
    print("Entrenamiento de Ruta C terminado.")
    print(f"Checkpoint: {result.checkpoint}")
    print(f"Mejor época: {result.best_epoch}")
    print(f"Validation macro-F1: {result.best_validation_macro_f1:.6f}")
    print(f"Historial: {OUTPUT_DIR / 'runs' / RUN_ID / 'history.csv'}")
    print(f"TensorBoard: {TENSORBOARD_LOG_DIR / RUN_ID}")


if __name__ == "__main__":
    main()
