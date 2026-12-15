"""Construye la MLP y ejecuta un forward real sobre Word2Vec."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PARTE_3 = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PARTE_3.parent
if str(PARTE_3) not in sys.path:
    sys.path.insert(0, str(PARTE_3))

from parte3.data import load_word2vec_data
from parte3.loaders import (
    DataLoaderConfig,
    build_route_a_dataloaders,
    move_batch_to_device,
)
from parte3.model import build_route_a_mlp


def parse_hidden_dims(value: str) -> tuple[int, ...]:
    try:
        dimensions = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Las capas ocultas deben ser enteros separados por comas"
        ) from error
    if len(dimensions) not in (1, 2) or any(dimension <= 0 for dimension in dimensions):
        raise argparse.ArgumentTypeError(
            "Indica una o dos capas ocultas positivas, por ejemplo 128 o 256,128"
        )
    return dimensions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nivel", type=int, choices=(1, 2), default=2)
    parser.add_argument("--hidden-dims", type=parse_hidden_dims, default=(128,))
    parser.add_argument(
        "--activation",
        choices=("relu", "gelu", "leaky_relu", "silu"),
        default="relu",
    )
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument(
        "--dispositivo",
        choices=("auto", "cpu", "cuda"),
        default="auto",
    )
    return parser.parse_args()


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se solicitó CUDA, pero PyTorch no la tiene disponible")
    return torch.device(name)


def main() -> None:
    args = parse_args()
    data = load_word2vec_data(PROJECT_ROOT, level=args.nivel)
    dataloaders = build_route_a_dataloaders(
        data,
        DataLoaderConfig(batch_size=args.batch_size),
    )
    model = build_route_a_mlp(
        data,
        hidden_dims=args.hidden_dims,
        activation=args.activation,
        dropout=args.dropout,
    )
    device = resolve_device(args.dispositivo)
    model = model.to(device)

    batch = next(iter(dataloaders.loaders["train"]))
    batch = move_batch_to_device(batch, device)
    model.eval()
    with torch.no_grad():
        logits = model(batch["features"])
    if device.type == "cuda":
        torch.cuda.synchronize()

    expected_shape = (len(batch["features"]), len(data.classes.classes))
    if tuple(logits.shape) != expected_shape:
        raise RuntimeError(
            f"Forma de logits incorrecta: esperada={expected_shape}, "
            f"recibida={tuple(logits.shape)}"
        )
    if logits.device.type != device.type:
        raise RuntimeError(f"Los logits no están en {device}: {logits.device}")
    if not torch.isfinite(logits).all():
        raise RuntimeError("La MLP produjo logits no finitos")

    print("MLP de la ruta A validada correctamente")
    print(f"Nivel: {args.nivel}")
    print(f"Dispositivo: {device}")
    print(f"Entrada: {model.config.input_dim}")
    print(f"Capas ocultas: {model.config.hidden_dims}")
    print(f"Activación: {model.config.activation}")
    print(f"Dropout: {model.config.dropout}")
    print(f"Clases de salida: {model.config.num_classes}")
    print(f"Parámetros entrenables: {model.num_parameters:,}")
    print(f"Batch de entrada: {tuple(batch['features'].shape)}")
    print(f"Logits: {tuple(logits.shape)}, dispositivo={logits.device}")


if __name__ == "__main__":
    main()
