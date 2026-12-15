"""Valida batching, orden, reproducibilidad y transferencia de la Ruta B."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch

PARTE_3 = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PARTE_3.parent
if str(PARTE_3) not in sys.path:
    sys.path.insert(0, str(PARTE_3))

from parte3.data import SPLITS
from parte3.data_b import load_minilm_data
from parte3.loaders import DataLoaderConfig, move_batch_to_device
from parte3.loaders_b import build_route_b_dataloaders


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nivel", type=int, choices=(1, 2), default=2)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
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


def collect_row_indices(loader: Any) -> torch.Tensor:
    return torch.cat([batch["row_indices"] for batch in loader])


def main() -> None:
    args = parse_args()
    data = load_minilm_data(PROJECT_ROOT, level=args.nivel)
    config = DataLoaderConfig(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    result = build_route_b_dataloaders(data, config)
    device = resolve_device(args.dispositivo)

    print("DataLoaders de la Ruta B validados correctamente")
    print(f"Nivel: {args.nivel}")
    print(f"Dispositivo: {device}")
    print(f"Batch size: {config.batch_size}")
    print(f"Num workers: {config.num_workers}")
    print(f"Pin memory: {config.resolved_pin_memory()}")

    for split in SPLITS:
        loader = result.loaders[split]
        batch = next(iter(loader))
        moved = move_batch_to_device(batch, device)
        wrong_devices = {
            name: tensor.device
            for name, tensor in moved.items()
            if tensor.device.type != device.type
        }
        if wrong_devices:
            raise RuntimeError(
                f"El batch de {split} no se transfirió por completo: {wrong_devices}"
            )
        if device.type == "cuda":
            torch.cuda.synchronize()
        if batch["features"].shape[1] != 384:
            raise RuntimeError(f"Dimensión MiniLM incorrecta en el batch de {split}")
        print(
            f"{split}: batches={len(loader)}, "
            f"features={tuple(batch['features'].shape)}, "
            f"labels={tuple(batch['labels'].shape)}, "
            f"dtype={batch['features'].dtype}, "
            f"destino={moved['features'].device}"
        )

    print(f"Transferencia completa de batches a {device}: OK")

    for split in ("validation", "test"):
        indices = collect_row_indices(result.loaders[split])
        expected = torch.arange(len(data.splits[split]))
        if not torch.equal(indices, expected):
            raise RuntimeError(f"{split} no conserva el orden de filas")
    print("Orden de validation y test: OK")

    first = build_route_b_dataloaders(data, config)
    second = build_route_b_dataloaders(data, config)
    first_indices = next(iter(first.loaders["train"]))["row_indices"]
    second_indices = next(iter(second.loaders["train"]))["row_indices"]
    if not torch.equal(first_indices, second_indices):
        raise RuntimeError("La mezcla de train no es reproducible con la misma semilla")
    print("Mezcla reproducible de train: OK")


if __name__ == "__main__":
    main()
