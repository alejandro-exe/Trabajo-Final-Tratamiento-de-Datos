"""Calcula CrossEntropyLoss y backward sobre un batch MiniLM real."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PARTE_3 = Path(__file__).resolve().parent.parent
PROJECT_ROOT = PARTE_3.parent
if str(PARTE_3) not in sys.path:
    sys.path.insert(0, str(PARTE_3))

from parte3.data_b import load_minilm_data
from parte3.loaders import DataLoaderConfig, move_batch_to_device
from parte3.loaders_b import build_route_b_dataloaders
from parte3.losses import LossConfig, build_classification_loss
from parte3.model_b import build_route_b_mlp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nivel", type=int, choices=(1, 2), default=2)
    parser.add_argument(
        "--class-weighting",
        choices=("none", "balanced"),
        default="none",
    )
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
    data = load_minilm_data(PROJECT_ROOT, level=args.nivel)
    dataloaders = build_route_b_dataloaders(
        data,
        DataLoaderConfig(batch_size=args.batch_size),
    )
    device = resolve_device(args.dispositivo)
    model = build_route_b_mlp(data).to(device)
    criterion, weight_info = build_classification_loss(
        train_labels=data.splits["train"].label_indices,
        num_classes=len(data.classes.classes),
        config=LossConfig(class_weighting=args.class_weighting),
        device=device,
    )

    batch = next(iter(dataloaders.loaders["train"]))
    batch = move_batch_to_device(batch, device)
    model.train()
    model.zero_grad(set_to_none=True)
    logits = model(batch["features"])
    loss = criterion(logits, batch["labels"])
    loss.backward()
    if device.type == "cuda":
        torch.cuda.synchronize()

    gradients = [parameter.grad for parameter in model.parameters()]
    if any(gradient is None for gradient in gradients):
        raise RuntimeError("Hay parámetros entrenables sin gradiente")
    if not all(
        torch.isfinite(gradient).all()
        for gradient in gradients
        if gradient is not None
    ):
        raise RuntimeError("Se produjeron gradientes no finitos")

    print("Pérdida de la ruta B validada correctamente")
    print(f"Nivel: {args.nivel}")
    print(f"Dispositivo: {device}")
    print(f"Encoder: {data.input_metadata.encoder}")
    print(f"Ponderación: {weight_info.strategy}")
    print(f"Loss del batch: {loss.item():.6f}")
    print(
        f"Soporte de train: mínimo={min(weight_info.counts)}, "
        f"máximo={max(weight_info.counts)}"
    )
    if weight_info.weights is not None:
        print(f"Fórmula: {weight_info.formula}")
        print(
            f"Pesos: mínimo={min(weight_info.weights):.6f}, "
            f"máximo={max(weight_info.weights):.6f}"
        )
    print("Backward y gradientes finitos: OK")


if __name__ == "__main__":
    main()
