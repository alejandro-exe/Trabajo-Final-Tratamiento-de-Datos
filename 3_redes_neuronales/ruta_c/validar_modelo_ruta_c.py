"""Carga el checkpoint y ejecuta un forward textual de Ruta C."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PART3 = Path(__file__).resolve().parent.parent
if str(PART3) not in sys.path:
    sys.path.insert(0, str(PART3))
from parte3.data_c import load_text_data
from parte3.loaders import DataLoaderConfig
from parte3.loaders_c import build_route_c_dataloaders
from parte3.model_c import build_route_c_model, load_route_c_tokenizer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--nivel', type=int, choices=(1, 2), default=2)
parser.add_argument('--checkpoint', default='sentence-transformers/all-MiniLM-L6-v2')
parser.add_argument('--batch-size', type=int, default=2)
args = parser.parse_args()
data = load_text_data(PART3.parent, level=args.nivel)
tokenizer = load_route_c_tokenizer(args.checkpoint)
loaders = build_route_c_dataloaders(data, tokenizer, DataLoaderConfig(batch_size=args.batch_size), max_length=512)
model = build_route_c_model(data, args.checkpoint)
batch = next(iter(loaders.loaders['validation']))
inputs = {key: value for key, value in batch.items() if isinstance(value, torch.Tensor) and key in {'input_ids','attention_mask','token_type_ids'}}
with torch.inference_mode():
    logits = model(**inputs).logits
expected = (len(batch['labels']), len(data.classes.classes))
if tuple(logits.shape) != expected:
    raise RuntimeError(f'Forma incorrecta: esperada={expected}, recibida={tuple(logits.shape)}')
print(f'forward correcto: shape={tuple(logits.shape)}, clases={len(data.classes.classes)}')
