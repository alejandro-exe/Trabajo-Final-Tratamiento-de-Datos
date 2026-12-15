"""Restaura un checkpoint Hugging Face de Ruta C y exporta inferencia."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PART3 = Path(__file__).resolve().parent.parent
PROJECT = PART3.parent
if str(PART3) not in sys.path:
    sys.path.insert(0, str(PART3))
from parte3.checkpointing_c import load_route_c_metadata
from parte3.data_c import load_text_data
from parte3.loaders import DataLoaderConfig
from parte3.loaders_c import build_route_c_dataloaders
from parte3.trainer_c import evaluate_route_c, resolve_device

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint', type=Path, required=True)
parser.add_argument('--split', choices=('validation','test'), default='validation')
parser.add_argument('--output-dir', type=Path, required=True)
parser.add_argument('--device', choices=('auto','cpu','cuda'), default='auto')
args = parser.parse_args()
metadata = load_route_c_metadata(args.checkpoint)
config = metadata['config']
level = int(config['label_level'])
data = load_text_data(PROJECT, level=level)
tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, use_fast=True)
model = AutoModelForSequenceClassification.from_pretrained(args.checkpoint)
loaders = build_route_c_dataloaders(data, tokenizer, DataLoaderConfig(batch_size=int(config['training'].get('batch_size', 8))), max_length=int(config.get('max_length', 512)))
device = resolve_device(args.device)
model.to(device)
result = evaluate_route_c(model, loaders.loaders[args.split], device)
out = args.output_dir / f'nivel_{level}'
out.mkdir(parents=True, exist_ok=True)
np.save(out / f'logits_{args.split}.npy', result.logits.astype(np.float32, copy=False))
with (out / f'predicciones_{args.split}.csv').open('w', newline='', encoding='utf-8') as handle:
    writer = csv.writer(handle)
    writer.writerow(['run_id','split','row_index','projectID','true_label_index','true_label_code','predicted_label_index','predicted_label_code'])
    for row, project, true, pred in zip(result.row_indices, result.project_ids, result.labels, result.predictions):
        writer.writerow([out.name, args.split, int(row), project, int(true), data.classes.classes[int(true)], int(pred), data.classes.classes[int(pred)]])
(out / f'metricas_{args.split}.json').write_text(json.dumps({'loss':result.loss,'accuracy':result.accuracy,'macro_f1':result.macro_f1,'num_examples':len(result.labels)}, indent=2), encoding='utf-8')
print(f'{args.split}: loss={result.loss:.6f}, accuracy={result.accuracy:.6f}, macro-F1={result.macro_f1:.6f}')
