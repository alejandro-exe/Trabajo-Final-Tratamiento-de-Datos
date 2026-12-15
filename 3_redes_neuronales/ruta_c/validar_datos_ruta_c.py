"""Valida la carga textual de Ruta C para un nivel."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PART3 = Path(__file__).resolve().parent.parent
if str(PART3) not in sys.path:
    sys.path.insert(0, str(PART3))
from parte3.data_c import load_text_data

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--nivel', type=int, choices=(1, 2), default=2)
args = parser.parse_args()
data = load_text_data(PART3.parent, level=args.nivel)
print(f'nivel={args.nivel}, clases={len(data.classes.classes)}')
for name, split in data.splits.items():
    print(f'{name}: {len(split)} filas, texto no vacío, índices={split.row_indices[:3].tolist()}')
