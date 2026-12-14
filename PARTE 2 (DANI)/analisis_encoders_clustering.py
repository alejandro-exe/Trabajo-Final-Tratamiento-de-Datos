"""Extensiones: compara encoders y agrupa documentos sin usar etiquetas."""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler

from parte2.representaciones_texto import SEMILLA, carpeta_modelo


# 1. Agrupamos los vectores de train sin etiquetas y medimos ARI/NMI en validation.
def clustering(matrices, datos, salida: Path, nombre: str):
    destino = carpeta_modelo(salida, nombre)
    destino.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    escalador = StandardScaler().fit(matrices["train"])
    xtrain = escalador.transform(matrices["train"])
    xval = escalador.transform(matrices["validation"])
    n_clases = datos["train"].y_level2_code.nunique()
    modelo = MiniBatchKMeans(n_clusters=n_clases, random_state=SEMILLA, batch_size=1024, n_init=3)
    modelo.fit(xtrain)
    grupos = modelo.predict(xval)
    real = datos["validation"].y_level2_code
    resultado = {"representacion": nombre, "split": "validation", "n_clusters": n_clases,
                 "ARI": adjusted_rand_score(real, grupos),
                 "NMI": normalized_mutual_info_score(real, grupos),
                 "segundos": round(time.time() - t0, 1)}
    pd.DataFrame([resultado]).to_csv(destino / f"clustering_{nombre}.csv", index=False)
    pd.DataFrame({"projectID": datos["validation"].projectID,
                  "y_level2_code": real, "cluster": grupos}).to_csv(
                      destino / f"grupos_{nombre}_validation.csv", index=False
                  )
    joblib.dump({"escalador": escalador, "kmeans": modelo}, destino / f"clustering_{nombre}.joblib")
    print(resultado, flush=True)


# 2. Comparamos MiniLM y BERT pequeño usando sus métricas ya calculadas.
def comparar_encoders(salida: Path):
    archivos = [carpeta_modelo(salida, n) / f"metricas_{n}.csv"
                for n in ("minilm", "bert", "scibert")]
    disponibles = [p for p in archivos if p.exists()]
    if len(disponibles) < 2:
        return
    import matplotlib.pyplot as plt

    tabla = pd.concat([pd.read_csv(p) for p in disponibles], ignore_index=True)
    comparaciones = salida / "comparaciones"
    comparaciones.mkdir(parents=True, exist_ok=True)
    tabla.to_csv(comparaciones / "comparacion_encoders.csv", index=False)
    grafica = tabla.pivot(index="representacion", columns="split", values="macro_f1")
    grafica[["validation", "test"]].plot.bar(figsize=(8, 4), rot=0)
    plt.ylabel("Macro-F1")
    plt.xlabel("Representación")
    plt.title("Extensión: encoders contextuales congelados")
    plt.tight_layout()
    figuras = Path(__file__).resolve().parent / "figuras"
    figuras.mkdir(exist_ok=True)
    plt.savefig(figuras / "comparacion_encoders.png", dpi=150)
    plt.close()
