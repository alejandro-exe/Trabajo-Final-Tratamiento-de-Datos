"""Extensiones: compara encoders y agrupa documentos sin usar etiquetas."""

from __future__ import annotations

import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.preprocessing import StandardScaler
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

from representaciones_texto import SEMILLA, carpeta_modelo


# Agrupamos los vectores de train sin etiquetas y medimos ARI/NMI en validation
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
    
    generar_figuras_clustering(salida)


# Comparamos MiniLM y BERT pequeño usando sus métricas ya calculadas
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


# Generamos las figuras de la extensión de clustering
def generar_figuras_clustering(salida: Path):
    figuras = Path(__file__).resolve().parent / "figuras"
    figuras.mkdir(exist_ok=True)

    archivos = sorted(
        salida.glob("contextuales/*/clustering_*.csv")
    )

    if not archivos:
        print("No se encontraron resultados de clustering.")
        return

    resultados = []

    for archivo in archivos:
        tabla = pd.read_csv(archivo)
        resultados.append(tabla)

        nombre = tabla.iloc[0]["representacion"]
        destino = carpeta_modelo(salida, nombre)

        archivo_train = destino / f"{nombre}_train.npy"
        archivo_val = destino / f"{nombre}_validation.npy"
        archivo_grupos = destino / f"grupos_{nombre}_validation.csv"
        archivo_modelo = destino / f"clustering_{nombre}.joblib"

        if not all(p.exists() for p in (
            archivo_train, archivo_val,
            archivo_grupos, archivo_modelo
        )):
            print(f"Faltan archivos para visualizar {nombre}")
            continue

        # Cargamos los embeddings y grupos ya calculados
        xtrain = np.load(archivo_train)
        xval = np.load(archivo_val)
        grupos = pd.read_csv(archivo_grupos)["cluster"]

        if len(xval) != len(grupos):
            raise ValueError(f"No coinciden embeddings y grupos de {nombre}")

        # Reutilizamos el escalador ajustado con train
        modelo = joblib.load(archivo_modelo)
        escalador = modelo["escalador"]

        xtrain = escalador.transform(xtrain)
        xval = escalador.transform(xval)

        # PCA: ajustamos con train y proyectamos validation
        pca = PCA(
            n_components=2,
            svd_solver="randomized",
            random_state=SEMILLA
        )
        pca.fit(xtrain)
        proyeccion = pca.transform(xval)

        # Visualización de los clusters
        plt.figure(figsize=(9, 6))

        puntos = plt.scatter(
            proyeccion[:, 0],
            proyeccion[:, 1],
            c=grupos,
            cmap="turbo",
            s=8,
            alpha=0.6
        )

        plt.colorbar(puntos, label="Cluster")
        plt.xlabel("Primera componente principal")
        plt.ylabel("Segunda componente principal")
        plt.title(f"Clustering de {nombre}: PCA en validación")
        plt.tight_layout()
        plt.savefig(
            figuras / f"visualizacion_clustering_{nombre}.png",
            dpi=150
        )
        plt.close()

    # Comparación de las métricas ARI y NMI
    resumen = pd.concat(resultados, ignore_index=True)

    resumen.set_index("representacion")[["ARI", "NMI"]].plot.bar(
        figsize=(8, 4), rot=0
    )

    plt.ylabel("Valor de la métrica")
    plt.xlabel("Representación")
    plt.title("Clustering: comparación con EuroSciVoc")
    plt.axhline(0, color="black", linewidth=0.7)
    plt.tight_layout()
    plt.savefig(figuras / "comparacion_clustering.png", dpi=150)
    plt.close()
