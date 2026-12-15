"""Selecciona una SVM lineal por validación y guarda resultados comparables."""

from __future__ import annotations

import importlib.metadata
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

from representaciones_texto import PARTICIONES, SEMILLA, carpeta_modelo


# Probamos tres grados de regularización y escogemos C con macro-F1 de validation
def entrenar_y_evaluar(matrices, datos, salida: Path, nombre: str, info: dict):
    destino = carpeta_modelo(salida, nombre)
    destino.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    y = {p: datos[p].y_level2_code.to_numpy() for p in PARTICIONES}
    filas, modelos = [], {}
    for c in (0.1, 1.0, 10.0):
        modelo = LinearSVC(C=c, class_weight="balanced", dual="auto", max_iter=3000)
        modelo.fit(matrices["train"], y["train"])
        pred = modelo.predict(matrices["validation"])
        filas.append({"representacion": nombre, "split": "validation", "C": c,
                      "accuracy": accuracy_score(y["validation"], pred),
                      "macro_f1": f1_score(y["validation"], pred, average="macro", zero_division=0)})
        modelos[c] = modelo
    tabla = pd.DataFrame(filas)
    tabla.to_csv(destino / f"busqueda_{nombre}.csv", index=False)
    mejor_c = float(tabla.sort_values(["macro_f1", "C"], ascending=[False, True]).iloc[0].C)
    mejor = modelos[mejor_c]
    joblib.dump(mejor, destino / f"clasificador_{nombre}.joblib")

    # Una vez elegido C, evaluamos validation y test y guardamos cada predicción con su ID
    finales = []
    for p in ("validation", "test"):
        pred = mejor.predict(matrices[p])
        finales.append({"representacion": nombre, "split": p, "C": mejor_c,
                        "n": len(pred), "accuracy": accuracy_score(y[p], pred),
                        "macro_f1": f1_score(y[p], pred, average="macro", zero_division=0)})
        pd.DataFrame({"projectID": datos[p].projectID, "split": p,
                      "y_true": y[p], "y_pred": pred,
                      "modelo": "LinearSVC", "representacion": nombre,
                      "nivel": 2}).to_csv(
                          destino / f"predicciones_{nombre}_{p}.csv", index=False, encoding="utf-8"
                      )
    pd.DataFrame(finales).to_csv(destino / f"metricas_{nombre}.csv", index=False)
    info.update({"modelo": "LinearSVC", "C_elegido": mejor_c,
                 "criterio": "macro-F1 en validation", "semilla_particiones": SEMILLA,
                 "segundos_clasificacion": round(time.time() - t0, 1),
                 "versiones": {paquete: importlib.metadata.version(paquete) for paquete in
                              ("numpy", "pandas", "scipy", "scikit-learn", "nltk",
                               "gensim", "torch", "transformers")}})
    (destino / f"configuracion_{nombre}.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(pd.DataFrame(finales).to_string(index=False), flush=True)
    crear_resumen(salida)


# Reunimos las métricas y dibujamos la comparación de las tres representaciones
def crear_resumen(salida: Path) -> None:
    archivos = sorted(salida.glob("*/metricas_*.csv")) + sorted(
        salida.glob("contextuales/*/metricas_*.csv")
    )
    if not archivos:
        return
    resumen = pd.concat([pd.read_csv(a) for a in archivos], ignore_index=True)
    comparaciones = salida / "comparaciones"
    comparaciones.mkdir(parents=True, exist_ok=True)
    resumen.to_csv(comparaciones / "resumen_modelos.csv", index=False)
    nombres = [n for n in ("tfidf", "word2vec", "minilm") if n in set(resumen.representacion)]
    if len(nombres) < 2:
        return
    import matplotlib.pyplot as plt

    tabla = resumen[resumen.representacion.isin(nombres)].pivot(
        index="representacion", columns="split", values="macro_f1"
    ).loc[nombres]
    tabla[["validation", "test"]].plot.bar(figsize=(8, 4), rot=0)
    plt.ylabel("Macro-F1")
    plt.xlabel("Representación")
    plt.title("Representaciones obligatorias: SVM lineal")
    plt.tight_layout()
    figuras = Path(__file__).resolve().parent / "figuras"
    figuras.mkdir(exist_ok=True)
    plt.savefig(figuras / "comparacion_representaciones.png", dpi=150)
    plt.close()
    
    
    # Comparación de accuracy de las tres representaciones
    tabla_accuracy = resumen[resumen.representacion.isin(nombres)].pivot(
        index="representacion", columns="split", values="accuracy"
    ).loc[nombres]

    tabla_accuracy[["validation", "test"]].plot.bar(
        figsize=(8, 4), rot=0
    )
    plt.ylabel("Accuracy")
    plt.xlabel("Representación")
    plt.title("Representaciones obligatorias: accuracy")
    plt.tight_layout()
    plt.savefig(figuras / "comparacion_accuracy.png", dpi=150)
    plt.close()

    # Curvas de validación del hiperparámetro C
    plt.figure(figsize=(8, 4))
    hay_datos = False

    for nombre in nombres:
        archivo = carpeta_modelo(salida, nombre) / f"busqueda_{nombre}.csv"

        if archivo.exists():
            busqueda = pd.read_csv(archivo).sort_values("C")

            plt.plot(
                busqueda["C"],
                busqueda["macro_f1"],
                marker="o",
                label=nombre
            )
            hay_datos = True

    if hay_datos:
        plt.xscale("log")
        plt.xticks([0.1, 1, 10], ["0.1", "1", "10"])
        plt.xlabel("Hiperparámetro C")
        plt.ylabel("Macro-F1 en validación")
        plt.title("Curvas de validación: SVM lineal")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(figuras / "curvas_validacion_svm.png", dpi=150)

    plt.close()
