"""Carga los datos compartidos y crea las tres representaciones del resumen."""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

from parte2.preprocesamiento import tokenizar


RAIZ = Path(__file__).resolve().parent.parent
DATOS = RAIZ / "resultados persona 1"
SALIDA = Path(__file__).resolve().parent / "resultados"
SEMILLA = 42
PARTICIONES = ("train", "validation", "test")


def carpeta_modelo(salida: Path, nombre: str) -> Path:
    """Agrupa los encoders contextuales bajo una carpeta común."""
    if nombre in ("tfidf", "word2vec"):
        return salida / nombre
    return salida / "contextuales" / nombre


# 1. Leemos las etiquetas y particiones ya fijadas por la persona 1.
def leer_datos(carpeta: Path) -> dict[str, pd.DataFrame]:
    """Comprueba que proyectos y particiones tienen los mismos IDs y etiquetas."""
    proyectos = pd.read_csv(
        carpeta / "prepared_projects.csv",
        dtype={"projectID": str, "y_level1_code": str, "y_level2_code": str},
        usecols=["projectID", "summary", "y_level1_code", "y_level2_code"],
    )
    splits = pd.read_csv(
        carpeta / "splits.csv",
        dtype={"projectID": str, "y_level1_code": str, "y_level2_code": str},
        usecols=["projectID", "split", "y_level1_code", "y_level2_code"],
    )
    if len(proyectos) != len(splits) or not proyectos.projectID.is_unique:
        raise ValueError("Número de proyectos o identificadores incoherente")
    if not proyectos.projectID.equals(splits.projectID):
        raise ValueError("El orden de projectID no coincide con splits.csv")
    for nivel in (1, 2):
        col = f"y_level{nivel}_code"
        if not proyectos[col].equals(splits[col]):
            raise ValueError(f"Las etiquetas {col} no coinciden")
    if proyectos.summary.isna().any() or set(splits.split) != set(PARTICIONES):
        raise ValueError("Faltan resúmenes o particiones")
    proyectos["split"] = splits.split
    return {p: proyectos.loc[proyectos.split == p].reset_index(drop=True) for p in PARTICIONES}


# 2. Guardamos el orden de las filas para que la persona 3 pueda reutilizar las matrices.
def guardar_indice(datos: dict[str, pd.DataFrame], salida: Path) -> None:
    destino = salida / "comun"
    destino.mkdir(parents=True, exist_ok=True)
    for p, tabla in datos.items():
        tabla[["projectID", "y_level1_code", "y_level2_code"]].to_csv(
            destino / f"indices_{p}.csv", index=False, encoding="utf-8"
        )
    clases = {
        "level1": sorted(pd.concat(datos.values()).y_level1_code.unique().tolist()),
        "level2": sorted(pd.concat(datos.values()).y_level2_code.unique().tolist()),
    }
    (destino / "clases.json").write_text(json.dumps(clases, indent=2), encoding="utf-8")


# 3. TF-IDF: ajustamos vocabulario e IDF con train; transformamos los otros conjuntos.
def hacer_tfidf(datos: dict[str, pd.DataFrame], salida: Path):
    destino = carpeta_modelo(salida, "tfidf")
    destino.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    vectorizador = TfidfVectorizer(
        tokenizer=tokenizar, token_pattern=None, lowercase=False,
        min_df=5, max_df=0.8, ngram_range=(1, 2),
        sublinear_tf=True, norm="l2", dtype=np.float32,
    )
    matrices = {"train": vectorizador.fit_transform(datos["train"].summary)}
    for p in ("validation", "test"):
        matrices[p] = vectorizador.transform(datos[p].summary)
    for p, x in matrices.items():
        sparse.save_npz(destino / f"tfidf_{p}.npz", x)
    joblib.dump(vectorizador, destino / "tfidf_vectorizador.joblib")
    info = {"representacion": "tfidf", "vocabulario": len(vectorizador.vocabulary_),
            "min_df": 5, "max_df": 0.8, "ngram_range": [1, 2],
            "preprocesamiento": "regex letras >=3, minúsculas, stopwords inglesas de sklearn, Snowball inglés",
            "segundos_extraccion": round(time.time() - t0, 1)}
    return matrices, info


# 4. Word2Vec: entrenamos con train y promediamos las palabras conocidas de cada resumen.
def hacer_word2vec(datos: dict[str, pd.DataFrame], salida: Path):
    from gensim.models import Word2Vec

    destino = carpeta_modelo(salida, "word2vec")
    destino.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tokens = {p: [tokenizar(s) for s in datos[p].summary] for p in PARTICIONES}
    modelo = Word2Vec(
        sentences=tokens["train"], vector_size=100, window=5,
        min_count=5, sg=1, epochs=5, workers=1, seed=SEMILLA,
    )

    def vectores(documentos):
        z = np.zeros((len(documentos), modelo.vector_size), dtype=np.float32)
        sin_tokens = total_tokens = oov = 0
        for i, doc in enumerate(documentos):
            total_tokens += len(doc)
            validos = [w for w in doc if w in modelo.wv]
            oov += len(doc) - len(validos)
            if validos:
                z[i] = np.mean([modelo.wv[w] for w in validos], axis=0)
            else:
                sin_tokens += 1  # Vector cero antes del escalado.
        return z, {"sin_tokens": sin_tokens, "tokens": total_tokens, "oov": oov}

    crudos, cobertura = {}, {}
    for p in PARTICIONES:
        crudos[p], cobertura[p] = vectores(tokens[p])
    escalador = StandardScaler().fit(crudos["train"])
    matrices = {p: escalador.transform(crudos[p]).astype(np.float32) for p in PARTICIONES}
    for p, x in matrices.items():
        np.save(destino / f"word2vec_{p}.npy", x)
    modelo.save(str(destino / "word2vec_modelo.model"))
    joblib.dump(escalador, destino / "word2vec_escalador.joblib")
    info = {"representacion": "word2vec", "tipo": "skip-gram entrenado solo con train",
            "vector_size": 100, "window": 5, "min_count": 5, "epochs": 5,
            "pooling": "media simple de palabras conocidas; cero si ninguna",
            "vocabulario": len(modelo.wv), "cobertura": cobertura,
            "segundos_extraccion": round(time.time() - t0, 1)}
    return matrices, info


# 5. Transformer: usamos texto sin limpiar, pesos congelados y media de tokens no padding.
def hacer_contextual(datos, salida, encoder, nombre, dispositivo, longitud, lote):
    import torch
    from transformers import AutoModel, AutoTokenizer

    destino = carpeta_modelo(salida, nombre)
    destino.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    device = "cuda" if dispositivo == "auto" and torch.cuda.is_available() else dispositivo
    if device == "auto":
        device = "cpu"
    if device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    tokenizer = AutoTokenizer.from_pretrained(encoder)
    modelo = AutoModel.from_pretrained(encoder).to(device).eval()
    for parametro in modelo.parameters():
        parametro.requires_grad_(False)
    if longitud > modelo.config.max_position_embeddings:
        raise ValueError("La longitud solicitada supera el máximo del encoder")
    matrices, truncados = {}, {}
    for p in PARTICIONES:
        textos = datos[p].summary.tolist()
        bloques, n_truncados = [], 0
        for inicio in range(0, len(textos), lote):
            grupo = textos[inicio:inicio + lote]
            largo = tokenizer(grupo, add_special_tokens=True, truncation=False, verbose=False)
            n_truncados += sum(len(ids) > longitud for ids in largo["input_ids"])
            entradas = tokenizer(
                grupo, padding=True, truncation=True, max_length=longitud,
                return_tensors="pt",
            ).to(device)
            with torch.inference_mode():
                estados = modelo(**entradas).last_hidden_state
                mascara = entradas["attention_mask"].unsqueeze(-1)
                vector = (estados * mascara).sum(dim=1) / mascara.sum(dim=1).clamp(min=1)
            bloques.append(vector.cpu().numpy().astype(np.float32))
        matrices[p] = np.vstack(bloques)
        np.save(destino / f"{nombre}_{p}.npy", matrices[p])
        truncados[p] = n_truncados
        print(f"{nombre}: {p}, {len(textos)} vectores, {n_truncados} truncados", flush=True)
    info = {"representacion": nombre, "encoder": encoder, "dispositivo": device,
            "pooling": "media de last_hidden_state con attention_mask, incluidos tokens especiales",
            "longitud_maxima": longitud, "politica_longitud": "truncar al final",
            "textos_truncados": truncados, "pesos": "congelados, sin fine-tuning",
            "segundos_extraccion": round(time.time() - t0, 1)}
    return matrices, info
