import argparse
from pathlib import Path

from parte2.analisis_encoders_clustering import clustering, comparar_encoders
from parte2.clasificacion_texto import entrenar_y_evaluar
from parte2.representaciones_texto import (
    DATOS, SALIDA, guardar_indice, hacer_contextual, hacer_tfidf,
    hacer_word2vec, leer_datos,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--representacion", choices=["tfidf", "word2vec", "contextual", "todas"],
                        default="todas")
    parser.add_argument("--datos", type=Path, default=DATOS)
    parser.add_argument("--salida", type=Path, default=SALIDA)
    parser.add_argument("--encoder", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--nombre", default="minilm", help="Nombre corto de los archivos contextuales")
    parser.add_argument("--dispositivo", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--longitud", type=int, default=512)
    parser.add_argument("--lote", type=int, default=16)
    parser.add_argument("--clustering", action="store_true")
    args = parser.parse_args()

    # Primero: leer la base común y guardar el orden de las filas.
    args.salida.mkdir(parents=True, exist_ok=True)
    datos = leer_datos(args.datos)
    guardar_indice(datos, args.salida)

    # Después: crear cada representación y entrenar su clasificador con ella.
    trabajos = ("tfidf", "word2vec", "contextual") if args.representacion == "todas" else (args.representacion,)
    for trabajo in trabajos:
        if trabajo == "tfidf":
            nombre = "tfidf"
            matrices, info = hacer_tfidf(datos, args.salida)
        elif trabajo == "word2vec":
            nombre = "word2vec"
            matrices, info = hacer_word2vec(datos, args.salida)
        else:
            nombre = args.nombre
            matrices, info = hacer_contextual(
                datos, args.salida, args.encoder, nombre, args.dispositivo, args.longitud, args.lote
            )
        entrenar_y_evaluar(matrices, datos, args.salida, nombre, info)

        # Por último: las extensiones solo usan vectores contextuales.
        if trabajo == "contextual":
            if args.clustering:
                clustering(matrices, datos, args.salida, nombre)
            comparar_encoders(args.salida)


if __name__ == "__main__":
    main()
