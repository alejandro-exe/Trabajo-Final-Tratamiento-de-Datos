"""Limpieza lingüística compartida por TF-IDF y Word2Vec."""

import re

from nltk.stem import SnowballStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


PATRON = re.compile(r"[a-zA-Z]{3,}")
STOPWORDS = set(ENGLISH_STOP_WORDS)
STEMMER = SnowballStemmer("english")


def tokenizar(texto: str) -> list[str]:
    """Minúsculas, letras de al menos tres caracteres, stopwords y stemming."""
    return [STEMMER.stem(w) for w in PATRON.findall(texto.lower())
            if w not in STOPWORDS]
