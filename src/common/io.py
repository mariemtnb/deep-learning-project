"""Lecture des fichiers Parquet."""
from __future__ import annotations

import pandas as pd
from pyarrow.fs import LocalFileSystem


def read_table(path) -> pd.DataFrame:
    """pd.read_parquet, sans confier d'objet Python aux threads de pyarrow.

    Avec un simple chemin, pandas ouvre lui-même le fichier et passe cet objet Python à pyarrow.
    Si un thread de pyarrow le libère pendant l'arrêt de l'interpréteur, Python 3.13 bloque ce
    thread et le processus ne se termine jamais (vu dans la CI, environ 1 fois sur 20). En
    donnant le système de fichiers, c'est pyarrow qui ouvre le fichier : plus rien à libérer.
    """
    return pd.read_parquet(str(path), filesystem=LocalFileSystem())
