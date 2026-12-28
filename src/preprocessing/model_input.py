"""Entrées du modèle : le même code à l'entraînement et à l'inférence.

NumPy et Pillow seulement (pas de torch), pour que l'image Docker de l'API reste légère.
src/data/transforms.py appelle ces fonctions pendant l'entraînement ; src/serving/model.py
les appelle pendant l'inférence. Un test vérifie que les deux chemins donnent le même résultat.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

AGE_MEAN, AGE_STD = 47.0, 17.0
TAB_NAMES = ("age", "sex", "view", "followup")


def image_array(source, size: int) -> np.ndarray:
    """Fichier (chemin ou objet fichier) -> (size, size) float32 dans [0, 1], en gris."""
    with Image.open(source) as im:
        im = im.convert("L").resize((size, size), Image.BILINEAR)
        return np.asarray(im, dtype=np.float32) / 255.0


def tabular_array(age, is_male, is_ap, followup) -> np.ndarray:
    """(…, 4) float32 : âge centré-réduit, homme, vue AP, log(1 + suivi)."""
    return np.stack([(np.asarray(age, np.float32) - AGE_MEAN) / AGE_STD,
                     np.asarray(is_male, np.float32), np.asarray(is_ap, np.float32),
                     np.log1p(np.asarray(followup, np.float32))], axis=-1).astype(np.float32)
