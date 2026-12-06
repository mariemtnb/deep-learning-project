"""Chargement et augmentations par modalité.

Image : lecture du PNG, niveaux de gris, redimensionnement, normalisation ImageNet.
  Augmentations (entraînement seulement) : petite rotation (±7°), translation (±5 %),
  zoom (0,95 à 1,05), luminosité/contraste (±10 %).
  Pas de retournement horizontal : il mettrait le cœur à droite. Les labels NIH ne
  parlent pas de latéralité, mais l'image deviendrait anatomiquement fausse, et les
  boîtes englobantes ne correspondraient plus.
Tabulaire : même encodage qu'en Tâche 3 (âge centré-réduit, sexe, AP, log(1 + suivi)).
  Augmentation : bruit gaussien sur l'âge (σ = 1 an). On ne touche jamais au sexe, à la
  vue ni au suivi : ce sont des faits liés au cliché, les changer rendrait la paire
  image/clinique incohérente (une image AP décrite comme PA).
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
AGE_MEAN, AGE_STD = 47.0, 17.0
N_TAB = 4


def load_image(path, size: int) -> torch.Tensor:
    """PNG -> tenseur (1, size, size) dans [0, 1]. Les quelques images RGBA passent en L."""
    with Image.open(path) as im:
        im = im.convert("L").resize((size, size), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return torch.from_numpy(arr)[None]


def augment_image(x: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """x : (1, H, W) dans [0, 1]. Transformation affine aléatoire + luminosité/contraste."""
    from torchvision.transforms.v2 import functional as F

    def u(a: float, b: float) -> float:
        return float(torch.empty(1).uniform_(a, b, generator=gen))

    h, w = x.shape[-2:]
    x = F.affine(x, angle=u(-7, 7), translate=[int(u(-0.05, 0.05) * w), int(u(-0.05, 0.05) * h)],
                 scale=u(0.95, 1.05), shear=[0.0, 0.0])
    x = (x - x.mean()) * u(0.9, 1.1) + x.mean() + u(-0.1, 0.1)
    return x.clamp(0, 1)


def normalize_image(x: torch.Tensor) -> torch.Tensor:
    """(1, H, W) -> (3, H, W) normalisé ImageNet (le gris est répliqué sur 3 canaux)."""
    return (x.expand(3, -1, -1) - IMAGENET_MEAN) / IMAGENET_STD


def encode_tabular(age, is_male, is_ap, followup) -> torch.Tensor:
    return torch.tensor([(float(age) - AGE_MEAN) / AGE_STD, float(is_male), float(is_ap),
                         float(np.log1p(followup))], dtype=torch.float32)


def encode_tabular_frame(df) -> np.ndarray:
    """Version vectorisée pour toute une table (même encodage que encode_tabular)."""
    return np.column_stack([
        (df["age_clean"].to_numpy(np.float32) - AGE_MEAN) / AGE_STD,
        (df["gender"] == "M").to_numpy(np.float32),
        (df["view"] == "AP").to_numpy(np.float32),
        np.log1p(df["followup"].to_numpy(np.float32)),
    ]).astype(np.float32)


def augment_tabular(t: torch.Tensor, gen: torch.Generator | None = None,
                    age_sigma_years: float = 1.0) -> torch.Tensor:
    """Bruit sur l'âge seulement ; t : (..., 4)."""
    t = t.clone()
    noise = torch.randn(t.shape[:-1], generator=gen) * (age_sigma_years / AGE_STD)
    t[..., 0] = t[..., 0] + noise
    return t
