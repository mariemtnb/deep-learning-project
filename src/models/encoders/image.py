"""Encodeurs image. Tous renvoient des « jetons » de forme (B, C, N) :
N = 49 positions (7×7) pour DenseNet sur une image 224, N = 1 pour un vecteur mis en cache.
Ainsi les modules de fusion fonctionnent de la même façon dans les deux cas.
"""
from __future__ import annotations

import torch
from torch import nn


class DenseNetEncoder(nn.Module):
    """DenseNet-121 sans sa tête. pretrained=True charge les poids ImageNet (torchvision)."""

    out_dim = 1024

    def __init__(self, pretrained: bool = True, freeze: bool = True):
        super().__init__()
        from torchvision.models import DenseNet121_Weights, densenet121
        net = densenet121(weights=DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
        self.features = net.features
        self.set_trainable(not freeze)

    def set_trainable(self, flag: bool) -> None:
        for p in self.parameters():
            p.requires_grad = flag

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = torch.relu(self.features(x))            # (B, 1024, H/32, W/32)
        return f.flatten(2)                          # (B, 1024, N)


class CachedImageEncoder(nn.Module):
    """Vecteur DenseNet précalculé (moyenne spatiale de la carte 1024×7×7).

    Il standardise le vecteur avec la moyenne et l'écart-type calculés sur le train par
    l'étape `features` (tampons fixes, non appris). Pourquoi c'est exact pour FiLM :
    la modulation est affine canal par canal et la moyenne spatiale est linéaire, donc
    moyenne((1+γ)F + β) = (1+γ)·moyenne(F) + β. Appliquer FiLM au vecteur moyenné donne
    exactement le même résultat qu'appliquer FiLM à la carte puis moyenner.
    """

    out_dim = 1024

    def __init__(self, mean=None, std=None, dim: int = 1024):
        super().__init__()
        mean = torch.zeros(dim) if mean is None else torch.as_tensor(mean, dtype=torch.float32)
        std = torch.ones(dim) if std is None else torch.as_tensor(std, dtype=torch.float32)
        self.register_buffer("mean", mean)
        # Canaux quasi constants (std < 1e-3) : on ne les divise pas, sinon le moindre écart
        # (vue augmentée) explose et la perte devient NaN en précision mixte.
        self.register_buffer("std", torch.where(std < 1e-3, torch.ones_like(std), std))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / self.std).unsqueeze(-1)   # (B, 1024, 1)


def build_image_encoder(name: str, stats: dict | None = None, pretrained: bool = True,
                        freeze: bool = True) -> nn.Module:
    if name == "densenet121_cached":
        stats = stats or {}
        return CachedImageEncoder(stats.get("mean"), stats.get("std"))
    if name == "densenet121":
        return DenseNetEncoder(pretrained=pretrained, freeze=freeze)
    raise ValueError(f"encodeur image inconnu : {name}")
