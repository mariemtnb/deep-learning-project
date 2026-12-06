"""Pas de fusion : une seule modalité (baselines unimodales)."""
from __future__ import annotations

from torch import nn


class SingleModality(nn.Module):
    def __init__(self, modality: str, d_in: int, dim: int):
        super().__init__()
        self.modality = modality
        self.proj = nn.Sequential(nn.Linear(d_in, dim), nn.ReLU())
        self.out_dim = dim

    def forward(self, img, tab, mask):
        x = img.mean(dim=2) if self.modality == "image" else tab
        return {"z": self.proj(x)}
