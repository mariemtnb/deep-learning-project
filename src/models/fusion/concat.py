"""Fusion simple : concaténation des représentations (fusion intermédiaire naïve).

    z = ReLU(W [GAP(F) ; t] + b)
"""
from __future__ import annotations

import torch
from torch import nn


class ConcatFusion(nn.Module):
    def __init__(self, c_img: int, d_tab: int, dim: int):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(c_img + d_tab, dim), nn.ReLU())
        self.out_dim = dim

    def forward(self, img, tab, mask):
        return {"z": self.proj(torch.cat([img.mean(dim=2), tab], dim=-1))}
