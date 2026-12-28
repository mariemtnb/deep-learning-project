"""Modèle complet image + clinique : encodeur DenseNet + tête de fusion entraînée en cache.

Il sert à l'explicabilité (gradients jusqu'aux pixels) et à l'export ONNX."""
from __future__ import annotations

import torch
from torch import nn

from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD


class FullModel(nn.Module):
    def __init__(self, encoder: nn.Module, fusion_model: nn.Module):
        super().__init__()
        self.enc, self.fus = encoder, fusion_model
        self.register_buffer("mean", IMAGENET_MEAN[None].clone())
        self.register_buffer("std", IMAGENET_STD[None].clone())

    def feature_map(self, gray: torch.Tensor) -> torch.Tensor:
        """gray : (B, 1, H, W) dans [0, 1] -> carte (B, 1024, H/32, W/32)."""
        x = (gray.expand(-1, 3, -1, -1) - self.mean) / self.std
        # relu non « in place » : la carte reste utilisable pour Grad-CAM
        return torch.relu(self.enc.features(x))

    def from_map(self, fmap, tab, m_img=None, m_tab=None) -> torch.Tensor:
        return self.from_vector(fmap.mean(dim=(2, 3)), tab, m_img, m_tab)

    def from_vector(self, v, tab, m_img=None, m_tab=None) -> torch.Tensor:
        one = torch.ones(len(tab), device=tab.device)
        return self.fus({"image": v, "tabular": tab},
                        {"image": one if m_img is None else m_img,
                         "tabular": one if m_tab is None else m_tab})["logits"]

    def forward(self, gray, tab, m_img=None, m_tab=None):
        return self.from_map(self.feature_map(gray), tab, m_img, m_tab)
