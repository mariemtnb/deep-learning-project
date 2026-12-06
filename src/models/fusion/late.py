"""Fusion tardive : une branche complète par modalité, moyenne des probabilités.

Chaque branche (projection + tête) est entraînée avec sa propre perte, comme deux
modèles unimodaux indépendants ; on les entraîne dans le même passage par commodité.
À la prédiction : p = moyenne des sigmoïdes des modalités présentes. On renvoie
logit(p) pour garder la même interface que les autres modèles.
"""
from __future__ import annotations

import torch
from torch import nn


class LateFusion(nn.Module):
    def __init__(self, c_img: int, d_tab: int, dim: int, n_classes: int, dropout: float = 0.2):
        super().__init__()
        def branch(d_in):
            return nn.Sequential(nn.Linear(d_in, dim), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(dim, n_classes))
        self.img_branch = branch(c_img)
        self.tab_branch = branch(d_tab)
        self.out_dim = None

    def forward(self, img, tab, mask):
        li = self.img_branch(img.mean(dim=2))
        lt = self.tab_branch(tab)
        w = torch.stack([mask["image"], mask["tabular"]], dim=-1).float()   # (B, 2)
        w = w / w.sum(dim=-1, keepdim=True).clamp_min(1.0)
        p = w[:, :1] * torch.sigmoid(li) + w[:, 1:] * torch.sigmoid(lt)
        p = p.clamp(1e-6, 1 - 1e-6)
        return {"logits": torch.log(p) - torch.log1p(-p),
                "branch_logits": {"image": li, "tabular": lt}}
