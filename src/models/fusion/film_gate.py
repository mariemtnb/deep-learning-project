"""Fusion retenue en Tâche 3 : FiLM clinique sur les canaux visuels, puis porte apprise.

    [γ ; β] = W_f t + b_f            (W_f, b_f initialisés à 0 : départ = image seule)
    F'      = (1 + γ) ⊙ F + β        modulation canal par canal, F : (B, C, N)
    v       = moyenne_N(F')
    g       = σ(W_g [v ; t] + b_g)   porte (B, d)
    z       = P_v v + g ⊙ P_t t
"""
from __future__ import annotations

import torch
from torch import nn


class FiLMGatedFusion(nn.Module):
    def __init__(self, c_img: int, d_tab: int, dim: int):
        super().__init__()
        self.film = nn.Linear(d_tab, 2 * c_img)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.proj_v = nn.Linear(c_img, dim)
        self.proj_t = nn.Linear(d_tab, dim)
        self.gate = nn.Linear(c_img + d_tab, dim)
        self.out_dim = dim

    def forward(self, img, tab, mask):
        gamma, beta = self.film(tab).chunk(2, dim=-1)
        f = (1 + gamma.unsqueeze(-1)) * img + beta.unsqueeze(-1)
        v = f.mean(dim=2)
        g = torch.sigmoid(self.gate(torch.cat([v, tab], dim=-1)))
        z = self.proj_v(v) + g * self.proj_t(tab)
        return {"z": z, "gate": g, "gamma": gamma}
