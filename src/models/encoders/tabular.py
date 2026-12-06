"""Encodeur des 4 variables cliniques : MLP 4 → d → d (ReLU), comme en Tâche 3.

Les variables catégorielles (sexe, vue) sont binaires : un plongement appris de dimension
1 par valeur reviendrait à la même chose qu'une entrée 0/1, on garde donc l'entrée brute.
"""
from __future__ import annotations

from torch import nn


class TabularMLP(nn.Module):
    def __init__(self, n_in: int = 4, dim: int = 64):
        super().__init__()
        self.out_dim = dim
        self.net = nn.Sequential(nn.Linear(n_in, dim), nn.ReLU(), nn.Linear(dim, dim), nn.ReLU())

    def forward(self, x):
        return self.net(x)


def build_tabular_encoder(name: str, dim: int = 64) -> nn.Module:
    if name == "mlp":
        return TabularMLP(4, dim)
    raise ValueError(f"encodeur tabulaire inconnu : {name}")
