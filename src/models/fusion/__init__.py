"""Modules de fusion. Interface commune :

    fusion = build_fusion(name, c_img, d_tab, dim, n_classes)
    out = fusion(img, tab, mask)       # img : (B, C, N) ou None ; tab : (B, d_t) ou None
    out["z"]  -> représentation (B, dim) passée à la tête     (concat, film_gate, single_*)
    out["logits"] -> prédiction déjà calculée                 (late : pas de tête commune)
    + éventuellement out["gate"], out["branch_logits"]

Les vecteurs des modalités absentes ont déjà été remplacés par un jeton appris dans
MultimodalModel ; `mask` sert aux fusions qui pondèrent les modalités (late).
"""
from __future__ import annotations

from .concat import ConcatFusion
from .film_gate import FiLMGatedFusion
from .late import LateFusion
from .single import SingleModality

REGISTRY = {
    "single_image": lambda c, t, d, k: SingleModality("image", c, d),
    "single_tabular": lambda c, t, d, k: SingleModality("tabular", t, d),
    "concat": lambda c, t, d, k: ConcatFusion(c, t, d),
    "late": lambda c, t, d, k: LateFusion(c, t, d, k),
    "film_gate": lambda c, t, d, k: FiLMGatedFusion(c, t, d),
}


def build_fusion(name: str, c_img: int, d_tab: int, dim: int, n_classes: int):
    if name not in REGISTRY:
        raise ValueError(f"fusion inconnue : {name} (connues : {sorted(REGISTRY)})")
    return REGISTRY[name](c_img, d_tab, dim, n_classes)
