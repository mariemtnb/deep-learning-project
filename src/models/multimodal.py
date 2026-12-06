"""Assemble encodeurs + fusion + tête à partir de la configuration (section `model`).

    model:
      modalities: [image, tabular]
      encoders: {image: densenet121_cached, tabular: mlp}
      fusion: film_gate            # single_image | single_tabular | concat | late | film_gate
      tab_dim: 64
      dim: 256
      dropout: 0.2
      modality_dropout: {image: 0.0, tabular: 0.2}
      aux_image_head: true

Changer d'encodeur ou de fusion = changer la config ; train.py ne bouge pas.
"""
from __future__ import annotations

import torch
from torch import nn

from .encoders.image import build_image_encoder
from .encoders.tabular import build_tabular_encoder
from .fusion import build_fusion


class ClassificationHead(nn.Module):
    def __init__(self, dim: int, n_classes: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, n_classes))

    def forward(self, z):
        return self.net(z)


class MultimodalModel(nn.Module):
    def __init__(self, cfg: dict, n_classes: int = 14, image_stats: dict | None = None,
                 pretrained: bool = True):
        super().__init__()
        self.cfg = cfg
        self.modalities = list(cfg["modalities"])
        enc = cfg["encoders"]
        c_img, d_tab = 1024, cfg["tab_dim"]
        if "image" in self.modalities:
            self.img_enc = build_image_encoder(enc["image"], image_stats, pretrained,
                                               cfg.get("freeze_encoders", True))
            c_img = self.img_enc.out_dim
            self.absent_image = nn.Parameter(torch.zeros(c_img))   # jeton « image absente »
        if "tabular" in self.modalities:
            self.tab_enc = build_tabular_encoder(enc["tabular"], d_tab)
            self.absent_tab = nn.Parameter(torch.zeros(d_tab))    # jeton « clinique absente »
        self.fusion = build_fusion(cfg["fusion"], c_img, d_tab, cfg["dim"], n_classes)
        self.head = (ClassificationHead(self.fusion.out_dim, n_classes, cfg["dropout"])
                     if self.fusion.out_dim else None)
        use_aux = cfg.get("aux_image_head", False) and "image" in self.modalities \
            and len(self.modalities) > 1 and cfg["fusion"] != "late"
        self.aux_head = nn.Linear(c_img, n_classes) if use_aux else None
        self.p_drop = cfg.get("modality_dropout", {}) if len(self.modalities) > 1 else {}

    def encoder_parameters(self):
        return [p for n, p in self.named_parameters() if n.startswith("img_enc.")]

    def _mask(self, batch_mask: dict, m: str, b: int, device) -> torch.Tensor:
        mk = batch_mask.get(m)
        mk = torch.ones(b, device=device) if mk is None else mk.to(device).float()
        p = self.p_drop.get(m, 0.0)
        if self.training and p > 0:
            mk = mk * (torch.rand(b, device=device) >= p).float()
        return mk

    def forward(self, inputs: dict, mask: dict | None = None) -> dict:
        mask = mask or {}
        ref = next(x for x in inputs.values() if x is not None)
        b, dev = ref.shape[0], ref.device
        img = tab = None
        used_mask = {}
        if "image" in self.modalities:
            m = self._mask(mask, "image", b, dev)
            x = inputs.get("image")
            img = self.img_enc(x) if x is not None else \
                self.absent_image.view(1, -1, 1).expand(b, -1, 1)
            mm = m.view(b, 1, 1)
            img = mm * img + (1 - mm) * self.absent_image.view(1, -1, 1)
            used_mask["image"] = m
        if "tabular" in self.modalities:
            m = self._mask(mask, "tabular", b, dev)
            x = inputs.get("tabular")
            tab = self.tab_enc(x) if x is not None else self.absent_tab.expand(b, -1)
            mm = m.view(b, 1)
            tab = mm * tab + (1 - mm) * self.absent_tab
            used_mask["tabular"] = m
        out = self.fusion(img, tab, used_mask)
        if self.head is not None:
            out["logits"] = self.head(out["z"])
        if self.aux_head is not None:
            out["aux_logits"] = self.aux_head(img.mean(dim=2))
        return out


def count_parameters(model: nn.Module) -> dict:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return {"trainable": trainable, "total": total}


def model_loss(out: dict, y: torch.Tensor, pos_weight: torch.Tensor | None,
               aux_weight: float) -> torch.Tensor:
    """BCE pondérée (+ λ·BCE de la tête image seule) ; fusion tardive : une perte par branche."""
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    if "branch_logits" in out:
        return sum(bce(v, y) for v in out["branch_logits"].values())
    loss = bce(out["logits"], y)
    if "aux_logits" in out and aux_weight > 0:
        loss = loss + aux_weight * bce(out["aux_logits"], y)
    return loss
