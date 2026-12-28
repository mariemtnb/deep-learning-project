"""Export ONNX, calibration, référence de surveillance et registre MLflow (Tâche 6, partie A).

Utilisé par `src.evaluation.select` (premier modèle) et par `src.retrain` (challengers).
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from src import mlops
from src.common.config import Config
from src.evaluate import best_thresholds
from src.evaluation.common import ece, fit_platt
from src.heads import fast_auc, sigmoid
from src.models.full import FullModel


class _Enc(torch.nn.Module):
    def __init__(self, full):
        super().__init__()
        self.full = full

    def forward(self, image):
        f = self.full.feature_map(image)
        return f, f.mean(dim=(2, 3))


class _Head(torch.nn.Module):
    def __init__(self, full):
        super().__init__()
        self.full = full

    def forward(self, vector, tabular, mask_image, mask_tabular):
        return self.full.from_vector(vector, tabular, mask_image, mask_tabular)


def _export(mod, args, names, outs, dst: Path) -> None:
    torch.onnx.export(mod.eval(), args, str(dst), input_names=names, output_names=outs,
                      dynamic_axes={n: {0: "batch"} for n in [*names, *outs]},
                      opset_version=17, dynamo=False)


def export_encoder(encoder, size: int, dst: Path) -> None:
    full = FullModel(encoder.cpu().to(memory_format=torch.contiguous_format),
                     torch.nn.Identity())
    _export(_Enc(full), (torch.rand(2, 1, size, size),), ["image"], ["map", "vector"], dst)


def export_head(head, dst: Path, dim: int = 1024) -> None:
    full = FullModel(torch.nn.Identity(), head.cpu())
    _export(_Head(full), (torch.rand(2, dim), torch.rand(2, 4), torch.ones(2), torch.ones(2)),
            ["vector", "tabular", "mask_image", "mask_tabular"], ["logits"], dst)


def calibration(z_val: np.ndarray, y_val: np.ndarray) -> dict:
    a, b = fit_platt(z_val, y_val)
    s = a * z_val + b
    p = sigmoid(s)
    any_y = y_val.max(1) > 0
    lr = LogisticRegression(max_iter=2000).fit(s, any_y) if 0 < any_y.mean() < 1 else None
    th = best_thresholds(y_val, p)
    pred = p >= th
    return {"a": a.tolist(), "b": b.tolist(), "thresholds": np.clip(th, 1e-4, 1).tolist(),
            "prevalence": y_val.mean(0).tolist(),
            "sensitivity": [float(pred[y_val[:, k] == 1, k].mean()) if y_val[:, k].any() else None
                            for k in range(y_val.shape[1])],
            "specificity": [float((~pred[y_val[:, k] == 0, k]).mean())
                            for k in range(y_val.shape[1])],
            "any_finding": {"coef": (lr.coef_[0] if lr else np.zeros(y_val.shape[1])).tolist(),
                            "intercept": float(lr.intercept_[0]) if lr else 0.0}}


def reference(vec_val, tab_val, p_val, seed: int = 0) -> dict:
    """Référence = VALIDATION : même distribution que l'entraînement, mais jamais vue par
    l'encodeur (ses vecteurs d'entraînement sont plus « nets » que ceux de nouvelles images)."""
    v = np.asarray(vec_val, np.float32)
    k = min(32, len(v) - 1)
    pca = PCA(k, random_state=seed).fit(v)
    c = pca.transform(v)
    std = np.maximum(c.std(0), 1e-6)
    res = np.linalg.norm(v - pca.mean_ - c @ pca.components_, axis=1)
    maha = np.sqrt(((c / std) ** 2).mean(1))
    r = np.random.default_rng(seed).permutation(len(v))[:2000]
    return {"pca_mean": pca.mean_.astype(np.float32),
            "pca_components": pca.components_.astype(np.float32),
            "pca_std": std.astype(np.float32),
            "maha_limit": np.float32(np.percentile(maha, 99.5)),
            "residual_limit": np.float32(np.percentile(res, 99.5)),
            "embedding_sample": (c[r] / std).astype(np.float32),
            "tabular_sample": np.asarray(tab_val)[r].astype(np.float32),
            "probability_sample": np.asarray(p_val)[r].astype(np.float32),
            "tabular_background": np.asarray(tab_val)[r[:100]].astype(np.float32)}


def summary(y, z, cal: dict, classes) -> dict:
    """Métriques sur le jeu de référence (test officiel)."""
    a = fast_auc(y, z)
    return {"auc": float(np.nanmean(a)), "ece": ece(y, sigmoid(np.array(cal["a"]) * z + cal["b"])),
            "auc_per_class": {c: (None if np.isnan(v) else float(v))
                              for c, v in zip(classes, a, strict=True)}}


def write_package(dst: Path, cfg: Config, head, encoder_onnx: Path, cal: dict, ref: dict,
                  meta: dict) -> Path:
    dst.mkdir(parents=True, exist_ok=True)
    if encoder_onnx.resolve() != (dst / "encoder.onnx").resolve():
        shutil.copy2(encoder_onnx, dst / "encoder.onnx")
    export_head(head, dst / "head.onnx")
    (dst / "calibration.json").write_text(json.dumps(cal, indent=2), encoding="utf-8")
    np.savez_compressed(dst / "reference.npz", **ref)
    full = {"classes": cfg["preprocess"]["pathologies"], "vector_dim": 1024,
            "image_size": cfg["features"]["image_size"],
            "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"), **mlops.provenance(cfg), **meta}
    (dst / "meta.json").write_text(json.dumps(full, indent=2, ensure_ascii=False),
                                   encoding="utf-8")
    return dst
