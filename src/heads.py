"""Entraînement rapide des têtes de fusion sur vecteurs image en cache (Tâches 5 et 6).

Même modèle (MultimodalModel), même perte et mêmes métriques que src/train.py, mais toutes
les données tiennent sur le GPU : une époque prend moins d'une seconde. C'est ce qui rend
possible 40 essais Optuna par famille de modèles, 5 graines par ablation, et le
réentraînement depuis l'interface.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata

from src.common.config import Config
from src.common.io import read_table
from src.data.transforms import AGE_STD, encode_tabular_frame
from src.models.multimodal import MultimodalModel, model_loss
from src.train import pos_weight, set_seed

ENCODERS = ("imagenet", "finetuned")


@dataclass
class Split:
    img: torch.Tensor
    aug: torch.Tensor | None
    tab: torch.Tensor
    y: torch.Tensor
    y_np: np.ndarray
    rows: np.ndarray


def table(cfg: Config) -> pd.DataFrame:
    return read_table(cfg.processed("dataset.parquet"))


def feature_dir(cfg: Config, encoder: str, seed: int):
    if encoder == "imagenet":
        return cfg.path("features")
    seeds = cfg["finetune"]["seeds"]
    return cfg.path("features_ft") / f"seed{seeds[seed % len(seeds)]}"


def load_data(cfg: Config, encoder: str, seed: int, device, splits=("train", "val", "test"),
              df: pd.DataFrame | None = None) -> tuple[dict[str, Split], dict]:
    df = table(cfg) if df is None else df
    d = feature_dir(cfg, encoder, seed)
    clean = np.load(d / "image_clean.npy", mmap_mode="r")
    y = df[[f"lbl_{p}" for p in cfg["preprocess"]["pathologies"]]].to_numpy(np.float32)
    tab, out = encode_tabular_frame(df), {}
    for s in splits:
        r = np.flatnonzero(df["split"].to_numpy() == s)
        aug = None
        if s == "train":
            aug = torch.from_numpy(np.load(d / "image_aug.npy", mmap_mode="r")[r]).to(device)
        out[s] = Split(torch.from_numpy(clean[r]).to(device), aug,
                       torch.from_numpy(tab[r]).to(device), torch.from_numpy(y[r]).to(device),
                       y[r], r)
    return out, dict(np.load(d / "stats.npz"))


def fast_auc(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """AUC par classe par les rangs (égal à roc_auc_score, sans sa surcharge)."""
    out = np.full(y.shape[1], np.nan)
    for k in range(y.shape[1]):
        n1 = y[:, k].sum()
        n0 = len(y) - n1
        if n1 and n0:
            out[k] = (rankdata(p[:, k])[y[:, k] == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
    return out


def macro_auc(y, p) -> float:
    a = fast_auc(y, p)
    return float(np.nanmean(a)) if np.isfinite(a).any() else float("nan")


@torch.inference_mode()
def logits(model, img, tab, m_img=None, m_tab=None, bs: int = 16384) -> np.ndarray:
    """Logits ; m_img / m_tab : masques (N,) ou scalaire, 1 = modalité présente."""
    model.eval()
    n, dev, out = len(tab), tab.device, []

    def mk(m):
        if m is None:
            m = 1.0
        return torch.full((n,), float(m), device=dev) if np.isscalar(m) else \
            torch.as_tensor(m, dtype=torch.float32, device=dev)
    mi, mt = mk(m_img), mk(m_tab)
    for i in range(0, n, bs):
        s = slice(i, i + bs)
        o = model({"image": img[s].float(), "tabular": tab[s]},
                  {"image": mi[s], "tabular": mt[s]})
        out.append(o["logits"].float().cpu().numpy())
    return np.concatenate(out)


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def train_head(data: dict[str, Split], stats: dict, mcfg: dict, h: dict, seed: int, device,
               on_epoch=None, init_state: dict | None = None,
               sample_weight: torch.Tensor | None = None) -> dict:
    """h : lr, batch_size, weight_decay, epochs, patience, warmup_epochs, grad_clip,
    pos_weight. on_epoch(epoch, val_auc) peut lever TrialPruned. Le test n'est pas lu."""
    set_seed(seed, deterministic=True)
    tr, va = data["train"], data["val"]
    n_cls = tr.y.shape[1]
    model = MultimodalModel(mcfg, n_cls, stats, pretrained=False).to(device)
    if init_state:
        model.load_state_dict(init_state)
    opt = torch.optim.AdamW(model.parameters(), lr=h["lr"], weight_decay=h["weight_decay"])
    warm, n_ep = h["warmup_epochs"], h["epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: (e + 1) / (warm + 1) if e < warm
                                              else 0.5 * (1 + math.cos(math.pi * (e - warm)
                                                                       / max(1, n_ep - warm))))
    pw = pos_weight(tr.y_np, h["pos_weight"]).to(device)
    gen = torch.Generator(device).manual_seed(seed)
    n, bs = len(tr.y), int(h["batch_size"])
    best, best_ep, state, bad, history = -math.inf, 0, None, 0, []
    for ep in range(n_ep):
        model.train()
        order = torch.multinomial(sample_weight, n, True, generator=gen) \
            if sample_weight is not None else torch.randperm(n, device=device, generator=gen)
        tot = torch.zeros((), device=device)
        for i in range(0, n, bs):
            r = order[i:i + bs]
            x, t = tr.img[r].float(), tr.tab[r].clone()
            if h.get("augment", True):
                if tr.aug is not None:
                    pick = torch.rand(len(r), device=device, generator=gen) < 0.5
                    x = torch.where(pick[:, None], tr.aug[r].float(), x)
                t[:, 0] += torch.randn(len(r), device=device, generator=gen) / AGE_STD
            out = model({"image": x, "tabular": t}, {})
            loss = model_loss(out, tr.y[r], pw, mcfg.get("aux_weight", 0.0))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), h["grad_clip"])
            opt.step()
            tot += loss.detach() * len(r)
        sched.step()
        if not torch.isfinite(tot):
            raise FloatingPointError("perte non finie")
        auc = macro_auc(va.y_np, logits(model, va.img, va.tab))
        history.append({"epoch": ep, "train_loss": float(tot) / n, "val_auc": auc})
        score = auc if math.isfinite(auc) else -float(tot) / n
        if state is None or score > best:
            best, best_ep, bad = score, ep, 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        if on_epoch:
            on_epoch(ep, best)
        if bad >= h["patience"]:
            break
    model.load_state_dict(state)
    return {"model": model.eval(), "best_val_auc": best, "best_epoch": best_ep,
            "history": history}


def head_config(cfg: Config, exp: str, over: dict | None = None) -> tuple[dict, dict]:
    """(config modèle, hyperparamètres) d'une expérience, modifiée par `over`.
    Clés de `over` : dim, dropout, p_mod, aux_weight, lr, batch_size, weight_decay…"""
    from src.train import model_config
    m = copy.deepcopy(model_config(cfg, exp))
    h = {k: cfg["train"][k] for k in ("lr", "batch_size", "weight_decay", "epochs", "patience",
                                      "warmup_epochs", "grad_clip", "pos_weight")}
    for k, v in (over or {}).items():
        if k == "p_mod":
            m["modality_dropout"] = {"image": v["image"], "tabular": v["tabular"]} \
                if isinstance(v, dict) else {"image": 0.0, "tabular": v}
        elif k in ("dim", "tab_dim", "dropout", "aux_weight", "aux_image_head", "fusion",
                   "modalities"):
            m[k] = v
        elif k != "encoder":
            h[k] = v
    return m, h
