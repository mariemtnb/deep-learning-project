"""Outils partagés de la Tâche 5 : seuils, calibration, bootstrap, tests statistiques."""
from __future__ import annotations

import json

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import binomtest

from src.common.config import Config
from src.heads import fast_auc, head_config, load_data, logits, sigmoid, train_head

BLUE, ORANGE, GREY, GREEN = "#2f6f95", "#b9531f", "#8a97a3", "#4b8b5a"
NAMES = {"image_only": "Image seule", "tabular_only": "Clinique seule",
         "late": "Fusion tardive", "concat": "Concaténation", "film_gate": "FiLM + porte"}


def tuned(cfg: Config, family: str) -> dict:
    s = json.loads(cfg.report("t5/search.json").read_text(encoding="utf-8"))
    best = dict(s[family]["best"])
    best.setdefault("encoder", "finetuned")
    return best


class DataBank:
    """Garde en mémoire GPU le dernier couple (encodeur, graine) chargé."""

    def __init__(self, cfg, device, splits=("train", "val", "test")):
        self.cfg, self.device, self.splits = cfg, device, splits
        self.key, self.val = None, None

    def get(self, encoder: str, seed: int):
        if self.key != (encoder, seed):
            self.val = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self.val = load_data(self.cfg, encoder, seed, self.device, self.splits)
            self.key = (encoder, seed)
        return self.val


def fit(cfg, bank, exp: str, over: dict, seed: int):
    """Entraîne puis renvoie (modèle, données)."""
    data, stats = bank.get(over.get("encoder", "finetuned"), seed)
    m, h = head_config(cfg, exp, over)
    return train_head(data, stats, m, h, seed, bank.device), data


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #
def fit_platt(z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Par classe : p = σ(a·z + b), a > 0, ajusté sur la VALIDATION. La perte pondérée
    (pos_weight) gonfle les probabilités ; a et b les ramènent aux fréquences réelles.
    a > 0 : l'ordre des scores, donc l'AUC, ne change pas."""
    a, b = np.ones(z.shape[1]), np.zeros(z.shape[1])
    for k in range(z.shape[1]):
        t, x = y[:, k], z[:, k]
        if not 0 < t.sum() < len(t):
            continue

        def nll(w, x=x, t=t):
            s = np.exp(w[0]) * x + w[1]
            return float(np.mean(np.logaddexp(0, s) - t * s))
        w = minimize(nll, [0.0, 0.0], method="Nelder-Mead").x
        a[k], b[k] = np.exp(w[0]), w[1]
    return a, b


def ece(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    """Expected Calibration Error par classe (bacs d'effectifs égaux), moyenne des classes."""
    out = []
    for k in range(y.shape[1]):
        o = np.argsort(p[:, k])
        out.append(sum(len(c) / len(o) * abs(p[c, k].mean() - y[c, k].mean())
                       for c in np.array_split(o, bins) if len(c)))
    return float(np.mean(out))


# --------------------------------------------------------------------------- #
# Incertitude et tests
# --------------------------------------------------------------------------- #
def bootstrap_auc(y, preds: dict[str, np.ndarray], groups, n_boot: int, seed: int) -> dict:
    """Bootstrap par PATIENT, tirages communs à tous les modèles (différences appariées)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    by = np.split(np.argsort(inv, kind="stable"), np.cumsum(np.bincount(inv))[:-1])
    draws = {k: np.zeros((n_boot, y.shape[1])) for k in preds}
    for b in range(n_boot):
        idx = np.concatenate([by[i] for i in rng.integers(0, len(uniq), len(uniq))])
        for k, p in preds.items():
            draws[k][b] = fast_auc(y[idx], p[idx])
    return draws


def ci(x) -> list[float]:
    return [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]


def mcnemar(ok_a: np.ndarray, ok_b: np.ndarray) -> dict:
    """Test exact de McNemar sur des décisions appariées (justes / fausses)."""
    n01, n10 = int((~ok_a & ok_b).sum()), int((ok_a & ~ok_b).sum())
    p = binomtest(n10, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"a_seul_juste": n10, "b_seul_juste": n01, "p": float(p)}


def holm(p: list[float]) -> list[float]:
    o, m, out, run = np.argsort(p), len(p), np.empty(len(p)), 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[j]))
        out[j] = run
    return out.tolist()


def write(cfg: Config, name: str, obj) -> object:
    p = cfg.report(f"t5/{name}.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


__all__ = ["BLUE", "ORANGE", "GREY", "GREEN", "NAMES", "DataBank", "tuned", "fit", "fit_platt",
           "ece", "bootstrap_auc", "ci", "mcnemar", "holm", "write", "logits", "sigmoid"]


def load_t5(cfg: Config, family: str, seed: int, device):
    """Tête entraînée par l'étape `protocol`."""
    from src.models.multimodal import MultimodalModel
    ck = torch.load(cfg.path("models") / "t5" / family / f"seed{seed}.pt", map_location="cpu",
                    weights_only=False)
    m = MultimodalModel(ck["model_cfg"], len(cfg["preprocess"]["pathologies"]), pretrained=False)
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck


def load_encoder(cfg: Config, encoder: str, seed: int, device):
    from src.models.encoders.image import DenseNetEncoder
    if encoder == "imagenet":
        enc = DenseNetEncoder(pretrained=cfg["features"]["pretrained"])
    else:
        enc = DenseNetEncoder(pretrained=False)
        seeds = cfg["finetune"]["seeds"]
        ck = torch.load(cfg.path("models") / "encoder_ft" / f"seed{seeds[seed % len(seeds)]}.pt",
                        map_location="cpu", weights_only=False)
        enc.load_state_dict({k.removeprefix("enc."): v for k, v in ck["state_dict"].items()
                             if k.startswith("enc.")})
    return enc.to(device).eval()
