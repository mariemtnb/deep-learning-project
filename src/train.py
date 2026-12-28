"""Étape `train` : entraîne une expérience (un modèle) pour chaque graine.

    python -m src.train --exp film_gate [--config configs/params.yaml]

Pour chaque graine : sélection du meilleur point de contrôle sur l'AUC macro de
VALIDATION, arrêt anticipé, sauvegarde dans models/<exp>/seed<s>.pt, et une exécution
MLflow (paramètres, traçabilité Git/DVC, courbes par époque, modèle). Le test n'est pas
touché ici : c'est l'étape `evaluate`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time

import numpy as np
import psutil
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

from src import mlops
from src.common.config import Config, load_config
from src.common.io import read_table
from src.common.tracking import stage_run
from src.data.dataset import MultimodalDataset, load_features, multimodal_collate
from src.models.multimodal import MultimodalModel, count_parameters, model_loss


# --------------------------------------------------------------------------- #
# Configuration et reproductibilité
# --------------------------------------------------------------------------- #
def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def model_config(cfg: Config, exp: str) -> dict:
    if exp not in cfg["experiments"]:
        raise SystemExit(f"expérience inconnue : {exp} ({sorted(cfg['experiments'])})")
    return _merge(cfg["model"], cfg["experiments"][exp])


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Graines Python, NumPy et PyTorch. En mode déterministe, PyTorch refuse (avertit)
    les opérations non déterministes ; cuDNN est mis en mode déterministe. Sur CPU deux
    exécutions donnent alors des poids identiques ; sur GPU, quelques noyaux restent non
    déterministes (sommes atomiques) et deux exécutions peuvent différer très légèrement."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def get_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


# --------------------------------------------------------------------------- #
# Données
# --------------------------------------------------------------------------- #
def image_source(mcfg: dict) -> str:
    return "cached" if mcfg["encoders"]["image"].endswith("_cached") else "pixels"


def make_datasets(cfg: Config, mcfg: dict, seed: int, splits=("train", "val", "test")):
    table = read_table(cfg.processed("dataset.parquet"))
    path = cfg["preprocess"]["pathologies"]
    src = image_source(mcfg)
    feats = load_features(cfg.path("features")) if ("image" in mcfg["modalities"]
                                                    and src == "cached") else None
    common = dict(modalities=mcfg["modalities"], image_source=src,
                  image_root=cfg.path("nih_images"), features=feats,
                  image_size=cfg["features"]["image_size"], seed=seed)
    ds = {s: MultimodalDataset(table, s, path, train=(s == "train"), **common) for s in splits}
    return ds, (feats["stats"] if feats else None)


def make_loader(ds, batch_size: int, shuffle: bool, seed: int, workers: int = 0):
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g,
                      collate_fn=multimodal_collate, num_workers=workers,
                      drop_last=False)


def pos_weight(y: np.ndarray, mode: str) -> torch.Tensor:
    p = y.sum(0)
    n = len(y) - p
    w = np.where(p > 0, n / np.maximum(p, 1), 1.0)
    if mode == "sqrt":
        w = np.sqrt(w)
    elif mode in (None, "none"):
        w = np.ones_like(w)
    return torch.tensor(w, dtype=torch.float32)


def to_device(batch: dict, device) -> dict:
    return {"inputs": {k: (v.to(device, non_blocking=True) if v is not None else None)
                       for k, v in batch["inputs"].items()},
            "mask": {k: v.to(device) for k, v in batch["mask"].items()},
            "y": batch["y"].to(device)}


# --------------------------------------------------------------------------- #
# Métriques
# --------------------------------------------------------------------------- #
def macro_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    aucs, aps = [], []
    for k in range(y.shape[1]):
        if 0 < y[:, k].sum() < len(y):
            aucs.append(roc_auc_score(y[:, k], p[:, k]))
            aps.append(average_precision_score(y[:, k], p[:, k]))
        else:
            aucs.append(np.nan)
            aps.append(np.nan)
    return {"auc_macro": float(np.nanmean(aucs)) if not np.all(np.isnan(aucs)) else float("nan"),
            "ap_macro": float(np.nanmean(aps)) if not np.all(np.isnan(aps)) else float("nan"),
            "auc_per_class": [float(a) for a in aucs]}


@torch.no_grad()
def predict(model, loader, device, mask_override: dict | None = None, amp: bool = False):
    model.eval()
    probs, ys, losses, gates = [], [], [], []
    for batch in loader:
        b = to_device(batch, device)
        if mask_override:
            for m, v in mask_override.items():
                b["mask"][m] = torch.full_like(b["mask"][m], v, dtype=torch.float32)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            out = model(b["inputs"], b["mask"])
        logits = out["logits"].float()
        losses.append(torch.nn.functional.binary_cross_entropy_with_logits(
            logits, b["y"], reduction="sum").item())
        probs.append(torch.sigmoid(logits).cpu().numpy())
        ys.append(b["y"].cpu().numpy())
        if "gate" in out:
            gates.append(out["gate"].float().mean(dim=1).cpu().numpy())
    y, p = np.concatenate(ys), np.concatenate(probs)
    res = macro_metrics(y, p)
    res["loss"] = sum(losses) / y.size
    if gates:
        res["gate_mean"] = float(np.concatenate(gates).mean())
    return res, y, p


# --------------------------------------------------------------------------- #
# Entraînement d'une graine
# --------------------------------------------------------------------------- #
def _grad_norm(params) -> float:
    g = [p.grad.detach().float().norm() for p in params if p.grad is not None]
    return float(torch.norm(torch.stack(g))) if g else 0.0


def train_one(cfg: Config, exp: str, seed: int, epochs: int | None = None,
              log=print, use_mlflow: bool = True) -> dict:
    tcfg, mcfg = cfg["train"], model_config(cfg, exp)
    set_seed(seed, tcfg["deterministic"])
    device = get_device(tcfg["device"])
    amp = bool(tcfg["amp"]) and device.type == "cuda"
    ds, stats = make_datasets(cfg, mcfg, seed, splits=("train", "val"))
    train_dl = make_loader(ds["train"], tcfg["batch_size"], True, seed, tcfg["num_workers"])
    val_dl = make_loader(ds["val"], tcfg["batch_size"] * 2, False, seed, tcfg["num_workers"])
    n_cls = ds["train"].y.shape[1]

    model = MultimodalModel(mcfg, n_cls, stats, pretrained=cfg["features"]["pretrained"])
    model.to(device)
    enc_params = model.encoder_parameters()
    enc_ids = {id(p) for p in enc_params}
    rest = [p for p in model.parameters() if id(p) not in enc_ids]
    groups = [{"params": rest, "lr": tcfg["lr"]}]
    if enc_params:
        groups.append({"params": enc_params, "lr": tcfg["lr_encoder"]})
    opt = torch.optim.AdamW(groups, weight_decay=tcfg["weight_decay"])
    n_epochs = epochs or tcfg["epochs"]
    warm = tcfg["warmup_epochs"]

    def lr_lambda(e):
        if e < warm:
            return (e + 1) / (warm + 1)
        return 0.5 * (1 + math.cos(math.pi * (e - warm) / max(1, n_epochs - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    pw = pos_weight(ds["train"].y, tcfg["pos_weight"]).to(device)
    params = count_parameters(model)
    tab_params = list(model.tab_enc.parameters()) if hasattr(model, "tab_enc") else []

    run = None
    if use_mlflow:
        mlflow = mlops.setup(cfg)
        run = mlflow.start_run(run_name=f"{exp}-s{seed}")
        mlflow.set_tags({"model_type": mlops.MODEL_TYPE.get(exp, exp), "experiment_name": exp,
                         "seed": seed, "author": cfg["tracking"]["author"],
                         "device": str(device), **mlops.provenance(cfg)})
        mlflow.log_params(mlops.flatten({"model": mcfg, "train": {**tcfg, "epochs": n_epochs},
                                         "features": cfg["features"], "exp": exp,
                                         "params_trainable": params["trainable"]}))

    history, best, best_state, bad, best_epoch = [], -math.inf, None, 0, 0
    proc = psutil.Process()
    try:
        for epoch in range(n_epochs):
            if tcfg.get("unfreeze_after") is not None and epoch == tcfg["unfreeze_after"] \
                    and hasattr(model.img_enc, "set_trainable"):
                model.img_enc.set_trainable(True)
                log(f"époque {epoch} : encodeur image dégelé (lr {tcfg['lr_encoder']})")
            ds["train"].set_epoch(epoch)
            model.train()
            t0 = time.perf_counter()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            tot, n, gn_tab, gn_all = 0.0, 0, [], []
            for batch in train_dl:
                b = to_device(batch, device)
                with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                    out = model(b["inputs"], b["mask"])
                    # BCEWithLogits est calculée en float32 même sous autocast.
                    loss = model_loss(out, b["y"], pw, mcfg.get("aux_weight", 0.0))
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"perte non finie à l'époque {epoch}")
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                gn_all.append(float(torch.nn.utils.clip_grad_norm_(model.parameters(),
                                                                   tcfg["grad_clip"])))
                gn_tab.append(_grad_norm(tab_params))
                scaler.step(opt)
                scaler.update()
                tot += loss.item() * len(b["y"])
                n += len(b["y"])
            sched.step()
            dt = time.perf_counter() - t0
            val, _, _ = predict(model, val_dl, device, amp=amp)
            mem = (torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda"
                   else proc.memory_info().rss / 2**20)
            rec = {"epoch": epoch, "train_loss": tot / n, "val_loss": val["loss"],
                   "val_auc": val["auc_macro"], "val_ap": val["ap_macro"],
                   "epoch_time_s": dt, "memory_mb": mem, "lr": opt.param_groups[0]["lr"],
                   "grad_norm": float(np.mean(gn_all)),
                   "grad_norm_tabular_encoder": float(np.mean(gn_tab))}
            if "gate_mean" in val:
                rec["val_gate_mean"] = val["gate_mean"]
            history.append(rec)
            log(f"[{exp} s{seed}] ép {epoch:02d} perte {rec['train_loss']:.4f}/"
                f"{rec['val_loss']:.4f} AUC val {rec['val_auc']:.4f} ({dt:.1f} s)")
            if run is not None:
                mlflow.log_metrics({k: v for k, v in rec.items() if k != "epoch"}, step=epoch)
            score = rec["val_auc"] if not math.isnan(rec["val_auc"]) else -rec["val_loss"]
            if score > best:
                best, bad = score, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = epoch
            else:
                bad += 1
                if bad >= tcfg["patience"]:
                    log(f"arrêt anticipé à l'époque {epoch} (meilleure : {best_epoch})")
                    break

        out_dir = cfg.path("models") / exp
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt = out_dir / f"seed{seed}.pt"
        summary = {"exp": exp, "seed": seed, "best_epoch": best_epoch,
                   "best_val_auc": history[best_epoch]["val_auc"],
                   "best_val_ap": history[best_epoch]["val_ap"],
                   "epochs_run": len(history),
                   "epoch_time_s": float(np.mean([h["epoch_time_s"] for h in history])),
                   "params": params, "device": str(device),
                   "run_id": run.info.run_id if run else None}
        torch.save({"state_dict": best_state, "model_cfg": mcfg, "summary": summary,
                    "history": history}, ckpt)
        if run is not None:
            mlflow.log_metrics({"best_val_auc": summary["best_val_auc"],
                                "best_epoch": best_epoch})
            mlflow.log_dict(mcfg, "config/model.json")
            mlflow.log_dict(cfg.raw["train"], "config/train.json")
            mlflow.log_artifact(str(ckpt), "model")
    finally:
        if run is not None:
            mlflow.end_run()
    return {**summary, "history": history, "checkpoint": str(ckpt)}


def run(cfg: Config, exp: str, epochs: int | None = None, seeds=None) -> dict:
    seeds = seeds if seeds is not None else cfg["train"]["seeds"]
    with stage_run(f"train_{exp}", cfg) as rec:
        rec.inputs(cfg.processed("dataset.parquet"))
        results = [train_one(cfg, exp, s, epochs, log=rec.info) for s in seeds]
        out = cfg.report(f"train/{exp}.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        light = [{k: v for k, v in r.items() if k != "history"} for r in results]
        out.write_text(json.dumps({"exp": exp, "runs": light}, indent=2), encoding="utf-8")
        rec.outputs(out, *(cfg.path("models") / exp / f"seed{s}.pt" for s in seeds))
        rec.stats(seeds=len(seeds), best_val_auc=[round(r["best_val_auc"], 4) for r in results])
    return {"exp": exp, "runs": results}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--config", default="configs/params.yaml")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    a = ap.parse_args(argv)
    run(load_config(a.config), a.exp, a.epochs, a.seeds)


if __name__ == "__main__":
    main()
