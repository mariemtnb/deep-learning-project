"""Étapes `image_cache` et `finetune` : affinage de l'encodeur DenseNet-121 (Tâche 5).

    python -m src.finetune cache               # images 224x224 en uint8 -> data/cache
    python -m src.finetune train --seed 0      # affinage + extraction des vecteurs

La Tâche 4 concluait que l'encodeur figé était le facteur limitant. Ici on affine tout
le DenseNet sur les 14 pathologies (image seule), on garde l'époque de meilleure AUC de
VALIDATION, puis on extrait pour chaque image le vecteur moyenné (1024) : les modules de
fusion s'entraînent ensuite sur ces vecteurs, exactement comme en Tâche 4.

Le cache évite de décoder 45 Go de PNG à chaque époque. Il contient le résultat de
load_image() avant division par 255, donc les mêmes pixels qu'à l'inférence.
"""
from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src import mlops
from src.common.config import Config, load_config
from src.common.io import read_table
from src.common.tracking import stage_run
from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD, load_image
from src.models.encoders.image import DenseNetEncoder
from src.train import get_device, macro_metrics, pos_weight, set_seed


# --------------------------------------------------------------------------- #
# Cache d'images
# --------------------------------------------------------------------------- #
class _Raw(Dataset):
    def __init__(self, df, root, size):
        self.paths = [root / f / "images" / i
                      for f, i in zip(df["image_folder"], df["image"], strict=True)]
        self.size = size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return (load_image(self.paths[i], self.size)[0] * 255).round().to(torch.uint8)


def cache_path(cfg: Config):
    return cfg.path("image_cache") / f"images_{cfg['features']['image_size']}.npy"


def build_cache(cfg: Config) -> None:
    with stage_run("image_cache", cfg) as rec:
        src = cfg.processed("dataset.parquet")
        rec.inputs(src)
        df = read_table(src)
        size = cfg["features"]["image_size"]
        dst = cache_path(cfg)
        dst.parent.mkdir(parents=True, exist_ok=True)
        out = np.lib.format.open_memmap(dst, mode="w+", dtype=np.uint8,
                                        shape=(len(df), size, size))
        workers = cfg["finetune"]["cache_workers"]
        k, t0 = 0, time.perf_counter()
        for x in DataLoader(_Raw(df, cfg.path("nih_images"), size), batch_size=256,
                            num_workers=workers):
            out[k:k + len(x)] = x.numpy()
            k += len(x)
            if k % 12800 == 0:
                rec.info(f"{k}/{len(df)} ({k / (time.perf_counter() - t0):.0f} img/s)")
        out.flush()
        rec.stats(images=len(df), size=size)


# --------------------------------------------------------------------------- #
# Opérations image par lot, sur le GPU
# --------------------------------------------------------------------------- #
def to_input(u8: torch.Tensor) -> torch.Tensor:
    """(B, H, W) uint8 -> (B, 3, H, W) normalisé, identique à normalize_image(load_image())."""
    x = u8.float().div_(255).unsqueeze(1).expand(-1, 3, -1, -1)
    return (x - IMAGENET_MEAN.to(x.device)) / IMAGENET_STD.to(x.device)


def augment_batch(u8: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Mêmes amplitudes que augment_image (±7°, ±5 %, 0,95-1,05, ±10 %), par lot."""
    b, dev = len(u8), u8.device

    def u(lo, hi):
        return torch.empty(b, device=dev).uniform_(lo, hi, generator=gen)
    a, s = torch.deg2rad(u(-7, 7)), 1 / u(0.95, 1.05)
    cos, sin = torch.cos(a) * s, torch.sin(a) * s
    theta = torch.stack([torch.stack([cos, -sin, u(-0.1, 0.1)], 1),
                         torch.stack([sin, cos, u(-0.1, 0.1)], 1)], 1)
    x = u8.float().div_(255).unsqueeze(1)
    grid = nn.functional.affine_grid(theta, x.shape, align_corners=False)
    x = nn.functional.grid_sample(x, grid, align_corners=False)
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - m) * u(0.9, 1.1).view(-1, 1, 1, 1) + m + u(-0.1, 0.1).view(-1, 1, 1, 1)
    x = x.clamp(0, 1).expand(-1, 3, -1, -1)
    return (x - IMAGENET_MEAN.to(dev)) / IMAGENET_STD.to(dev)


class ImageClassifier(nn.Module):
    def __init__(self, n_classes: int, pretrained: bool):
        super().__init__()
        self.enc = DenseNetEncoder(pretrained=pretrained, freeze=False)
        self.head = nn.Linear(self.enc.out_dim, n_classes)

    def forward(self, x):
        return self.head(self.enc(x).mean(dim=2))


def batches(imgs, rows, bs, device):
    for i in range(0, len(rows), bs):
        r = rows[i:i + bs]
        o = np.argsort(r)                       # lecture séquentielle du fichier mappé
        x = torch.from_numpy(imgs[r[o]]).to(device, non_blocking=True)
        yield r[o], x


@torch.inference_mode()
def encode_rows(enc, imgs, rows, device, bs=256, gen=None) -> np.ndarray:
    out = np.zeros((len(imgs), enc.out_dim), dtype=np.float16)
    for r, x in batches(imgs, rows, bs, device):
        x = augment_batch(x, gen) if gen is not None else to_input(x)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            f = enc(x).mean(dim=2)
        out[r] = f.float().cpu().numpy()
    return out


# --------------------------------------------------------------------------- #
# Affinage
# --------------------------------------------------------------------------- #
def finetune(cfg: Config, seed: int) -> None:
    f, path = cfg["finetune"], cfg["preprocess"]["pathologies"]
    with stage_run(f"finetune_s{seed}", cfg) as rec:
        set_seed(seed, deterministic=False)
        torch.backends.cudnn.benchmark = True
        device = get_device(cfg["train"]["device"])
        amp = device.type == "cuda"
        df = read_table(cfg.processed("dataset.parquet"))
        imgs = np.load(cache_path(cfg), mmap_mode="r")
        y = df[[f"lbl_{p}" for p in path]].to_numpy(np.float32)
        split = df["split"].to_numpy()
        tr, va = np.flatnonzero(split == "train"), np.flatnonzero(split == "val")

        # Pas de channels_last : avec cette version de PyTorch, 71 img/s au lieu de 536.
        model = ImageClassifier(len(path), cfg["features"]["pretrained"]).to(device)
        opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": f["lr_encoder"]},
                                 {"params": model.head.parameters(), "lr": f["lr_head"]}],
                                weight_decay=f["weight_decay"])
        bs = f["batch_size"]
        total = f["epochs"] * math.ceil(len(tr) / bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=[f["lr_encoder"], f["lr_head"]], total_steps=total, pct_start=0.15)
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        lossf = nn.BCEWithLogitsLoss(
            pos_weight=pos_weight(y[tr], cfg["train"]["pos_weight"]).to(device))
        gen = torch.Generator(device).manual_seed(seed)
        rng = np.random.default_rng(seed)

        mlflow = mlops.setup(cfg)
        history, best, state = [], -1.0, None
        with mlflow.start_run(run_name=f"finetune-s{seed}"):
            mlflow.set_tags({"model_type": "encodeur-affine", "task": "T5", "seed": seed,
                             "author": cfg["tracking"]["author"], **mlops.provenance(cfg)})
            mlflow.log_params(mlops.flatten({"finetune": f}))
            for ep in range(f["epochs"]):
                model.train()
                t0, tot = time.perf_counter(), 0.0
                for r, x in batches(imgs, rng.permutation(tr), bs, device):
                    x = augment_batch(x, gen)
                    t = torch.from_numpy(y[r]).to(device)
                    with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                        loss = lossf(model(x), t)
                    opt.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    sched.step()
                    tot += loss.detach() * len(r)
                tot = float(tot) / len(tr)
                if not math.isfinite(tot):
                    raise FloatingPointError("perte non finie")
                model.eval()
                p = np.zeros((len(imgs), len(path)), np.float32)
                with torch.inference_mode():
                    for r, x in batches(imgs, va, 256, device):
                        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
                            o = model(to_input(x))
                        p[r] = torch.sigmoid(o.float()).cpu().numpy()
                auc = macro_metrics(y[va], p[va])["auc_macro"]
                h = {"epoch": ep, "train_loss": tot, "val_auc": auc,
                     "epoch_time_s": time.perf_counter() - t0}
                history.append(h)
                mlflow.log_metrics({k: v for k, v in h.items() if k != "epoch"}, step=ep)
                rec.info(f"s{seed} ép {ep} perte {tot:.4f} AUC val {auc:.4f} "
                         f"({h['epoch_time_s']:.0f} s)")
                score = auc if math.isfinite(auc) else -tot
                if state is None or score > best:
                    best = score
                    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mlflow.log_metric("best_val_auc", best)

        model.load_state_dict(state)
        model.eval()
        mdir = cfg.path("models") / "encoder_ft"
        mdir.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": state, "history": history, "seed": seed,
                    "best_val_auc": best}, mdir / f"seed{seed}.pt")

        out = cfg.path("features_ft") / f"seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        clean = encode_rows(model.enc, imgs, np.arange(len(imgs)), device)
        aug = encode_rows(model.enc, imgs, tr, device, gen=gen)
        c = clean[tr].astype(np.float32)
        np.save(out / "image_clean.npy", clean)
        np.save(out / "image_aug.npy", aug)
        np.savez(out / "stats.npz", mean=c.mean(0), std=c.std(0))
        rep = cfg.report(f"t5/finetune_s{seed}.json")
        rep.parent.mkdir(parents=True, exist_ok=True)
        rep.write_text(json.dumps({"seed": seed, "best_val_auc": best, "history": history},
                                  indent=2), encoding="utf-8")
        rec.stats(best_val_auc=round(best, 4))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["cache", "train"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="configs/params.yaml")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    build_cache(cfg) if a.action == "cache" else finetune(cfg, a.seed)


if __name__ == "__main__":
    main()
