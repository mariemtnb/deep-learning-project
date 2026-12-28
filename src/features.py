"""Étape `features` : calcule et met en cache les représentations image (encodeur figé).

Entrée  : data/processed/dataset.parquet + images
Sorties : data/features/image_clean.npy   (N, 1024) float16, ordre de dataset.parquet
          data/features/image_aug.npy     (N, 1024) float16, une vue augmentée (train
                                          seulement, zéros ailleurs)
          data/features/stats.npz         moyenne / écart-type sur le train (vues propres)
          data/features/manifest.json     encodeur, taille, empreinte de l'ordre des lignes

    python -m src.features [--config configs/params.yaml]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.common.config import load_config
from src.common.io import read_table
from src.common.tracking import stage_run
from src.data.transforms import augment_image, load_image, normalize_image
from src.models.encoders.image import DenseNetEncoder


class _Images(Dataset):
    def __init__(self, df, root, size, augment, seed):
        self.df, self.root, self.size = df.reset_index(drop=True), root, size
        self.augment, self.seed = augment, seed

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        x = load_image(self.root / r.image_folder / "images" / r.image, self.size)
        if self.augment:
            x = augment_image(x, torch.Generator().manual_seed(self.seed * 1_000_003 + i))
        return normalize_image(x)


@torch.no_grad()
def encode(df, root, fcfg, device, augment: bool, seed: int, log=print) -> np.ndarray:
    enc = DenseNetEncoder(pretrained=fcfg["pretrained"], freeze=True).to(device).eval()
    loader = DataLoader(_Images(df, root, fcfg["image_size"], augment, seed),
                        batch_size=fcfg["batch_size"], num_workers=fcfg["num_workers"],
                        pin_memory=device.type == "cuda",
                        persistent_workers=fcfg["num_workers"] > 0)
    out = np.zeros((len(df), enc.out_dim), dtype=np.float16)
    k, t0 = 0, time.perf_counter()
    for b, x in enumerate(loader):
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            f = enc(x.to(device, non_blocking=True)).mean(dim=2)
        out[k:k + len(f)] = f.float().cpu().numpy().astype(np.float16)
        k += len(f)
        if b % 100 == 0:
            log(f"{k}/{len(df)} images ({k / (time.perf_counter() - t0):.0f} img/s)")
    return out


def run(cfg) -> None:
    fcfg = cfg["features"]
    seed = cfg["seed"]
    src = cfg.processed("dataset.parquet")
    out_dir = cfg.path("features")
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    with stage_run("features", cfg) as rec:
        rec.inputs(src)
        df = read_table(src)
        root = cfg.path("nih_images")
        rec.info(f"encodage de {len(df)} images sur {device}")
        clean = encode(df, root, fcfg, device, augment=False, seed=seed, log=rec.info)

        aug = np.zeros_like(clean)
        train_rows = np.flatnonzero(df["split"].to_numpy() == "train")
        if fcfg["augmented_views"] > 0:
            aug[train_rows] = encode(df.iloc[train_rows], root, fcfg, device, augment=True,
                                     seed=seed, log=rec.info)

        tr = clean[train_rows].astype(np.float32)
        np.save(out_dir / "image_clean.npy", clean)
        np.save(out_dir / "image_aug.npy", aug)
        np.savez(out_dir / "stats.npz", mean=tr.mean(0), std=tr.std(0))
        order = hashlib.md5("\n".join(df["image"]).encode()).hexdigest()
        (out_dir / "manifest.json").write_text(json.dumps({
            "encoder": fcfg["encoder"], "pretrained": fcfg["pretrained"],
            "image_size": fcfg["image_size"], "dim": int(clean.shape[1]),
            "n_rows": int(len(df)), "n_train_augmented": int(len(train_rows)),
            "row_order_md5": order, "device": str(device),
        }, indent=2), encoding="utf-8")
        rec.outputs(*(out_dir / f for f in ["image_clean.npy", "image_aug.npy", "stats.npz",
                                            "manifest.json"]))
        rec.stats(rows=len(df), dim=int(clean.shape[1]), augmented=len(train_rows),
                  nonfinite=int((~np.isfinite(clean.astype(np.float32))).sum()))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/params.yaml")
    run(load_config(ap.parse_args(argv).config))


if __name__ == "__main__":
    main()
