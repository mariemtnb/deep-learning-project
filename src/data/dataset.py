"""Dataset multimodal lu directement depuis les sorties du pipeline.

- La table vient de data/processed/dataset.parquet et l'ensemble (train/val/test) de sa
  colonne `split` : aucun nouveau découpage ici.
- La modalité image a deux sources possibles :
    * "pixels" : lecture du PNG + augmentations (entraînement de bout en bout, CI) ;
    * "cached" : vecteur DenseNet-121 précalculé par l'étape `features` (encodeur figé).
      En entraînement, chaque échantillon prend au hasard la vue propre ou la vue
      augmentée mise en cache.
- Chaque échantillon renvoie {"inputs", "mask", "y", "index"} ; une modalité absente vaut
  None et son masque False.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .transforms import (
    augment_image,
    augment_tabular,
    encode_tabular_frame,
    load_image,
    normalize_image,
)

MODALITIES = ("image", "tabular")


def label_columns(pathologies: list[str]) -> list[str]:
    return [f"lbl_{p}" for p in pathologies]


class MultimodalDataset(Dataset):
    def __init__(self, table: pd.DataFrame, split: str, pathologies: list[str], *,
                 modalities=MODALITIES, image_source: str = "cached",
                 image_root: Path | None = None, features: dict | None = None,
                 image_size: int = 224, train: bool = False, augment: bool = True,
                 seed: int = 0):
        rows = np.flatnonzero(table["split"].to_numpy() == split)
        self.rows = rows                                  # indices dans dataset.parquet
        self.df = table.iloc[rows].reset_index(drop=True)
        self.modalities = tuple(modalities)
        self.source = image_source
        self.root = Path(image_root) if image_root else None
        self.features = features
        self.size = image_size
        self.train, self.augment = train, augment and train
        self.seed = seed
        self.epoch = 0
        self.y = self.df[label_columns(pathologies)].to_numpy(np.float32)
        self.tab = encode_tabular_frame(self.df)
        self.has_tab = self.df["has_tabular"].to_numpy(bool)
        self.has_img = self.df["has_image"].to_numpy(bool)
        if image_source == "cached" and "image" in self.modalities:
            assert features is not None, "features requis en mode cached"

    def __len__(self) -> int:
        return len(self.df)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def _gen(self, i: int) -> torch.Generator:
        # Augmentation déterministe : dépend de la graine, de l'époque et de l'échantillon.
        return torch.Generator().manual_seed(self.seed * 1_000_003 + self.epoch * 100_003 + i)

    # ---- un échantillon -------------------------------------------------------
    def _image(self, i: int, gen) -> torch.Tensor | None:
        if not self.has_img[i]:
            return None
        if self.source == "cached":
            r = self.rows[i]
            use_aug = self.augment and bool(torch.rand(1, generator=gen) < 0.5)
            arr = self.features["aug" if use_aug else "clean"][r]
            return torch.from_numpy(np.asarray(arr, dtype=np.float32))
        row = self.df.iloc[i]
        x = load_image(self.root / row.image_folder / "images" / row.image, self.size)
        if self.augment:
            x = augment_image(x, gen)
        return normalize_image(x)

    def __getitem__(self, i: int) -> dict:
        gen = self._gen(i)
        inputs, mask = {}, {}
        if "image" in self.modalities:
            inputs["image"] = self._image(i, gen)
            mask["image"] = inputs["image"] is not None
        if "tabular" in self.modalities:
            t = torch.from_numpy(self.tab[i]) if self.has_tab[i] else None
            if t is not None and self.augment:
                t = augment_tabular(t, gen)
            inputs["tabular"], mask["tabular"] = t, t is not None
        return {"inputs": inputs, "mask": mask, "y": torch.from_numpy(self.y[i]), "index": i}

    # ---- un batch entier (chemin rapide en mode cached) -----------------------
    def __getitems__(self, idx: list[int]):
        if self.source != "cached":
            return [self[i] for i in idx]
        idx = np.asarray(idx)
        gen = self._gen(int(idx[0]))
        out = {"inputs": {}, "mask": {}, "y": torch.from_numpy(self.y[idx]),
               "index": torch.from_numpy(idx)}
        if "image" in self.modalities:
            r = self.rows[idx]
            feats = np.asarray(self.features["clean"][r], dtype=np.float32)
            if self.augment:
                pick = (torch.rand(len(idx), generator=gen) < 0.5).numpy()
                if pick.any():
                    feats[pick] = np.asarray(self.features["aug"][r[pick]], dtype=np.float32)
            m = self.has_img[idx]
            feats[~m] = 0.0
            out["inputs"]["image"] = torch.from_numpy(feats)
            out["mask"]["image"] = torch.from_numpy(m)
        if "tabular" in self.modalities:
            t = torch.from_numpy(self.tab[idx].copy())
            if self.augment:
                t = augment_tabular(t, gen)
            m = self.has_tab[idx]
            t[~torch.from_numpy(m)] = 0.0
            out["inputs"]["tabular"] = t
            out["mask"]["tabular"] = torch.from_numpy(m)
        return out


def _pad_stack(tensors: list[torch.Tensor]) -> torch.Tensor:
    """Empile des tenseurs de tailles éventuellement différentes en complétant par des 0."""
    shape = [max(s) for s in zip(*(t.shape for t in tensors), strict=True)]
    out = tensors[0].new_zeros((len(tensors), *shape))
    for k, t in enumerate(tensors):
        out[(k, *(slice(0, s) for s in t.shape))] = t
    return out


def multimodal_collate(batch):
    """Empile par modalité ; une modalité absente devient un tenseur nul + masque False.

    Les modalités de taille variable (séquences, signaux) sont complétées par des zéros
    jusqu'à la plus grande taille du batch. Chez nous les images ont toutes la même
    taille après redimensionnement, mais la fonction reste générale.
    """
    if isinstance(batch, dict):          # déjà assemblé par __getitems__
        return batch
    out = {"inputs": {}, "mask": {}, "y": torch.stack([b["y"] for b in batch]),
           "index": torch.tensor([b["index"] for b in batch])}
    for m in batch[0]["inputs"]:
        present = [b["inputs"][m] for b in batch if b["inputs"][m] is not None]
        mask = torch.tensor([b["mask"][m] for b in batch])
        if not present:
            out["inputs"][m], out["mask"][m] = None, mask
            continue
        ref = present[0]
        items = [b["inputs"][m] if b["inputs"][m] is not None else torch.zeros_like(ref)
                 for b in batch]
        out["inputs"][m] = _pad_stack(items)
        out["mask"][m] = mask
    return out


def load_features(feat_dir: Path, mmap: bool = True) -> dict:
    mode = "r" if mmap else None
    return {
        "clean": np.load(feat_dir / "image_clean.npy", mmap_mode=mode),
        "aug": np.load(feat_dir / "image_aug.npy", mmap_mode=mode),
        "stats": dict(np.load(feat_dir / "stats.npz")),
    }
