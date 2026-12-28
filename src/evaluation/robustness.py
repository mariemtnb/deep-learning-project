"""Étape `robustness` : performance en conditions dégradées (Partie D).

  1. modalités manquantes (0 à 100 %), comparées aux modèles unimodaux ;
  2. corruptions d'image (flou, bruit, occlusion, assombrissement, JPEG) et cliniques
     (âge bruité, sexe / vue inversés, âge aberrant), 4 intensités ;
  3. paires incohérentes : clinique d'un autre patient ;
  4. décalage de distribution : radiographies pédiatriques d'un autre hôpital (Kermany).

Sorties : reports/t5/robustness.json, reports/plots/t5/robust_*.png
"""
from __future__ import annotations

import argparse
import io
from concurrent.futures import ThreadPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from torchvision.transforms.v2 import functional as TF  # noqa: E402

from src.common.config import load_config  # noqa: E402
from src.common.tracking import stage_run  # noqa: E402
from src.data.transforms import load_image  # noqa: E402
from src.evaluation import common as c  # noqa: E402
from src.finetune import cache_path, to_input  # noqa: E402
from src.heads import load_data, macro_auc  # noqa: E402
from src.preprocessing.model_input import AGE_MEAN, AGE_STD  # noqa: E402
from src.train import get_device  # noqa: E402

LEVELS = {"flou": [1, 2, 3, 5], "bruit": [0.03, 0.06, 0.12, 0.2],
          "occlusion": [0.1, 0.2, 0.35, 0.5], "assombrissement": [0.8, 0.6, 0.4, 0.25],
          "jpeg": [50, 25, 12, 5]}
LABEL = {"flou": "Flou gaussien (σ, px)", "bruit": "Bruit gaussien (σ)",
         "occlusion": "Occlusion (part de l'image)", "assombrissement": "Luminosité (facteur)",
         "jpeg": "Compression JPEG (qualité)"}


def corrupt(u8: torch.Tensor, kind: str, level: float, gen) -> torch.Tensor:
    """(B, H, W) uint8 -> même format, dégradé."""
    if kind == "jpeg":
        def one(a):
            buf = io.BytesIO()
            Image.fromarray(a).save(buf, "JPEG", quality=int(level))
            return np.asarray(Image.open(buf))
        with ThreadPoolExecutor(8) as ex:
            return torch.from_numpy(np.stack(list(ex.map(one, u8.cpu().numpy())))).to(u8.device)
    x = u8.float()[:, None]
    if kind == "flou":
        x = TF.gaussian_blur(x, [2 * int(3 * level) + 1] * 2, [float(level)] * 2)
    elif kind == "bruit":
        x = x + 255 * level * torch.randn(x.shape, device=x.device, generator=gen)
    elif kind == "assombrissement":
        x = x * level
    elif kind == "occlusion":
        b, _, h, w = x.shape
        s = int(round(h * level ** 0.5))
        top = torch.randint(0, h - s + 1, (b, 1, 1), device=x.device, generator=gen)
        left = torch.randint(0, w - s + 1, (b, 1, 1), device=x.device, generator=gen)
        r = torch.arange(h, device=x.device)
        m = ((r[None, :, None] >= top) & (r[None, :, None] < top + s)
             & (r[None, None, :] >= left) & (r[None, None, :] < left + s))
        x = torch.where(m[:, None], torch.zeros_like(x), x)
    return x[:, 0].clamp(0, 255).round().to(torch.uint8)


@torch.inference_mode()
def encode(enc, imgs, rows, device, fn=None, bs=256) -> torch.Tensor:
    out = []
    for i in range(0, len(rows), bs):
        x = torch.from_numpy(imgs[rows[i:i + bs]]).to(device)
        if fn:
            x = fn(x)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            f = enc(to_input(x)).mean(2)
        out.append(f.float())
    return torch.cat(out)


def tab_corrupt(t: torch.Tensor, kind: str, rate: float, gen) -> torch.Tensor:
    t = t.clone()
    hit = torch.rand(len(t), device=t.device, generator=gen) < rate
    if kind == "age_bruite":                 # σ = 40 ans x intensité
        t[:, 0] += torch.randn(len(t), device=t.device, generator=gen) * 40 * rate / AGE_STD
    elif kind == "sexe_inverse":
        t[hit, 1] = 1 - t[hit, 1]
    elif kind == "vue_inversee":
        t[hit, 2] = 1 - t[hit, 2]
    elif kind == "age_aberrant":             # faute de saisie : 45 -> 450
        t[hit, 0] = ((t[hit, 0] * AGE_STD + AGE_MEAN) * 10 - AGE_MEAN) / AGE_STD
    return t


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/params.yaml")
    cfg = load_config(ap.parse_args(argv).config)
    ev, path = cfg["evaluation"], cfg["preprocess"]["pathologies"]
    with stage_run("robustness", cfg) as rec:
        device = get_device(cfg["train"]["device"])
        fams, seeds = ["late", "concat", "film_gate"], ev["seeds"]
        res = {"missing": {}, "image": {}, "tabular": {}, "mismatch": {}, "shift": {}}

        # --- 1, 2 (clinique), 3 : toutes les graines, vecteurs en cache
        acc: dict = {}

        def add(*key_val):
            *k, v = key_val
            acc.setdefault(tuple(k), []).append(v)
        for s in seeds:
            for f in [*fams, "image_only", "tabular_only"]:
                model, ck = c.load_t5(cfg, f, s, device)
                data, _ = load_data(cfg, ck["encoder"], s, device, splits=("test",))
                d = data["test"]
                y, n = d.y_np, len(d.y)
                g = torch.Generator(device).manual_seed(s)
                if f in ("image_only", "tabular_only"):
                    add("base", f, macro_auc(y, c.logits(model, d.img, d.tab)))
                    for m, rel in (("image", "image_only"), ("tabular", "tabular_only")):
                        if f == rel:         # le modèle unimodal perd aussi sa seule entrée
                            for r in ev["missing_rates"]:
                                mk = (torch.rand(n, device=device, generator=g) >= r).float()
                                add("missing", m, f, r, macro_auc(y, c.logits(
                                    model, d.img, d.tab, mk, mk)))
                    continue
                for m in ("image", "tabular"):
                    for r in ev["missing_rates"]:
                        mk = (torch.rand(n, device=device, generator=g) >= r).float()
                        z = c.logits(model, d.img, d.tab, mk if m == "image" else None,
                                     mk if m == "tabular" else None)
                        add("missing", m, f, r, macro_auc(y, z))
                for kind in ("age_bruite", "sexe_inverse", "vue_inversee", "age_aberrant"):
                    for r in (0.0, 0.25, 0.5, 1.0):
                        z = c.logits(model, d.img, tab_corrupt(d.tab, kind, r, g))
                        add("tabular", kind, f, r, macro_auc(y, z))
                # paires incohérentes
                z0 = c.logits(model, d.img, d.tab)
                zi = c.logits(model, d.img, d.tab, None, 0.0)
                for _ in range(ev["shuffle_repeats"]):
                    pm = torch.randperm(n, device=device, generator=g)
                    zz = c.logits(model, d.img, d.tab[pm])
                    zt = c.logits(model, d.img, d.tab[pm], 0.0, None)
                    add("mismatch", f, "auc_image_labels", macro_auc(y, zz))
                    add("mismatch", f, "auc_clinic_labels", macro_auc(y[pm.cpu().numpy()], zz))

                    def rho(a, b):
                        return float(np.mean([np.corrcoef(a[:, k], b[:, k])[0, 1]
                                              for k in range(a.shape[1])]))
                    add("mismatch", f, "corr_with_image_only_view", rho(zz, zi))
                    add("mismatch", f, "corr_with_clinic_only_view", rho(zz, zt))
                    add("mismatch", f, "mean_abs_change",
                        float(np.abs(c.sigmoid(zz) - c.sigmoid(z0)).mean()))
                add("mismatch", f, "auc_coherent", macro_auc(y, z0))

        def ms(v):
            return {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.}
        for k, v in acc.items():
            node = res
            for q in k[:-1]:
                node = node.setdefault(q, {})
            node[str(k[-1])] = ms(v)

        # --- 2 (image) : encodeur de la première graine, tout le test
        s0 = seeds[0]
        imgs = np.load(cache_path(cfg), mmap_mode="r")
        models = {f: c.load_t5(cfg, f, s0, device) for f in ["image_only", *fams]}
        encs = {ck["encoder"] for _, ck in models.values()}
        for enc_name in encs:
            enc = c.load_encoder(cfg, enc_name, s0, device)
            data, _ = load_data(cfg, enc_name, s0, device, splits=("test",))
            d = data["test"]
            here = {f: m for f, (m, ck) in models.items() if ck["encoder"] == enc_name}
            for kind, lv in LEVELS.items():
                for f, m in here.items():
                    res["image"].setdefault(kind, {}).setdefault(f, {})["0"] = \
                        macro_auc(d.y_np, c.logits(m, d.img, d.tab))
                for level in lv:
                    g = torch.Generator(device).manual_seed(0)
                    x = encode(enc, imgs, d.rows, device,
                               lambda u, k=kind, q=level, g=g: corrupt(u, k, q, g))
                    for f, m in here.items():
                        res["image"][kind][f][str(level)] = macro_auc(
                            d.y_np, c.logits(m, x, d.tab))
                rec.info(f"{kind} : { {f: list(np.round(list(res['image'][kind][f].values()), 3)) for f in here} }")

            # --- 4 : jeu pédiatrique (pas de clinique : jeton « absent »)
            ped = cfg.path("pneumonia_images") / "test"
            files = [(p, int(p.parent.name == "PNEUMONIA")) for p in sorted(ped.glob("*/*.jpeg"))]
            if len({t for _, t in files}) == 2:
                size = cfg["features"]["image_size"]
                with ThreadPoolExecutor(8) as ex:
                    arr = np.stack(list(ex.map(
                        lambda q, size=size: (load_image(q[0], size)[0].numpy() * 255).round()
                        .astype(np.uint8), files)))
                t = np.array([q[1] for q in files])
                x = encode(enc, arr, np.arange(len(arr)), device)
                tab = torch.zeros(len(x), 4, device=device)
                for f, m in here.items():
                    p = c.sigmoid(c.logits(m, x, tab, 1.0, 0.0))
                    res["shift"][f] = {
                        "n": len(t), "auc_pneumonia": float(roc_auc_score(t, p[:, path.index("Pneumonia")])),
                        "auc_consolidation": float(roc_auc_score(t, p[:, path.index("Consolidation")])),
                        "auc_infiltration": float(roc_auc_score(t, p[:, path.index("Infiltration")]))}
        out = c.write(cfg, "robustness", res)
        plots(cfg, res)
        rec.outputs(out)
        rec.stats(corruptions=len(LEVELS), familles=len(fams))


COL = {"image_only": c.GREY, "tabular_only": "#c08a3e", "late": c.GREEN, "concat": c.BLUE,
       "film_gate": c.ORANGE}


def plots(cfg, res) -> None:
    out = cfg.report("plots/t5")
    out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True)
    for a, m, t in ((ax[0], "image", "image absente"), (ax[1], "tabular", "clinique absente")):
        for f, d in res["missing"][m].items():
            a.errorbar([100 * float(k) for k in d], [v["mean"] for v in d.values()],
                       yerr=[v["std"] for v in d.values()], fmt="o-", ms=3.5, lw=1.3,
                       color=COL[f], label=c.NAMES[f])
        other = "tabular_only" if m == "image" else "image_only"
        a.axhline(np.mean(res["base"][other]["mean"]) if "mean" in res["base"][other]
                  else 0, color=COL[other], ls="--", lw=1, label=f"{c.NAMES[other]} (complet)")
        a.set_xlabel(f"% d'exemples avec {t}")
        a.grid(alpha=.25)
        a.legend(fontsize=7, frameon=False)
    ax[0].set_ylabel("AUC macro (test)")
    fig.tight_layout()
    fig.savefig(out / "robust_missing.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 5, figsize=(12.5, 2.8), sharey=True)
    for a, (kind, d) in zip(ax, res["image"].items(), strict=True):
        for f, v in d.items():
            a.plot(range(len(v)), list(v.values()), "o-", ms=3, lw=1.2, color=COL[f],
                   label=c.NAMES[f])
        a.set_xticks(range(len(v)), ["0", *map(str, LEVELS[kind])], fontsize=7)
        a.set_xlabel(LABEL[kind], fontsize=8)
        a.grid(alpha=.25)
    ax[0].set_ylabel("AUC macro (test)", fontsize=8)
    ax[0].legend(fontsize=6.5, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "robust_image.png", dpi=150)
    plt.close(fig)

    names = {"age_bruite": "Âge bruité (σ = 40 ans × x)", "sexe_inverse": "Sexe inversé (part)",
             "vue_inversee": "Vue inversée (part)", "age_aberrant": "Âge × 10 (part)"}
    fig, ax = plt.subplots(1, 4, figsize=(11, 2.7), sharey=True)
    for a, (kind, d) in zip(ax, res["tabular"].items(), strict=True):
        for f, v in d.items():
            a.plot([float(k) for k in v], [q["mean"] for q in v.values()], "o-", ms=3, lw=1.2,
                   color=COL[f], label=c.NAMES[f])
        a.set_xlabel(names[kind], fontsize=8)
        a.grid(alpha=.25)
    ax[0].set_ylabel("AUC macro (test)", fontsize=8)
    ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "robust_tabular.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
