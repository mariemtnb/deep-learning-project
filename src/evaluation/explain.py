"""Étape `explain` : contribution des modalités et explications internes (Partie E).

  E.1  Shapley exact à deux modalités, par classe ; projection EMAP (interactions).
  E.2  Image : Grad-CAM, Integrated Gradients, occlusion. Clinique : Shapley exact sur les
       4 variables (16 sous-ensembles) et importance par permutation.
  E.3  Fidélité (suppression / insertion contre un ordre aléatoire), randomisation des
       poids, et localisation : le maximum de la carte tombe-t-il dans la boîte du
       radiologue (984 boîtes NIH) ?

Sorties : reports/t5/explain.json, reports/plots/t5/{modality_shapley,tabular_shap,
          fidelity,sanity,gallery}.png
"""
from __future__ import annotations

import argparse
import copy
from itertools import combinations
from math import factorial

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from src.common.config import load_config  # noqa: E402
from src.common.tracking import stage_run  # noqa: E402
from src.evaluation import common as c  # noqa: E402
from src.finetune import cache_path  # noqa: E402
from src.heads import fast_auc, load_data, macro_auc, table  # noqa: E402
from src.models.full import FullModel  # noqa: E402
from src.train import get_device  # noqa: E402

GRID = 14                                  # la carte est comparée sur 14 x 14 blocs de 16 px
TAB = ["âge", "sexe", "vue AP", "suivi"]


# --------------------------------------------------------------------------- #
# Cartes image : toutes renvoient (B, 14, 14), plus grand = plus important
# --------------------------------------------------------------------------- #
def pool(m):
    return F.adaptive_avg_pool2d(m[:, None], GRID)[:, 0]


def grad_cam(model, x, tab, k):
    with torch.enable_grad():
        f = model.feature_map(x).detach().requires_grad_(True)
        z = model.from_map(f, tab).gather(1, k[:, None]).sum()
        g, = torch.autograd.grad(z, f)
    cam = torch.relu((g.mean((2, 3), keepdim=True) * f).sum(1)).detach()
    return F.interpolate(cam[:, None], size=(GRID, GRID), mode="bilinear")[:, 0]


def integrated_gradients(model, x, tab, k, steps: int = 16):
    tot = torch.zeros_like(x)
    for a in (torch.arange(steps) + 0.5) / steps:
        with torch.enable_grad():
            xi = (x * float(a)).requires_grad_(True)
            z = model(xi, tab).gather(1, k[:, None]).sum()
            tot += torch.autograd.grad(z, xi)[0]
    return pool((x * tot / steps).abs()[:, 0])


@torch.no_grad()
def occlusion(model, x, tab, k, win: int = 2):
    """Baisse du logit quand une fenêtre de 32 px est remplacée par la moyenne de l'image."""
    base = model(x, tab).gather(1, k[:, None])[:, 0]
    out = torch.zeros(len(x), GRID, GRID, device=x.device)
    cnt = torch.zeros(GRID, GRID, device=x.device)
    s, mean = x.shape[-1] // GRID, x.mean((2, 3), keepdim=True)
    for i in range(0, GRID, win):
        for j in range(0, GRID, win):
            y = x.clone()
            y[:, :, i * s:(i + win) * s, j * s:(j + win) * s] = mean
            d = base - model(y, tab).gather(1, k[:, None])[:, 0]
            out[:, i:i + win, j:j + win] += d[:, None, None]
            cnt[i:i + win, j:j + win] += 1
    return out / cnt


METHODS = {"Grad-CAM": grad_cam, "Integrated Gradients": integrated_gradients,
           "Occlusion": occlusion}


@torch.no_grad()
def curves(model, x, tab, k, order, insert: bool, steps: int = 14) -> np.ndarray:
    """Probabilité de la classe quand on retire (ou remet) les blocs dans l'ordre donné."""
    b, n = len(x), GRID * GRID
    ref = x.mean((2, 3), keepdim=True).expand_as(x)
    rank = torch.empty_like(order).scatter_(1, order, torch.arange(n, device=x.device)
                                            .expand(b, n).contiguous())
    out = []
    for q in torch.linspace(0, n, steps + 1).round().int().tolist():
        keep = (rank < q) if insert else (rank >= q)
        m = F.interpolate(keep.view(b, 1, GRID, GRID).float(), size=x.shape[-2:], mode="nearest")
        p = torch.sigmoid(model(x * m + ref * (1 - m), tab).gather(1, k[:, None])[:, 0].float())
        out.append(p.cpu().numpy())
    return np.stack(out, 1)                                            # (B, steps + 1)


# --------------------------------------------------------------------------- #
# E.1 modalités
# --------------------------------------------------------------------------- #
def modality_shapley(y, z_it, z_i, z_t) -> dict:
    vi, vt, vit = fast_auc(y, z_i), fast_auc(y, z_t), fast_auc(y, z_it)
    pi = ((vi - .5) + (vit - vt)) / 2
    pt = ((vt - .5) + (vit - vi)) / 2
    return {"auc_full": vit, "auc_image": vi, "auc_clinic": vt, "phi_image": pi, "phi_clinic": pt}


def emap(head, img, tab, y, n: int, seed: int) -> dict:
    """EMAP (Hessel et Lee) : f̂(i,t) = moy_t' f(i,t') + moy_i' f(i',t) − moyenne globale."""
    g = np.random.default_rng(seed)
    r = np.sort(g.choice(len(y), min(n, len(y)), replace=False))
    im, tb, yy = img[r], tab[r], y[r]
    m = len(r)
    si = np.zeros((m, y.shape[1]))
    st, true = np.zeros_like(si), np.zeros_like(si)
    for a in range(m):
        z = c.logits(head, im[a:a + 1].expand(m, -1), tb)
        si[a], true[a] = z.mean(0), z[a]
        st += z
    proj = si + st / m - si.mean(0)
    return {"n": m, "auc_model": macro_auc(yy, true), "auc_emap": macro_auc(yy, proj),
            "interaction_share": float(np.mean(((true - proj) ** 2).mean(0) / true.var(0)))}


# --------------------------------------------------------------------------- #
# E.2 clinique
# --------------------------------------------------------------------------- #
def tabular_shapley(head, img, tab, n: int, seed: int, draws: int = 8) -> np.ndarray:
    """Shapley exact (logits) ; variable « absente » = valeur d'un autre patient."""
    g = torch.Generator(tab.device).manual_seed(seed)
    r = torch.randperm(len(tab), device=tab.device, generator=g)[:n]
    im, tb, d = img[r], tab[r], tab.shape[1]
    val = {}
    bg = [tab[torch.randint(0, len(tab), (len(r),), device=tab.device, generator=g)]
          for _ in range(draws)]
    for size in range(d + 1):
        for s in combinations(range(d), size):
            tot = 0
            for b in bg:
                x = b.clone()
                x[:, list(s)] = tb[:, list(s)]
                tot = tot + c.logits(head, im, x)
            val[s] = tot / draws
    phi = np.zeros((d, *val[()].shape))
    for j in range(d):
        for s, v in val.items():
            if j not in s:
                w = factorial(len(s)) * factorial(d - len(s) - 1) / factorial(d)
                phi[j] += w * (val[tuple(sorted((*s, j)))] - v)
    return phi                                                     # (4, n, classes)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/params.yaml")
    cfg = load_config(ap.parse_args(argv).config)
    ev, path = cfg["evaluation"], cfg["preprocess"]["pathologies"]
    seed = ev["seeds"][0]
    with stage_run("explain", cfg) as rec:
        device = get_device(cfg["train"]["device"])
        res: dict = {"modality": {}, "emap": {}}
        for f in ("late", "concat", "film_gate"):
            per = []
            for s in ev["seeds"]:
                head, ck = c.load_t5(cfg, f, s, device)
                d = load_data(cfg, ck["encoder"], s, device, splits=("test",))[0]["test"]
                per.append(modality_shapley(d.y_np, c.logits(head, d.img, d.tab),
                                            c.logits(head, d.img, d.tab, 1.0, 0.0),
                                            c.logits(head, d.img, d.tab, 0.0, 1.0)))
                if s == seed:
                    res["emap"][f] = emap(head, d.img, d.tab, d.y_np, 1500, seed)
            m = {k: np.mean([p[k] for p in per], 0) for k in per[0]}
            res["modality"][f] = {**{k: float(np.nanmean(v)) for k, v in m.items()},
                                  "per_class": {p: {"image": float(m["phi_image"][i]),
                                                    "clinic": float(m["phi_clinic"][i])}
                                                for i, p in enumerate(path)}}
            rec.info(f"{f} : { {k: round(v, 4) for k, v in res['modality'][f].items() if k != 'per_class'} } "
                     f"EMAP {res['emap'][f]}")

        fam = final_family(cfg)
        res["family"] = fam
        head, ck = c.load_t5(cfg, fam, seed, device)
        d = load_data(cfg, ck["encoder"], seed, device, splits=("test",))[0]["test"]
        phi = tabular_shapley(head, d.img, d.tab, 4000, seed)
        base = macro_auc(d.y_np, c.logits(head, d.img, d.tab))
        g = torch.Generator(device).manual_seed(seed)
        perm = {}
        for j, n in enumerate(TAB):
            drop = []
            for _ in range(ev["shuffle_repeats"]):
                t = d.tab.clone()
                t[:, j] = t[torch.randperm(len(t), device=device, generator=g), j]
                drop.append(base - macro_auc(d.y_np, c.logits(head, d.img, t)))
            perm[n] = float(np.mean(drop))
        res["tabular"] = {"mean_abs_shap": dict(zip(TAB, np.abs(phi).mean((1, 2)).tolist(),
                                                    strict=True)),
                          "per_class": {p: np.abs(phi[:, :, k]).mean(1).tolist()
                                        for k, p in enumerate(path)},
                          "permutation_auc_drop": perm}

        # Modèle complet pour les cartes
        enc = c.load_encoder(cfg, ck["encoder"], seed, device)
        full = FullModel(enc, head).to(device).eval()
        for p in full.parameters():
            p.requires_grad_(False)
        imgs = np.load(cache_path(cfg), mmap_mode="r")

        def batch(sel):
            x = torch.from_numpy(imgs[d.rows[sel]]).to(device).float()[:, None] / 255
            return x, d.tab[torch.as_tensor(sel, device=device)]
        prob = c.sigmoid(c.logits(head, d.img, d.tab))
        rng = np.random.default_rng(seed)

        # E.3 fidélité : images réellement positives, classe expliquée = une classe vraie
        pos = np.flatnonzero(d.y_np.sum(1) > 0)
        sel = np.sort(rng.choice(pos, min(ev["explain_images"], len(pos)), replace=False))
        cls = np.array([rng.choice(np.flatnonzero(d.y_np[i])) for i in sel])
        fid = {n: {"del": [], "ins": []} for n in [*METHODS, "Aléatoire"]}
        for i in range(0, len(sel), 32):
            x, t = batch(sel[i:i + 32])
            k = torch.as_tensor(cls[i:i + 32], device=device)
            for n in fid:
                m = METHODS[n](full, x, t, k) if n in METHODS else \
                    torch.rand(len(x), GRID, GRID, device=device, generator=g)
                o = m.flatten(1).argsort(1, descending=True)
                fid[n]["del"].append(curves(full, x, t, k, o, False))
                fid[n]["ins"].append(curves(full, x, t, k, o, True))
        fid = {n: {q: np.concatenate(v) for q, v in e.items()} for n, e in fid.items()}
        res["fidelity"] = {"n": len(sel)}
        for n, e in fid.items():
            r = {}
            for q in ("del", "ins"):
                a = e[q].mean(1)
                r[f"auc_{q}"] = float(a.mean())
                r[f"curve_{q}"] = e[q].mean(0).tolist()
                if n != "Aléatoire":
                    df = a - fid["Aléatoire"][q].mean(1)
                    bs = [df[rng.integers(0, len(df), len(df))].mean() for _ in range(1000)]
                    r[f"{q}_vs_random_ci95"] = c.ci(bs)
            res["fidelity"][n] = r
            rec.info(f"fidélité {n} : { {k: v for k, v in r.items() if 'curve' not in k} }")

        # E.3 randomisation des poids (de la tête vers l'entrée)
        x, t = batch(sel[:32])
        k = torch.as_tensor(cls[:32], device=device)
        ref = {n: fn(full, x, t, k).flatten(1).cpu().numpy() for n, fn in METHODS.items()}
        res["sanity"] = {n: {} for n in METHODS}
        rnd = copy.deepcopy(full)
        torch.manual_seed(seed)

        def reset(mod):
            for q in mod.modules():
                if hasattr(q, "reset_parameters"):
                    q.reset_parameters()
        for label, mod in (("tête", rnd.fus), ("+ dernier bloc", rnd.enc.features.denseblock4),
                           ("+ tout l'encodeur", rnd.enc)):
            reset(mod)
            rnd.eval()
            for n, fn in METHODS.items():
                m = fn(rnd, x, t, k).flatten(1).cpu().numpy()
                rho = [spearmanr(a, b).statistic for a, b in zip(ref[n], m, strict=True)
                       if np.ptp(a) > 0 and np.ptp(b) > 0]
                res["sanity"][n][label] = float(np.mean(rho)) if rho else 0.0

        res["localisation"] = localisation(cfg, full, d, imgs, path, device)
        rec.info(f"localisation : {res['localisation']}")
        gallery(cfg, full, d, imgs, prob, path, phi_one, device)
        out = c.write(cfg, "explain", res)
        plots(cfg, res, path)
        rec.outputs(out)
        rec.stats(family=fam, images=len(sel))


def final_family(cfg) -> str:
    """Fusion expliquée = meilleure fusion au sens de la validation."""
    import json
    p = json.loads(cfg.report("t5/protocol.json").read_text(encoding="utf-8"))["families"]
    return max(("late", "concat", "film_gate"), key=lambda f: np.mean(p[f]["val_auc"]))


def localisation(cfg, full, d, imgs, path, device) -> dict:
    src = cfg.path("raw_nih") / cfg["ingest"]["bbox_file"]
    if not src.exists():
        return {}
    b = pd.read_csv(src).iloc[:, :6]
    b.columns = ["image", "label", "x", "y", "w", "h"]
    b["label"] = b["label"].replace({"Infiltrate": "Infiltration"})
    where = {im: i for i, im in enumerate(table(cfg).iloc[d.rows]["image"])}
    b = b[b["image"].isin(where) & b["label"].isin(path)].reset_index(drop=True)
    if b.empty:
        return {}
    hit = {n: [] for n in METHODS}
    area = []
    size = 1024                                   # les boîtes NIH sont en pixels 1024 x 1024
    for i in range(0, len(b), 32):
        q = b.iloc[i:i + 32]
        sel = np.array([where[v] for v in q["image"]])
        x = torch.from_numpy(imgs[d.rows[sel]]).to(device).float()[:, None] / 255
        t = d.tab[torch.as_tensor(sel, device=device)]
        k = torch.as_tensor([path.index(v) for v in q["label"]], device=device)
        for n, fn in METHODS.items():
            m = fn(full, x, t, k)
            top = m.flatten(1).argmax(1).cpu().numpy()
            cy, cx = ((top // GRID + .5) / GRID * size), ((top % GRID + .5) / GRID * size)
            hit[n] += (((cx >= q.x) & (cx <= q.x + q.w)
                        & (cy >= q.y) & (cy <= q.y + q.h)).tolist())
        area += (q.w * q.h / size ** 2).tolist()
    return {"n_boxes": len(b), "hasard": float(np.mean(area)),
            **{n: float(np.mean(v)) for n, v in hit.items()},
            "par_classe": {lb: {n: float(np.mean(np.array(hit[n])[(b["label"] == lb).to_numpy()]))
                                for n in METHODS} for lb in sorted(b["label"].unique())}}


def phi_one(head, v, t, bg, k) -> tuple[np.ndarray, float, float]:
    """Pour UN exemple : Shapley des 4 variables cliniques et des 2 modalités (logit k)."""
    d, val = t.shape[1], {}
    for size in range(d + 1):
        for s in combinations(range(d), size):
            x = bg.clone()
            x[:, list(s)] = t[:, list(s)]
            val[s] = c.logits(head, v.expand(len(x), -1), x)[:, k].mean()
    phi = np.zeros(d)
    for j in range(d):
        for s, q in val.items():
            if j not in s:
                w = factorial(len(s)) * factorial(d - len(s) - 1) / factorial(d)
                phi[j] += w * (val[tuple(sorted((*s, j)))] - q)
    z = {(a, b): c.logits(head, v, t, float(a), float(b))[0, k] for a in (0, 1) for b in (0, 1)}
    pi = ((z[1, 0] - z[0, 0]) + (z[1, 1] - z[0, 1])) / 2
    pt = ((z[0, 1] - z[0, 0]) + (z[1, 1] - z[1, 0])) / 2
    return phi, float(pi), float(pt)


def gallery(cfg, full, d, imgs, prob, path, one, device) -> None:
    """3 vrais positifs et 3 erreurs : radio, Grad-CAM, contribution clinique et modalités."""
    names = [p for p in ("Cardiomegaly", "Effusion", "Pneumothorax") if d.y_np[:, path.index(p)].any()]
    rows, used = [], set()
    for ok in (True, False):
        for p in names:
            k = path.index(p)
            r = prob[:, k].argsort().argsort() / len(prob)
            # vrais positifs francs ; ensuite un faux négatif puis des faux positifs
            if ok:
                cand = np.flatnonzero(d.y_np[:, k] == 1)[np.argsort(-r[d.y_np[:, k] == 1])]
                tag = "vrai positif"
            elif p == names[0]:
                cand = np.flatnonzero(d.y_np[:, k] == 1)[np.argsort(r[d.y_np[:, k] == 1])]
                tag = "faux négatif"
            else:
                cand = np.flatnonzero(d.y_np[:, k] == 0)[np.argsort(-r[d.y_np[:, k] == 0])]
                tag = "faux positif"
            i = next((int(q) for q in cand[3:] if q not in used), int(cand[0]))
            used.add(i)
            rows.append((i, k, tag))
    df = table(cfg).iloc[d.rows].reset_index(drop=True)
    bg = d.tab[torch.randperm(len(d.tab), device=device)[:200]]
    fig, ax = plt.subplots(len(rows), 4, figsize=(9.5, 2.15 * len(rows)),
                           gridspec_kw={"width_ratios": [1, 1, 1.3, 1]}, squeeze=False)
    for a, (i, k, tag) in zip(ax, rows, strict=True):
        x = torch.from_numpy(imgs[d.rows[[i]]]).to(device).float()[:, None] / 255
        t, kk = d.tab[i:i + 1], torch.tensor([k], device=device)
        cam = grad_cam(full, x, t, kk)
        cam = F.interpolate(cam[:, None], size=x.shape[-2:], mode="bilinear")[0, 0].cpu().numpy()
        phi, pi, pt = one(full.fus, d.img[i:i + 1].float(), t, bg, k)
        r = df.iloc[i]
        im = x[0, 0].cpu().numpy()
        a[0].imshow(im, cmap="gray")
        a[0].set_title(f"{path[k]} : {tag}", fontsize=8)
        a[1].imshow(im, cmap="gray")
        a[1].imshow(cam / max(cam.max(), 1e-9), cmap="inferno", alpha=.45)
        a[1].set_title("Grad-CAM", fontsize=8)
        for q in a[:2]:
            q.axis("off")
        val = [f"âge {r.age_clean}", f"sexe {r.gender}", f"vue {r['view']}", f"suivi {r.followup}"]
        a[2].barh(val[::-1], phi[::-1], color=[c.ORANGE if v > 0 else c.BLUE for v in phi[::-1]])
        a[2].set_title("clinique (Shapley, logit)", fontsize=8)
        a[3].barh(["clinique", "image"], [pt, pi],
                  color=[c.ORANGE if v > 0 else c.BLUE for v in (pt, pi)])
        a[3].set_title("modalités (Shapley, logit)", fontsize=8)
        for q in a[2:]:
            q.axvline(0, color="#333", lw=.6)
            q.tick_params(labelsize=7)
    fig.tight_layout()
    p = cfg.report("plots/t5/gallery.png")
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=140)
    plt.close(fig)


def plots(cfg, res, path) -> None:
    out = cfg.report("plots/t5")
    fam = res["family"]
    pc = res["modality"][fam]["per_class"]
    o = sorted(path, key=lambda p: -np.nan_to_num(pc[p]["image"] + pc[p]["clinic"]))
    fig, a = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(o))
    a.barh(y - .19, [pc[p]["image"] for p in o], .38, color=c.BLUE, label="image")
    a.barh(y + .19, [pc[p]["clinic"] for p in o], .38, color=c.ORANGE, label="clinique")
    a.set_yticks(y, o, fontsize=8)
    a.invert_yaxis()
    a.axvline(0, color="#333", lw=.7)
    a.set_xlabel("contribution à l'AUC (valeur de Shapley, au-dessus de 0,5)", fontsize=8)
    a.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "modality_shapley.png", dpi=150)
    plt.close(fig)

    m = np.array([res["tabular"]["per_class"][p] for p in path])
    fig, a = plt.subplots(figsize=(5, 4.2))
    im = a.imshow(m, cmap="Blues", aspect="auto")
    a.set_xticks(range(4), TAB, fontsize=8)
    a.set_yticks(range(len(path)), path, fontsize=8)
    for i in range(len(path)):
        for j in range(4):
            a.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                   color="white" if m[i, j] > .6 * m.max() else "black")
    fig.colorbar(im, fraction=.05, label="|Shapley| moyen (logit)")
    fig.tight_layout()
    fig.savefig(out / "tabular_shap.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.2))
    col = {"Grad-CAM": c.BLUE, "Integrated Gradients": c.GREEN, "Occlusion": c.ORANGE,
           "Aléatoire": c.GREY}
    for a, q, t in ((ax[0], "del", "Suppression (plus bas = plus fidèle)"),
                    (ax[1], "ins", "Insertion (plus haut = plus fidèle)")):
        for n, cc in col.items():
            v = res["fidelity"][n][f"curve_{q}"]
            a.plot(np.linspace(0, 100, len(v)), v, color=cc, lw=1.4, label=n,
                   ls="--" if n == "Aléatoire" else "-")
        a.set_title(t, fontsize=9)
        a.set_xlabel("% de l'image", fontsize=8)
        a.grid(alpha=.25)
    ax[0].set_ylabel("probabilité de la classe", fontsize=8)
    ax[0].legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fidelity.png", dpi=150)
    plt.close(fig)

    fig, a = plt.subplots(figsize=(5.5, 2.9))
    for n, v in res["sanity"].items():
        a.plot(["original", *v], [1, *v.values()], "o-", ms=4, color=col[n], label=n)
    a.axhline(0, color="#999", lw=.7)
    a.set_ylabel("corrélation de rang\navec la carte d'origine", fontsize=8)
    a.tick_params(labelsize=8)
    a.legend(fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "sanity.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
