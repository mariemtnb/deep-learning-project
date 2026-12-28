"""Scénario de dérive (Tâche 6, partie D.3) : un appareil qui assombrit peu à peu les radios.

    python -m src.drift_scenario stream    # prépare deploy/stream.npz (300 radios de val)
    python -m src.drift_scenario run       # flux simulé + graphique du rapport
    python -m src.drift_scenario loop      # dérive -> réentraînement -> gain mesuré

`run` envoie des fenêtres de 100 radios au modèle champion : 4 fenêtres saines, puis une
luminosité qui baisse de 10 points par fenêtre. Les requêtes sont journalisées avec
source = "simulation" : elles ne se mélangent pas aux vraies.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from src.common.config import ROOT, Config, load_config
from src.serving import registry
from src.serving.drift import DriftMonitor
from src.serving.model import ServedModel
from src.serving.store import Store

FACTORS = [1.0, 1.0, 1.0, 1.0, .9, .8, .7, .6, .5, .4]
WINDOW = 100


def build_stream(cfg: Config, n: int = 300) -> None:
    from src.finetune import cache_path
    from src.heads import table
    df = table(cfg)
    va = np.flatnonzero(df["split"].to_numpy() == "val")
    # les 2 000 premières lignes de cette permutation servent de référence : on évite celles-là
    perm = np.random.default_rng(cfg["seed"]).permutation(len(va))
    r = va[np.sort(perm[-min(n, len(perm)):])]
    q = df.iloc[r]
    path = cfg["preprocess"]["pathologies"]
    np.savez_compressed(ROOT / cfg["monitoring"]["stream"],
                        images=np.load(cache_path(cfg), mmap_mode="r")[r],
                        age=q["age_clean"].to_numpy(np.int16), sex=q["gender"].to_numpy(str),
                        view=q["view"].to_numpy(str), followup=q["followup"].to_numpy(np.int16),
                        labels=q[[f"lbl_{p}" for p in path]].to_numpy(np.uint8))


def simulate(cfg: Config, store: Store, progress=lambda p, m: None) -> dict:
    from src.preprocessing.model_input import tabular_array
    v = registry.ensure_champion(cfg)
    model = ServedModel(registry.fetch(cfg, v), v)
    mon = DriftMonitor(model.ref, cfg["monitoring"]["false_alarm_rate"])
    s = dict(np.load(ROOT / cfg["monitoring"]["stream"]))
    store.clear("simulation")
    g, t0, windows = np.random.default_rng(1), time.time(), []
    mcfg = {**cfg["monitoring"], "min_window": 50}
    n = min(WINDOW, len(s["age"]))
    for w, f in enumerate(FACTORS):
        i = g.choice(len(s["age"]), n, replace=False)
        x = np.clip(np.round(s["images"][i] * f), 0, 255).astype(np.uint8).astype(np.float32) / 255
        vec = np.concatenate([model.encode(x[j:j + 25])[1] for j in range(0, n, 25)])
        tab = tabular_array(s["age"][i], s["sex"][i] == "M", s["view"][i] == "AP", s["followup"][i])
        z = model.logits(vec, tab, 1., 1.)
        p, anyf = model.calibrate(z), model.any_finding(z)
        emb = (vec - model.ref["pca_mean"]) @ model.ref["pca_components"].T / model.ref["pca_std"]
        for j in range(n):
            k = int(np.argmax(p[j] / model.thresholds))
            hit = p[j, k] >= model.thresholds[k]
            store.log_request(
                source="simulation", version=v, has_image=True, latency_ms=0,
                clinical={"age": int(s["age"][i[j]]), "sex": str(s["sex"][i[j]]),
                          "view": str(s["view"][i[j]]), "followup": int(s["followup"][i[j]])},
                result={"prediction": model.classes[k] if hit else "No Finding",
                        "confidence": float(p[j, k] if hit else 1 - anyf[j]),
                        "findings": [{"probability": q} for q in p[j]]},
                embedding=emb[j], ts=t0 + (w * n + j) * 1e-3)
        rep = mon.report(store.requests("simulation", n), model.classes, mcfg)
        windows.append({"window": w + 1, "brightness": f, "alert": rep["alert"],
                        "checks": rep["checks"], "mean_confidence": rep["mean_confidence"]})
        progress((w + 1) / len(FACTORS), f"Window {w + 1} of {len(FACTORS)}, brightness {f:.0%}")
    first = next((w["window"] for w in windows if w["alert"]), None)
    return {"windows": windows, "first_alert": first, "model_version": v, "window_size": n,
            "false_alarms": sum(w["alert"] for w in windows if w["brightness"] == 1)}


def loop(cfg: Config) -> dict:
    """Le réentraînement répare-t-il la dérive ? 3 000 radios du train assombries (x 0,5) et
    étiquetées sont ajoutées, puis champion et challenger sont comparés sur le test normal
    et sur le test assombri."""
    import torch

    from src.evaluation.common import load_encoder
    from src.evaluation.robustness import corrupt, encode
    from src.finetune import cache_path
    from src.heads import Split, load_data, logits, macro_auc, train_head
    from src.train import get_device
    dev = get_device(cfg["train"]["device"])
    v = registry.ensure_champion(cfg)
    champ = ServedModel(registry.fetch(cfg, v), v)
    m = champ.meta
    data, stats = load_data(cfg, m["encoder"], m["seed"], dev)
    enc = load_encoder(cfg, m["encoder"], m["seed"], dev)
    imgs = np.load(cache_path(cfg), mmap_mode="r")

    def dark(rows):
        return encode(enc, imgs, rows, dev, lambda u: corrupt(u, "assombrissement", .5, None))
    tr, te = data["train"], data["test"]
    pick = np.sort(np.random.default_rng(0).choice(len(tr.y), min(3000, len(tr.y)), replace=False))
    q = torch.as_tensor(pick, device=dev)
    new = dark(tr.rows[pick]).to(tr.img.dtype)
    d2 = {**data, "train": Split(torch.cat([tr.img, new]), torch.cat([tr.aug, new]),
                                 torch.cat([tr.tab, tr.tab[q]]), torch.cat([tr.y, tr.y[q]]),
                                 np.concatenate([tr.y_np, tr.y_np[pick]]), tr.rows)}
    te_dark, res = dark(te.rows), {}
    for name, d, w in (("champion", data, None), ("challenger", d2, 5.0)):
        sw = None
        if w:
            sw = torch.ones(len(d["train"].y), device=dev)
            sw[len(tr.y):] = w
        f = train_head(d, stats, m["head"]["model_cfg"], m["head"]["hparams"], m["seed"], dev,
                       sample_weight=sw)["model"]
        res[name] = {"auc_normal": macro_auc(te.y_np, logits(f, te.img, te.tab)),
                     "auc_dark": macro_auc(te.y_np, logits(f, te_dark, te.tab))}
    return res


def plot(cfg: Config, r: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = {"image_mmd": "Vecteurs image (MMD²)", "prediction_psi": "Prédictions (PSI)",
             "age_psi": "Âge (PSI)"}
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
    x = [w["window"] for w in r["windows"]]
    for a, (k, t) in zip(ax, names.items(), strict=True):
        c = [next(q for q in w["checks"] if q["name"] == k) for w in r["windows"]]
        a.plot(x, [q["value"] for q in c], color="#2f6f95", lw=1.3, zorder=1)
        a.scatter(x, [q["value"] for q in c], s=22, zorder=2,
                  color=["#b9531f" if q["alert"] else "#2f6f95" for q in c])
        a.axhline(c[0]["limit"], color="#b9531f", ls="--", lw=1)
        a.axvspan(4.5, max(x) + .5, color="#b9531f", alpha=.06)
        a.set_title(t, fontsize=9)
        a.set_xlabel("fenêtre de 100 requêtes", fontsize=8)
        a.tick_params(labelsize=7)
        a.grid(alpha=.25)
    fig.tight_layout()
    p = cfg.report("plots/t6/drift.png")
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=150)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["stream", "run", "loop"])
    ap.add_argument("--config", default="configs/params.yaml")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.action == "stream":
        return build_stream(cfg)
    if a.action == "run":
        r = simulate(cfg, Store(cfg.path("service")), lambda p, m: print(m))
        plot(cfg, r)
    else:
        r = loop(cfg)
    p = cfg.report(f"t6/drift_{a.action}.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(r, indent=2), encoding="utf-8")
    print({k: v for k, v in r.items() if k != "windows"})


if __name__ == "__main__":
    main()
