"""Étape `protocol` : évaluation statistique des 5 familles optimisées (Partie A).

Pour chaque famille : 5 graines (chacune avec son propre encodeur affiné), moyenne ±
écart-type, IC 95 % par bootstrap de patients, McNemar par pathologie (correction de
Holm), Wilcoxon sur les graines, calibration avant / après, sous-groupes, erreurs.

Sorties : reports/t5/protocol.json, data/predictions/t5_<famille>.npz, models/t5/<famille>/,
          reports/plots/t5/{roc_pr,reliability,subgroups,confusion}.png
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_curve  # noqa: E402

from src import mlops  # noqa: E402
from src.common.config import load_config  # noqa: E402
from src.common.tracking import stage_run  # noqa: E402
from src.evaluate import best_thresholds, confusion  # noqa: E402
from src.evaluation import common as c  # noqa: E402
from src.heads import fast_auc, head_config, macro_auc, table  # noqa: E402
from src.train import get_device  # noqa: E402

FAMILIES = ["image_only", "tabular_only", "late", "concat", "film_gate"]
PAIRS = [("film_gate", "image_only"), ("film_gate", "concat"), ("film_gate", "late"),
         ("concat", "image_only"), ("late", "image_only")]


def subgroups(df) -> dict[str, np.ndarray]:
    a, f = df["age_clean"].to_numpy(), df["followup"].to_numpy()
    v, g = df["view"].to_numpy(), df["gender"].to_numpy()
    return {"Vue PA": v == "PA", "Vue AP": v == "AP", "Femmes": g == "F", "Hommes": g == "M",
            "< 30 ans": a < 30, "30-60 ans": (a >= 30) & (a < 60), "≥ 60 ans": a >= 60,
            "1re radio": f == 0, "Suivi 1-9": (f >= 1) & (f < 10), "Suivi ≥ 10": f >= 10}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/params.yaml")
    cfg = load_config(ap.parse_args(argv).config)
    ev, path = cfg["evaluation"], cfg["preprocess"]["pathologies"]
    seeds = ev["seeds"]
    with stage_run("protocol", cfg) as rec:
        device = get_device(cfg["train"]["device"])
        bank = c.DataBank(cfg, device)
        test = table(cfg).query("split == 'test'").reset_index(drop=True)
        z = {f: {"val": [], "test": []} for f in FAMILIES}
        val_auc = {f: [] for f in FAMILIES}
        mlflow = mlops.setup(cfg)
        for s in seeds:
            for f in FAMILIES:
                over = c.tuned(cfg, f)
                r, data = c.fit(cfg, bank, f, over, s)
                for sp in ("val", "test"):
                    z[f][sp].append(c.logits(r["model"], data[sp].img, data[sp].tab))
                val_auc[f].append(r["best_val_auc"])
                yv, yt = data["val"].y_np, data["test"].y_np
                d = cfg.path("models") / "t5" / f
                d.mkdir(parents=True, exist_ok=True)
                m, h = head_config(cfg, f, over)
                torch.save({"state_dict": {k: v.cpu() for k, v in r["model"].state_dict().items()},
                            "model_cfg": m, "hparams": h, "encoder": over["encoder"], "seed": s,
                            "history": r["history"], "best_val_auc": r["best_val_auc"]},
                           d / f"seed{s}.pt")
                auc = macro_auc(yt, z[f]["test"][-1])
                with mlflow.start_run(run_name=f"t5-{f}-s{s}"):
                    mlflow.set_tags({"model_type": mlops.MODEL_TYPE[f], "task": "T5", "seed": s,
                                     "stage": "protocol", "author": cfg["tracking"]["author"],
                                     **mlops.provenance(cfg)})
                    mlflow.log_params(over)
                    for e in r["history"]:
                        mlflow.log_metrics({"train_loss": e["train_loss"],
                                            "val_auc": e["val_auc"]}, step=e["epoch"])
                    mlflow.log_metrics({"best_val_auc": r["best_val_auc"], "test_auc": auc})
                rec.info(f"s{s} {f} : val {r['best_val_auc']:.4f} test {auc:.4f}")

        res, dec, mean_p, cal = {}, {}, {}, {}
        for f in FAMILIES:
            zt, zv = np.stack(z[f]["test"]), np.stack(z[f]["val"])
            aucs = [macro_auc(yt, x) for x in zt]
            aps = [np.mean([average_precision_score(yt[:, k], x[:, k]) for k in range(len(path))
                            if yt[:, k].any()]) for x in zt]
            raw, post, ok, cm = [], [], [], []
            for x, v in zip(zt, zv, strict=True):
                a, b = c.fit_platt(v, yv)
                pv, pt = c.sigmoid(a * v + b), c.sigmoid(a * x + b)
                raw.append(c.ece(yt, c.sigmoid(x)))
                post.append(c.ece(yt, pt))
                th = best_thresholds(yv, pv)
                ok.append((pt >= th) == (yt == 1))
                cm.append(confusion(yt, pt, th))
                cal.setdefault(f, []).append((c.sigmoid(x), pt))
            mean_p[f] = np.mean([q for _, q in cal[f]], axis=0)
            dec[f] = ok
            def std(v):
                return float(np.std(v, ddof=1)) if len(v) > 1 else 0.0
            res[f] = {"val_auc": [float(v) for v in val_auc[f]], "test_auc": aucs,
                      "auc_mean": float(np.mean(aucs)), "auc_std": std(aucs),
                      "ap_mean": float(np.mean(aps)), "ap_std": std(aps),
                      "auc_per_class": dict(zip(path, np.nanmean([fast_auc(yt, x) for x in zt], 0)
                                                .tolist(), strict=True)),
                      "ece_raw": float(np.mean(raw)), "ece_calibrated": float(np.mean(post)),
                      "confusion": dict(zip(path, np.mean(cm, 0).round(1).tolist(), strict=True))}
            pdir = cfg.path("processed").parent / "predictions"
            pdir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(pdir / f"t5_{f}.npz", logits=zt.astype(np.float32),
                                val_logits=zv.astype(np.float32), y=yt.astype(np.uint8))

        # Bootstrap par patient sur la moyenne des graines
        draws = c.bootstrap_auc(yt, mean_p, test["patient_id"].to_numpy(), ev["n_boot"],
                                cfg["seed"])
        for f in FAMILIES:
            res[f]["ensemble_auc"] = macro_auc(yt, mean_p[f])
            res[f]["ci95"] = c.ci(np.nanmean(draws[f], 1))
            res[f]["ci95_per_class"] = {p: c.ci(draws[f][:, k]) for k, p in enumerate(path)}
        tests = {}
        for a, b in PAIRS:
            d = np.nanmean(draws[a], 1) - np.nanmean(draws[b], 1)
            sa, sb = np.array(res[a]["test_auc"]), np.array(res[b]["test_auc"])
            w = float(wilcoxon(sa, sb).pvalue) if len(seeds) > 1 and np.any(sa != sb) else None
            # McNemar sur la première graine : décisions appariées, une par image et classe
            mc = {p: c.mcnemar(dec[a][0][:, k], dec[b][0][:, k]) for k, p in enumerate(path)}
            for p, q in zip(path, c.holm([m["p"] for m in mc.values()]), strict=True):
                mc[p]["p_holm"] = q
            tests[f"{a}_vs_{b}"] = {
                "diff": res[a]["ensemble_auc"] - res[b]["ensemble_auc"], "ci95": c.ci(d),
                "diff_seeds": (sa - sb).tolist(), "wilcoxon_p": w, "mcnemar": mc}

        # Sous-groupes et erreurs, sur le meilleur modèle (au sens de la validation)
        best = max(FAMILIES, key=lambda f: np.mean(val_auc[f]))
        sub = {}
        for name, m in subgroups(test).items():
            if m.sum() > 50:
                sub[name] = {"n": int(m.sum()), "prevalence": float(yt[m].mean()),
                             **{f: float(np.nanmean(fast_auc(yt[m], mean_p[f][m])))
                                for f in ("image_only", best)}}
        disagree = np.abs(c.sigmoid(np.mean(z["image_only"]["test"], 0))
                          - c.sigmoid(np.mean(z["tabular_only"]["test"], 0))).mean(1)
        err = 1 - np.mean(dec[best], 0)                       # taux d'erreur par image / classe
        q = np.quantile(disagree, [0.25, 0.5, 0.75])
        bins = np.digitize(disagree, q)
        errors = {"best": best,
                  "error_by_disagreement_quartile": [float(err[bins == i].mean())
                                                     for i in range(4)],
                  "error_by_n_findings": {str(n): float(err[(np.minimum(yt.sum(1), 4) == n)].mean())
                                          for n in range(5) if (np.minimum(yt.sum(1), 4) == n).any()},
                  "confident_errors": confident(test, yt, mean_p[best], path)}
        out = c.write(cfg, "protocol", {"seeds": seeds, "n_test": len(yt),
                                        "n_patients": int(test["patient_id"].nunique()),
                                        "families": res, "tests": tests, "subgroups": sub,
                                        "errors": errors})
        plots(cfg, path, yt, mean_p, cal, res, sub, best)
        rec.outputs(out)
        rec.stats(**{f: f"{r['auc_mean']:.4f}±{r['auc_std']:.4f}" for f, r in res.items()})


def confident(test, y, p, path, n: int = 3) -> dict:
    """Images les plus loin de la vérité, relativement au rang dans leur classe."""
    out = {"faux_positifs": [], "faux_negatifs": []}
    for k in np.argsort(-y.sum(0))[:6]:
        for key, mask, o in (("faux_positifs", y[:, k] == 0, -1), ("faux_negatifs", y[:, k] == 1, 1)):
            idx = np.flatnonzero(mask)
            for i in idx[np.argsort(o * p[idx, k])[:n]]:
                r = test.iloc[i]
                out[key].append({"classe": path[k], "image": r.image, "p": float(p[i, k]),
                                 "labels": r.finding_labels, "age": int(r.age_clean),
                                 "sexe": r.gender, "vue": r["view"], "suivi": int(r.followup)})
    return out


def plots(cfg, path, y, mean_p, cal, res, sub, best) -> None:
    out = cfg.report("plots/t5")
    out.mkdir(parents=True, exist_ok=True)
    top = [k for k in np.argsort(-y.sum(0)) if y[:, k].any()][:6]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    for i, k in enumerate(top):
        fpr, tpr, _ = roc_curve(y[:, k], mean_p[best][:, k])
        pr, rc, _ = precision_recall_curve(y[:, k], mean_p[best][:, k])
        ax[0].plot(fpr, tpr, color=f"C{i}", lw=1.2,
                   label=f"{path[k]} ({res[best]['auc_per_class'][path[k]]:.2f})")
        ax[1].plot(rc, pr, color=f"C{i}", lw=1.2)
        ax[1].axhline(y[:, k].mean(), color=f"C{i}", lw=.6, ls=":")
    ax[0].plot([0, 1], [0, 1], color="#999", lw=.7)
    ax[0].set(xlabel="1 - spécificité", ylabel="sensibilité", title="ROC (6 classes fréquentes)")
    ax[1].set(xlabel="rappel", ylabel="précision", title="Précision-rappel (pointillé : hasard)")
    ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "roc_pr.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(8, 3.6))
    for a, j, t in ((ax[0], 0, "sorties brutes"), (ax[1], 1, "après calibration")):
        for f, col in (("image_only", c.GREY), (best, c.BLUE)):
            p, t_ = cal[f][0][j].ravel(), y.ravel()
            e = np.linspace(0, 1, 11)
            b = np.digitize(p, e[1:-1])
            pts = [(p[b == i].mean(), t_[b == i].mean()) for i in range(10) if (b == i).sum() > 50]
            a.plot(*zip(*pts, strict=True), "o-", ms=3.5, lw=1.2, color=col, label=c.NAMES[f])
        a.plot([0, 1], [0, 1], color="#999", lw=.7)
        a.set(xlabel="probabilité prédite", ylabel="fréquence observée", title=t)
        a.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "reliability.png", dpi=150)
    plt.close(fig)

    if sub:
        fig, a = plt.subplots(figsize=(7, 3.4))
        n, yy = list(sub), np.arange(len(sub))
        a.scatter([sub[k]["image_only"] for k in n], yy, color=c.GREY, label="Image seule")
        a.scatter([sub[k][best] for k in n], yy, color=c.BLUE, label=c.NAMES[best])
        a.set_yticks(yy, [f"{k} (n={sub[k]['n']})" for k in n], fontsize=8)
        a.invert_yaxis()
        a.grid(axis="x", alpha=.25)
        a.set_xlabel("AUC macro (test)")
        a.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(out / "subgroups.png", dpi=150)
        plt.close(fig)

    cm = np.array([res[best]["confusion"][p] for p in path])
    rates = np.stack([cm[:, 0] / np.maximum(cm[:, 0] + cm[:, 1], 1),
                      cm[:, 3] / np.maximum(cm[:, 2] + cm[:, 3], 1),
                      cm[:, 3] / np.maximum(cm[:, 1] + cm[:, 3], 1)], 1)
    fig, a = plt.subplots(figsize=(5.2, 4.6))
    a.imshow(rates, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    a.set_xticks(range(3), ["spécificité", "sensibilité", "précision"], fontsize=8)
    a.set_yticks(range(len(path)), path, fontsize=8)
    for i in range(len(path)):
        for j in range(3):
            a.text(j, i, f"{rates[i, j]:.2f}", ha="center", va="center", fontsize=8,
                   color="white" if rates[i, j] > .6 else "black")
    fig.tight_layout()
    fig.savefig(out / "confusion.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
