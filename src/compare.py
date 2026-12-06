"""Étape `compare` : tableau comparatif et tests de différence entre modèles.

Entrées : reports/eval/<exp>.json, data/predictions/<exp>.npz
Sorties : reports/metrics.json      (métriques suivies par DVC : dvc metrics show / diff)
          reports/results.md        (tableau « unimodal vs fusion simple vs fusion retenue »)
          reports/comparison.json   (intervalles bootstrap des différences)
          reports/plots/comparison/*.png

Différences entre modèles : bootstrap par PATIENT (les images d'un même patient ne sont
pas indépendantes) sur les probabilités moyennées sur les 3 graines, 500 tirages, IC 95 %.
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.common.config import Config, load_config  # noqa: E402
from src.common.tracking import stage_run  # noqa: E402

ORDER = ["image_only", "tabular_only", "late", "concat", "film_gate"]
LABEL = {"image_only": "Unimodal image", "tabular_only": "Unimodal clinique",
         "late": "Fusion tardive (moyenne)", "concat": "Fusion simple (concaténation)",
         "film_gate": "Fusion retenue (FiLM + porte)"}
MODS = {"image_only": "image", "tabular_only": "clinique"}
FROZEN_DENSENET = 6_953_856


def macro_auc(y, p, w=None) -> float:
    vals = [roc_auc_score(y[:, k], p[:, k], sample_weight=w) for k in range(y.shape[1])
            if 0 < y[:, k].sum() < len(y)]
    return float(np.mean(vals)) if vals else float("nan")


def bootstrap_diff(y, pa, pb, groups, n_boot: int, seed: int) -> dict:
    """AUC(a) - AUC(b) avec rééchantillonnage des patients (poids = nb de tirages)."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    diffs = []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        w = counts[inv].astype(float)
        keep = w > 0
        diffs.append(macro_auc(y[keep], pa[keep], w[keep]) - macro_auc(y[keep], pb[keep], w[keep]))
    d = np.array(diffs)
    return {"diff": macro_auc(y, pa) - macro_auc(y, pb),
            "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
            "p_le_0": float((d <= 0).mean())}


def run(cfg: Config, n_boot: int = 500) -> dict:
    pathologies = cfg["preprocess"]["pathologies"]
    exps = [e for e in ORDER if cfg.report(f"eval/{e}.json").exists()]
    pred_dir = cfg.path("processed").parent / "predictions"
    with stage_run("compare", cfg) as rec:
        ev = {e: json.loads(cfg.report(f"eval/{e}.json").read_text(encoding="utf-8"))
              for e in exps}
        metrics = {e: {"test_auc_mean": round(r["test_auc"]["mean"], 4),
                       "test_auc_std": round(r["test_auc"]["std"], 4),
                       "test_ap_mean": round(r["test_ap"]["mean"], 4),
                       "test_ap_std": round(r["test_ap"]["std"], 4)} for e, r in ev.items()}

        # Tableau
        lines = ["| Modèle | Modalités | AUC macro test (moy. ± é.-t.) | AP macro test | "
                 "Paramètres entraînés | Paramètres totaux | Temps / époque |",
                 "|---|---|---|---|---|---|---|"]
        for e, r in ev.items():
            total = r["params_trainable"] + (FROZEN_DENSENET if "image" in r["modalities"] else 0)
            lines.append(
                f"| {LABEL[e]} | {MODS.get(e, 'image + clinique')} | "
                f"{r['test_auc']['mean']:.4f} ± {r['test_auc']['std']:.4f} | "
                f"{r['test_ap']['mean']:.4f} ± {r['test_ap']['std']:.4f} | "
                f"{r['params_trainable']:,} | {total:,} | {r['epoch_time_s']['mean']:.2f} s |")
        lines += ["", "| Modèle | AUC test | sans image | sans clinique |", "|---|---|---|---|"]
        for e, r in ev.items():
            if len(r["modalities"]) > 1:
                lines.append(f"| {LABEL[e]} | {r['test_auc']['mean']:.4f} | "
                             f"{r['test_auc_without_image']['mean']:.4f} | "
                             f"{r['test_auc_without_tabular']['mean']:.4f} |")

        # Différences (bootstrap par patient)
        table = pd.read_parquet(cfg.processed("dataset.parquet"))
        groups = table.loc[table["split"] == "test", "patient_id"].to_numpy()
        preds = {e: np.load(pred_dir / f"{e}.npz") for e in exps}
        y = preds[exps[0]]["y"].astype(int)
        mean_p = {e: preds[e]["probs"].mean(0) for e in exps}
        pairs = [("film_gate", "image_only"), ("film_gate", "concat"),
                 ("concat", "image_only"), ("late", "image_only"), ("film_gate", "late")]
        comp = {}
        for a, b in pairs:
            if a in mean_p and b in mean_p:
                comp[f"{a}_vs_{b}"] = bootstrap_diff(y, mean_p[a], mean_p[b], groups, n_boot,
                                                     cfg["seed"])
                rec.info(f"{a} - {b} : {comp[f'{a}_vs_{b}']}")
        lines += ["", "| Comparaison | Écart d'AUC (ensemble des graines) | IC 95 % bootstrap patients |",
                  "|---|---|---|"]
        for k, v in comp.items():
            lines.append(f"| {k.replace('_vs_', ' − ')} | {v['diff']:+.4f} | "
                         f"[{v['ci95'][0]:+.4f} ; {v['ci95'][1]:+.4f}] |")

        out_md = cfg.report("results.md")
        out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
        cfg.report("metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        cfg.report("comparison.json").write_text(json.dumps(comp, indent=2), encoding="utf-8")

        # Graphiques
        pdir = cfg.report("plots/comparison")
        pdir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(7, 3.2))
        names = [LABEL[e] for e in exps]
        means = [ev[e]["test_auc"]["mean"] for e in exps]
        stds = [ev[e]["test_auc"]["std"] for e in exps]
        ax.barh(names[::-1], means[::-1], xerr=stds[::-1], color="#2f6f95", capsize=3)
        for i, m in enumerate(means[::-1]):
            ax.text(m + 0.004, i, f"{m:.3f}", va="center", fontsize=8.5)
        ax.set(xlim=(0.5, max(means) + 0.05), xlabel="AUC macro (test), moyenne ± é.-t. sur 3 graines")
        ax.grid(axis="x", alpha=.25)
        fig.tight_layout()
        fig.savefig(pdir / "auc_models.png", dpi=140)
        plt.close(fig)

        heat = np.array([[ev[e]["auc_per_class"][p] for p in pathologies] for e in exps])
        fig, ax = plt.subplots(figsize=(9, 2.9))
        im = ax.imshow(heat, cmap="viridis", aspect="auto", vmin=0.5, vmax=0.9)
        ax.set_xticks(range(len(pathologies)), pathologies, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(exps)), names, fontsize=8)
        for i in range(len(exps)):
            for j in range(len(pathologies)):
                ax.text(j, i, f"{heat[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if heat[i, j] < 0.75 else "black")
        fig.colorbar(im, fraction=.025)
        fig.tight_layout()
        fig.savefig(pdir / "auc_per_class.png", dpi=140)
        plt.close(fig)
        rec.outputs(out_md, cfg.report("metrics.json"), cfg.report("comparison.json"))
        rec.stats(models=len(exps))
    return {"metrics": metrics, "comparison": comp}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/params.yaml")
    ap.add_argument("--n-boot", type=int, default=500)
    a = ap.parse_args(argv)
    run(load_config(a.config), a.n_boot)


if __name__ == "__main__":
    main()
