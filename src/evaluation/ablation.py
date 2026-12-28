"""Étape `ablation` : on retire ou remplace UN composant du modèle complet (Partie C).

Référence = FiLM + porte optimisé, celui qui contient tous les composants. Les autres
hyperparamètres restent ceux de la référence. Écart apparié graine par graine ; un écart
est dit significatif si l'IC 95 % bootstrap (patients) exclut 0.

Sortie : reports/t5/ablation.json, reports/plots/t5/ablation.png
"""
from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from src.common.config import load_config  # noqa: E402
from src.common.tracking import stage_run  # noqa: E402
from src.evaluation import common as c  # noqa: E402
from src.heads import macro_auc, table  # noqa: E402
from src.train import get_device  # noqa: E402


def variants(base: str, over: dict) -> list[tuple[str, str, dict]]:
    other = "imagenet" if over["encoder"] == "finetuned" else "finetuned"
    lab = {"imagenet": "Encodeur affiné → figé (ImageNet)",
           "finetuned": "Encodeur figé → affiné"}[other]
    return [("Modèle complet", base, over),
            ("Sans clinique (image seule)", "image_only", over),
            ("Sans image (clinique seule)", "tabular_only", over),
            ("Fusion → concaténation", base, {**over, "fusion": "concat"}),
            ("Fusion → fusion tardive", base, {**over, "fusion": "late", "aux_image_head": False}),
            ("Sans « modality dropout »", base, {**over, "p_mod": 0.0}),
            ("Sans perte auxiliaire", base, {**over, "aux_image_head": False}),
            (lab, base, {**over, "encoder": other}),
            ("Sans augmentation", base, {**over, "augment": False}),
            ("Sans pondération des classes", base, {**over, "pos_weight": "none"})]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/params.yaml")
    cfg = load_config(ap.parse_args(argv).config)
    ev = cfg["evaluation"]
    base = ev["ablation_base"]
    with stage_run("ablation", cfg) as rec:
        device = get_device(cfg["train"]["device"])
        bank = c.DataBank(cfg, device)
        vs = variants(base, c.tuned(cfg, base))
        zt = {n: [] for n, _, _ in vs}
        # les variantes au même encodeur d'abord : une seule lecture des vecteurs par graine
        enc0 = vs[0][2]["encoder"]
        for s in ev["seeds"]:
            for n, exp, over in sorted(vs, key=lambda v: v[2]["encoder"] != enc0):
                r, data = c.fit(cfg, bank, exp, over, s)
                zt[n].append(c.logits(r["model"], data["test"].img, data["test"].tab))
        y = data["test"].y_np
        groups = table(cfg).query("split == 'test'")["patient_id"].to_numpy()
        mean = {n: np.mean([c.sigmoid(x) for x in v], 0) for n, v in zt.items()}
        draws = c.bootstrap_auc(y, mean, groups, ev["n_boot"], cfg["seed"])
        ref = vs[0][0]
        a0 = np.array([macro_auc(y, x) for x in zt[ref]])
        rows = []
        for n, _, _ in vs:
            a = np.array([macro_auc(y, x) for x in zt[n]])
            iv = c.ci(np.nanmean(draws[n], 1) - np.nanmean(draws[ref], 1))
            rows.append({"name": n, "auc_mean": float(a.mean()),
                         "auc_std": float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                         "diff": float((a - a0).mean()),
                         # l'intervalle porte sur la moyenne des graines : même base que cet écart
                         "diff_ensemble": macro_auc(y, mean[n]) - macro_auc(y, mean[ref]), "ci95": iv,
                         "significant": bool(iv[0] > 0 or iv[1] < 0)})
            rec.info(f"{n} : {rows[-1]['auc_mean']:.4f} ({rows[-1]['diff']:+.4f}) {iv}")
        out = c.write(cfg, "ablation", {"base": base, "seeds": ev["seeds"], "rows": rows})
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        yy = np.arange(len(rows) - 1)
        for i, r in enumerate(rows[1:]):
            col = (c.ORANGE if r["diff"] < 0 else c.GREEN) if r["significant"] else c.GREY
            ax.plot(r["ci95"], [i, i], color=col, lw=2)
            ax.plot(r["diff_ensemble"], i, "o", color=col, ms=5)
        ax.axvline(0, color="#333", lw=.8)
        ax.set_yticks(yy, [r["name"] for r in rows[1:]], fontsize=8)
        ax.invert_yaxis()
        ax.set_xscale("symlog", linthresh=0.01)
        ax.set_xlabel("écart d'AUC avec le modèle complet, IC 95 % (échelle symlog)", fontsize=8)
        ax.grid(axis="x", alpha=.25)
        fig.tight_layout()
        p = cfg.report("plots/t5/ablation.png")
        p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(p, dpi=150)
        plt.close(fig)
        rec.outputs(out)
        rec.stats(variants=len(rows))


if __name__ == "__main__":
    main()
