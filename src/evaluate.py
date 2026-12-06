"""Étape `evaluate` : évalue sur le TEST chaque modèle final (une fois par graine).

    python -m src.evaluate --exp film_gate

Pour chaque graine : AUC macro (métrique principale), AP macro (secondaire), AUC par
classe, et pour les modèles multimodaux les mêmes mesures avec une modalité masquée.
Le seuil par classe (pour les matrices de confusion) est choisi sur la VALIDATION
(F1 maximal), jamais sur le test.

Sorties : reports/eval/<exp>.json, reports/plots/<exp>/*.png, data/predictions/<exp>.npz
"""
from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from src import mlops  # noqa: E402
from src.common.config import Config, load_config  # noqa: E402
from src.common.tracking import stage_run  # noqa: E402
from src.models.multimodal import MultimodalModel  # noqa: E402
from src.train import get_device, make_datasets, make_loader, predict  # noqa: E402


def best_thresholds(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    th = np.full(y.shape[1], 0.5)
    for k in range(y.shape[1]):
        if 0 < y[:, k].sum() < len(y):
            prec, rec, t = precision_recall_curve(y[:, k], p[:, k])
            f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
            th[k] = t[np.argmax(f1[:-1])] if len(t) else 0.5
    return th


def confusion(y, p, th) -> np.ndarray:
    pred = p >= th
    tp = (pred & (y == 1)).sum(0)
    fp = (pred & (y == 0)).sum(0)
    fn = (~pred & (y == 1)).sum(0)
    tn = (~pred & (y == 0)).sum(0)
    return np.stack([tn, fp, fn, tp], axis=1)          # (14, 4)


def _plots(exp, out_dir, histories, per_class, conf, pathologies):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for s, h in histories.items():
        e = [r["epoch"] for r in h]
        ax[0].plot(e, [r["train_loss"] for r in h], color="#2f6f95", alpha=.8,
                   label="train" if s == min(histories) else None)
        ax[0].plot(e, [r["val_loss"] for r in h], color="#b9531f", alpha=.8,
                   label="validation" if s == min(histories) else None)
        ax[1].plot(e, [r["val_auc"] for r in h], alpha=.85, label=f"graine {s}")
    ax[0].set(title=f"{exp} : perte", xlabel="époque")
    ax[1].set(title="AUC macro (validation)", xlabel="époque")
    ax[0].legend(frameon=False)
    ax[1].legend(frameon=False)
    for a in ax:
        a.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(out_dir / "learning_curves.png", dpi=130)
    plt.close(fig)

    order = np.argsort(per_class)
    fig, ax = plt.subplots(figsize=(6, 4.2))
    ax.barh(np.array(pathologies)[order], np.array(per_class)[order], color="#2f6f95")
    ax.axvline(0.5, color="#999", lw=.8)
    ax.set(xlim=(0.4, 1.0), title=f"{exp} : AUC test par pathologie (moyenne des graines)")
    ax.grid(axis="x", alpha=.25)
    fig.tight_layout()
    fig.savefig(out_dir / "auc_per_class.png", dpi=130)
    plt.close(fig)

    rates = np.stack([conf[:, 0] / np.maximum(conf[:, 0] + conf[:, 1], 1),
                      conf[:, 3] / np.maximum(conf[:, 2] + conf[:, 3], 1)], axis=1)
    fig, ax = plt.subplots(figsize=(4.6, 5))
    im = ax.imshow(rates, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks([0, 1], ["spécificité", "sensibilité"])
    ax.set_yticks(range(len(pathologies)), pathologies, fontsize=8)
    for i in range(len(pathologies)):
        for j in range(2):
            ax.text(j, i, f"{rates[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                    color="white" if rates[i, j] > .6 else "black")
    ax.set_title(f"{exp} : seuils choisis sur val", fontsize=9)
    fig.colorbar(im, fraction=.05)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion.png", dpi=130)
    plt.close(fig)


def run(cfg: Config, exp: str) -> dict:
    pathologies = cfg["preprocess"]["pathologies"]
    tcfg = cfg["train"]
    device = get_device(tcfg["device"])
    amp = bool(tcfg["amp"]) and device.type == "cuda"
    seeds = tcfg["seeds"]
    with stage_run(f"evaluate_{exp}", cfg) as rec:
        per_seed, probs, histories, confs, run_ids = [], [], {}, [], []
        y_test = None
        for s in seeds:
            ck = torch.load(cfg.path("models") / exp / f"seed{s}.pt", map_location="cpu",
                            weights_only=False)
            mcfg = ck["model_cfg"]
            ds, stats = make_datasets(cfg, mcfg, s, splits=("val", "test"))
            model = MultimodalModel(mcfg, len(pathologies), stats,
                                    pretrained=False).to(device)
            model.load_state_dict(ck["state_dict"])
            val_dl = make_loader(ds["val"], 1024, False, s)
            test_dl = make_loader(ds["test"], 1024, False, s)
            _, yv, pv = predict(model, val_dl, device, amp=amp)
            th = best_thresholds(yv, pv)
            res, y_test, pt = predict(model, test_dl, device, amp=amp)
            r = {"seed": s, "test_auc": res["auc_macro"], "test_ap": res["ap_macro"],
                 "test_loss": res["loss"], "auc_per_class": res["auc_per_class"],
                 "best_val_auc": ck["summary"]["best_val_auc"],
                 "best_epoch": ck["summary"]["best_epoch"],
                 "epoch_time_s": ck["summary"]["epoch_time_s"],
                 "params": ck["summary"]["params"]}
            if "gate_mean" in res:
                r["test_gate_mean"] = res["gate_mean"]
            if len(mcfg["modalities"]) > 1:
                for m in mcfg["modalities"]:
                    mres, _, _ = predict(model, test_dl, device, mask_override={m: 0.0}, amp=amp)
                    r[f"test_auc_without_{m}"] = mres["auc_macro"]
            per_seed.append(r)
            probs.append(pt)
            confs.append(confusion(y_test, pt, th))
            histories[s] = ck["history"]
            run_id = ck["summary"].get("run_id")
            run_ids.append(run_id)
            if run_id:
                mlflow = mlops.setup(cfg)
                with mlflow.start_run(run_id=run_id):
                    mlflow.log_metrics({k: v for k, v in r.items()
                                        if k.startswith("test_") and isinstance(v, float)})
                    mlflow.log_dict({"auc_per_class": dict(zip(pathologies,
                                                               res["auc_per_class"],
                                                               strict=True))},
                                    "test/auc_per_class.json")
            rec.info(f"graine {s} : AUC test {r['test_auc']:.4f}, AP {r['test_ap']:.4f}")

        def ms(key):
            v = np.array([r[key] for r in per_seed if key in r], dtype=float)
            return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0}

        keys = [k for k in per_seed[0] if k.startswith("test_") and k not in ("test_loss",)]
        per_class = np.nanmean([r["auc_per_class"] for r in per_seed], axis=0)
        conf = np.sum(confs, axis=0)
        result = {"exp": exp, "model_type": mlops.MODEL_TYPE.get(exp, exp),
                  "modalities": mcfg["modalities"], "seeds": seeds,
                  **{k: ms(k) for k in keys}, "best_val_auc": ms("best_val_auc"),
                  "epoch_time_s": ms("epoch_time_s"),
                  "params_trainable": per_seed[0]["params"]["trainable"],
                  "auc_per_class": dict(zip(pathologies, map(float, per_class), strict=True)),
                  "per_seed": per_seed}
        out = cfg.report(f"eval/{exp}.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        pred_dir = cfg.path("processed").parent / "predictions" if cfg.path("processed").name \
            == "processed" else cfg.path("processed").parent / "predictions"
        pred_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pred_dir / f"{exp}.npz", probs=np.stack(probs).astype(np.float32),
                            y=y_test.astype(np.uint8), seeds=np.array(seeds))
        plot_dir = cfg.report(f"plots/{exp}")
        _plots(exp, plot_dir, histories, per_class, conf, pathologies)
        for run_id in filter(None, run_ids):
            mlflow = mlops.setup(cfg)
            with mlflow.start_run(run_id=run_id):
                mlflow.log_artifacts(str(plot_dir), "plots")
        rec.outputs(out, pred_dir / f"{exp}.npz")
        rec.stats(test_auc=round(result["test_auc"]["mean"], 4),
                  test_auc_std=round(result["test_auc"]["std"], 4))
    return result


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--config", default="configs/params.yaml")
    a = ap.parse_args(argv)
    run(load_config(a.config), a.exp)


if __name__ == "__main__":
    main()
