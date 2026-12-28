"""Étape `optimize` : recherche d'hyperparamètres Optuna (TPE + élagage médian).

    python -m src.evaluation.optimize [--family concat]

Règles fixées avant de lancer :
  - même nombre d'essais pour chaque famille (search.n_trials), baselines comprises ;
  - objectif = AUC macro de VALIDATION ; le test n'est même pas chargé ;
  - chaque essai est une exécution MLflow imbriquée sous l'étude de sa famille.

La stratégie de dégel est un hyperparamètre catégoriel (`encoder`) : vecteurs de
l'encodeur ImageNet figé, ou de l'encodeur affiné par src/finetune.py (son taux
d'apprentissage y est réglé séparément de celui de la fusion).

Sorties : reports/t5/search.json, reports/plots/t5/search_*.png
"""
from __future__ import annotations

import argparse
import json
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import optuna  # noqa: E402

from src import mlops  # noqa: E402
from src.common.config import Config, load_config  # noqa: E402
from src.common.tracking import stage_run  # noqa: E402
from src.heads import head_config, load_data, train_head  # noqa: E402
from src.train import get_device  # noqa: E402

FUSIONS = ("late", "concat", "film_gate")


def suggest(trial: optuna.Trial, family: str) -> dict:
    o = {"lr": trial.suggest_float("lr", 1e-4, 1e-2, log=True),
         "batch_size": trial.suggest_categorical("batch_size", [256, 512, 1024, 2048]),
         "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-1, log=True),
         "dropout": trial.suggest_float("dropout", 0.0, 0.6),
         "dim": trial.suggest_categorical("dim", [128, 256, 512])}
    if family != "tabular_only":
        o["encoder"] = trial.suggest_categorical("encoder", ["imagenet", "finetuned"])
    if family in FUSIONS:
        o["p_mod"] = trial.suggest_float("p_mod", 0.0, 0.5)
        o["tab_dim"] = trial.suggest_categorical("tab_dim", [16, 32, 64, 128])
    if family in ("concat", "film_gate"):
        o["aux_weight"] = trial.suggest_float("aux_weight", 0.0, 1.0)
        o["aux_image_head"] = True
    return o


def search(cfg: Config, family: str, data: dict, stats: dict, device, log) -> dict:
    s = cfg["search"]
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=cfg["seed"], n_startup_trials=s["startup_trials"]),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=s["startup_trials"],
                                           n_warmup_steps=s["warmup_epochs"]))
    mlflow = mlops.setup(cfg)
    t0 = time.perf_counter()
    with mlflow.start_run(run_name=f"optuna-{family}"):
        mlflow.set_tags({"model_type": mlops.MODEL_TYPE.get(family, family), "task": "T5",
                         "stage": "optuna", "author": cfg["tracking"]["author"],
                         **mlops.provenance(cfg)})
        mlflow.log_params({"n_trials": s["n_trials"], "sampler": "TPE", "pruner": "median"})

        def objective(trial):
            over = suggest(trial, family)
            enc = over.get("encoder", "finetuned")
            m, h = head_config(cfg, family, over)

            def on_epoch(ep, best):
                trial.report(best, ep)
                if trial.should_prune():
                    raise optuna.TrialPruned
            with mlflow.start_run(run_name=f"{family}-{trial.number:02d}", nested=True):
                mlflow.log_params(over)
                try:
                    r = train_head(data[enc], stats[enc], m, h, s["seed"], device, on_epoch)
                except optuna.TrialPruned:
                    mlflow.set_tag("state", "pruned")
                    raise
                mlflow.set_tag("state", "complete")
                mlflow.log_metric("best_val_auc", r["best_val_auc"])
            return r["best_val_auc"] if np.isfinite(r["best_val_auc"]) else 0.0

        study.optimize(objective, n_trials=s["n_trials"])
        done = [t for t in study.trials if t.state.name == "COMPLETE"]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                imp = optuna.importance.get_param_importances(
                    study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=0))
        except (ValueError, RuntimeError):        # trop peu d'essais (échantillon CI)
            imp = {}
        mlflow.log_metric("best_val_auc", study.best_value)
        mlflow.log_params({f"best.{k}": v for k, v in study.best_params.items()})
    log(f"{family} : AUC val {study.best_value:.4f}, {len(done)} complets / "
        f"{len(study.trials)}, {time.perf_counter() - t0:.0f} s, {study.best_params}")
    best = dict(study.best_params)
    if family in ("concat", "film_gate"):
        best["aux_image_head"] = True
    return {"best": best, "best_val_auc": study.best_value, "importance": dict(imp),
            "duration_s": round(time.perf_counter() - t0, 1),
            "trials": [{"n": t.number, "state": t.state.name, "value": t.value,
                        "params": t.params} for t in study.trials]}


def plots(res: dict, out) -> None:
    out.mkdir(parents=True, exist_ok=True)
    fams = list(res)
    fig, ax = plt.subplots(1, len(fams), figsize=(2.6 * len(fams), 2.9), squeeze=False)
    for a, f in zip(ax[0], fams, strict=True):
        ok = [(t["n"], t["value"]) for t in res[f]["trials"] if t["state"] == "COMPLETE"]
        x, v = zip(*ok, strict=True)
        a.scatter(x, v, s=10, color="#2f6f95")
        a.step(x, np.maximum.accumulate(v), where="post", color="#b9531f", lw=1.2)
        a.set_title(f, fontsize=9)
        a.set_xlabel("essai", fontsize=8)
        a.tick_params(labelsize=7)
        a.grid(alpha=.25)
    ax[0][0].set_ylabel("AUC val", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "search_history.png", dpi=150)
    plt.close(fig)

    names = sorted({k for f in fams for k in res[f]["importance"]})
    if not names:
        return
    m = np.array([[res[f]["importance"].get(k, np.nan) for k in names] for f in fams])
    fig, a = plt.subplots(figsize=(8, 2.6))
    im = a.imshow(m, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    a.set_xticks(range(len(names)), names, fontsize=8, rotation=25, ha="right")
    a.set_yticks(range(len(fams)), fams, fontsize=8)
    for i in range(len(fams)):
        for j in range(len(names)):
            if np.isfinite(m[i, j]):
                a.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=7.5,
                       color="white" if m[i, j] > .55 else "black")
    fig.colorbar(im, fraction=.03)
    fig.tight_layout()
    fig.savefig(out / "search_importance.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(9, 2.8))
    ref = "film_gate" if "film_gate" in res else fams[0]
    for a, k in zip(ax, ["lr", "dropout", "p_mod"], strict=True):
        for enc, c in (("imagenet", "#c08a3e"), ("finetuned", "#2f6f95")):
            pts = [(t["params"][k], t["value"]) for t in res[ref]["trials"]
                   if t["state"] == "COMPLETE" and t["params"].get("encoder") == enc
                   and k in t["params"]]
            if pts:
                a.scatter(*zip(*pts, strict=True), s=12, color=c, label=enc)
        a.set_xlabel(k, fontsize=8)
        a.tick_params(labelsize=7)
        a.grid(alpha=.25)
    ax[0].set_xscale("log")
    ax[0].set_ylabel(f"AUC val ({ref})", fontsize=8)
    ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "search_sensitivity.png", dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/params.yaml")
    ap.add_argument("--family", nargs="*", default=None)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    dst = cfg.report("t5/search.json")
    with stage_run("optimize", cfg) as rec:
        device = get_device(cfg["train"]["device"])
        data, stats = {}, {}
        for enc in ("imagenet", "finetuned"):
            data[enc], stats[enc] = load_data(cfg, enc, cfg["search"]["seed"], device,
                                              splits=("train", "val"))
        res = json.loads(dst.read_text(encoding="utf-8")) if a.family and dst.exists() else {}
        for f in a.family or cfg["search"]["families"]:
            res[f] = search(cfg, f, data, stats, device, rec.info)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(res, indent=2), encoding="utf-8")
        plots(res, cfg.report("plots/t5"))
        rec.outputs(dst)
        rec.stats(**{f: round(r["best_val_auc"], 4) for f, r in res.items()})


if __name__ == "__main__":
    main()
