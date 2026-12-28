"""Boucle de réentraînement champion / challenger (Tâche 6, partie D.3).

    python -m src.retrain now [--auto-promote]     # une fois, au premier plan
    python -m src.retrain once                     # traite la tâche en attente (lancé par l'API)
    python -m src.retrain worker                   # boucle, pour le conteneur « trainer »

nouvelles radios étiquetées -> vecteurs (encodeur du champion) -> ajout au train ->
nouvelle tête, mêmes hyperparamètres -> calibration sur la validation -> comparaison au
champion sur le jeu de référence (test officiel NIH) -> promotion si les critères passent.

L'encodeur n'est pas réentraîné ici : quelques radios ne justifient pas 5 époques sur
78 000 images. Pour cela : `python -m src.finetune train`, puis `dvc repro select`.
"""
from __future__ import annotations

import argparse
import time
import traceback

import numpy as np
import torch

from src.common.config import Config, load_config
from src.evaluation.common import bootstrap_auc, ci
from src.heads import Split, load_data, logits, sigmoid, table, train_head
from src.packaging import calibration, reference, summary, write_package
from src.serving import registry
from src.serving.model import ServedModel
from src.serving.store import Store
from src.train import get_device


def add_xrays(split: Split, xr: list[dict], classes: list[str], weight: float):
    """Ajoute les nouvelles radios au train ; renvoie aussi les poids de tirage."""
    from src.preprocessing.model_input import tabular_array
    dev = split.y.device
    if not xr:
        return split, None
    v = torch.from_numpy(np.stack([np.frombuffer(x["vector"], np.float32) for x in xr]).copy())
    v = v.to(dev, split.img.dtype)
    t = torch.from_numpy(tabular_array([x["age"] for x in xr], [x["sex"] == "M" for x in xr],
                                       [x["view"] == "AP" for x in xr],
                                       [x["followup"] for x in xr])).to(dev)
    y = np.array([[float(c in x["labels"]) for c in classes] for x in xr], np.float32)
    w = torch.ones(len(split.y) + len(xr), device=dev)
    w[len(split.y):] = weight
    return Split(torch.cat([split.img, v]), torch.cat([split.aug, v]),
                 torch.cat([split.tab, t]), torch.cat([split.y, torch.from_numpy(y).to(dev)]),
                 np.concatenate([split.y_np, y]), split.rows), w


def decide(champ: dict, chall: dict, r: dict) -> tuple[bool, list[dict]]:
    """Critères de promotion : non-infériorité globale, par pathologie, et calibration."""
    d = chall["auc"] - champ["auc"]
    per = {k: chall["auc_per_class"][k] - v for k, v in champ["auc_per_class"].items()
           if v is not None and chall["auc_per_class"][k] is not None}
    worst = min(per, key=per.get)
    rules = [{"rule": "Macro AUC", "value": d, "limit": -r["max_auc_loss"],
              "ok": d >= -r["max_auc_loss"]},
             {"rule": f"Worst finding ({worst})", "value": per[worst],
              "limit": -r["max_class_loss"], "ok": per[worst] >= -r["max_class_loss"]},
             {"rule": "Calibration error", "value": chall["ece"], "limit": champ["ece"] + 0.01,
              "ok": chall["ece"] <= champ["ece"] + 0.01}]
    return all(q["ok"] for q in rules), rules


def retrain(cfg: Config, params: dict, progress=lambda p, m: None) -> dict:
    r = cfg["retrain"]
    classes = cfg["preprocess"]["pathologies"]
    progress(.03, "Loading the current model")
    cv = registry.ensure_champion(cfg)
    pkg = registry.fetch(cfg, cv)
    champ = ServedModel(pkg, cv)
    head = champ.meta["head"]
    device = get_device(cfg["train"]["device"])
    store = Store(cfg.path("service"))
    xr = [x for x in store.xrays(with_vector=True) if x["vector"]]
    seed, enc = champ.meta["seed"], champ.meta["encoder"]
    progress(.08, "Loading the training vectors")
    try:
        data, stats = load_data(cfg, enc, seed, device)
    except FileNotFoundError as e:
        raise RuntimeError("The training vectors are not on this machine. Run `dvc pull` (or "
                           "rebuild them with `dvc repro`) before retraining.") from e
    base = data["train"]
    data["train"], w = add_xrays(base, xr, classes,
                                 float(params.get("weight", r["new_image_weight"])))
    n_ep = head["hparams"]["epochs"]
    progress(.12, f"Training on {len(data['train'].y):,} X-rays ({len(xr)} added)")
    fit = train_head(data, stats, head["model_cfg"], head["hparams"], seed, device,
                     on_epoch=lambda e, a: progress(.12 + .6 * (e + 1) / n_ep,
                                                    f"Epoch {e + 1}, validation AUC {a:.4f}"),
                     sample_weight=w)
    progress(.75, "Calibrating and comparing with the current model")
    va, te = data["val"], data["test"]
    zv, zt = (logits(fit["model"], s.img, s.tab) for s in (va, te))
    cal = calibration(zv, va.y_np)
    new = summary(te.y_np, zt, cal, classes)

    def by_batch(s):
        return np.concatenate([champ.logits(s.img[i:i + 4096].float().cpu().numpy(),
                                            s.tab[i:i + 4096].cpu().numpy(), 1., 1.)
                               for i in range(0, len(s.tab), 4096)])
    z_old = by_batch(te)
    old = summary(te.y_np, z_old, champ.cal, classes)
    groups = table(cfg).iloc[te.rows]["patient_id"].to_numpy()
    dr = bootstrap_auc(te.y_np, {"new": sigmoid(zt), "old": sigmoid(z_old)}, groups,
                       r["n_boot"], cfg["seed"])
    diff_ci = ci(np.nanmean(dr["new"], 1) - np.nanmean(dr["old"], 1))
    passed, rules = decide(old, new, r)
    effect = effect_on_new(xr, classes, champ, fit["model"], cal, device)

    progress(.9, "Registering the new version")
    ref = reference(va.img.float().cpu().numpy(), va.tab.cpu().numpy(),
                    sigmoid(np.array(cal["a"]) * zv + cal["b"]), cfg["seed"])
    dst = cfg.path("model_cache") / f"challenger-{int(time.time())}"
    write_package(dst, cfg, fit["model"], pkg / "encoder.onnx", cal, ref, {
        "family": champ.meta["family"], "seed": seed, "encoder": enc, "origin": "retraining",
        "head": head, "metrics": new, "n_train": len(data["train"].y), "n_added": len(xr),
        "parent_version": cv})
    auto = bool(params.get("auto_promote", False))
    v = registry.register(cfg, dst, {"reference_auc": new["auc"], "reference_ece": new["ece"]},
                          {"origin": "retraining", "parent": cv, "n_added": len(xr),
                           "criteria_passed": passed},
                          registry.CHAMPION if auto and passed else registry.CHALLENGER)
    for x in xr:
        if not x["used_in"]:
            store.update_xray(x["id"], used_in=v)
    progress(1, "Done")
    return {"champion": cv, "challenger": v, "n_added": len(xr), "champion_auc": old["auc"],
            "challenger_auc": new["auc"], "diff_ci95": diff_ci, "passed": passed, "rules": rules,
            "promoted": auto and passed, "best_val_auc": fit["best_val_auc"],
            "epochs": len(fit["history"]), "effect_on_new": effect,
            "auc_per_class": {k: [old["auc_per_class"][k], new["auc_per_class"][k]]
                              for k in classes}}


def effect_on_new(xr, classes, champ, model, cal, device) -> list[dict]:
    """Probabilité des étiquettes données par l'utilisateur, avant et après."""
    from src.preprocessing.model_input import tabular_array
    out = []
    for x in xr[:20]:
        v = np.frombuffer(x["vector"], np.float32)[None]
        t = tabular_array([x["age"]], [x["sex"] == "M"], [x["view"] == "AP"], [x["followup"]])
        a = champ.calibrate(champ.logits(v, t, 1., 1.))[0]
        z = logits(model.to(device), torch.from_numpy(v.copy()).to(device),
                   torch.from_numpy(t).to(device))
        b = sigmoid(np.array(cal["a"]) * z + cal["b"])[0]
        out.append({"id": x["id"], "filename": x["filename"],
                    "labels": [{"name": c, "before": float(a[classes.index(c)]),
                                "after": float(b[classes.index(c)])} for c in x["labels"]]})
    return out


def run_job(cfg: Config, store: Store, job: dict) -> None:
    def progress(p, m):
        store.update_job(job["id"], progress=p, message=m)
    try:
        if job["kind"] == "retrain":
            res = retrain(cfg, job["params"], progress)
        elif job["kind"] == "drift":
            from src.drift_scenario import simulate
            res = simulate(cfg, store, progress)
        else:
            raise ValueError(f"unknown job: {job['kind']}")
        store.update_job(job["id"], status="done", finished=time.time(), progress=1,
                         message="Done", result=res)
    except Exception as e:
        traceback.print_exc()
        store.update_job(job["id"], status="failed", finished=time.time(), message=str(e))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["now", "once", "worker"])
    ap.add_argument("--auto-promote", action="store_true")
    ap.add_argument("--config", default="configs/params.yaml")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    store = Store(cfg.path("service"))
    if a.mode == "now":
        if not store.create_job("retrain", {"auto_promote": a.auto_promote}):
            raise SystemExit("une tâche est déjà en cours")
    while True:
        job = store.claim_job()
        if job:
            run_job(cfg, store, job)
        if a.mode != "worker":
            if a.mode == "now":
                j = store.jobs(1)[0]
                print(j["status"], j["message"], j["result"])
            break
        if not job:
            time.sleep(2)


if __name__ == "__main__":
    main()
