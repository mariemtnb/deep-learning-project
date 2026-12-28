"""Étape `select` : choix du modèle final, export ONNX, registre MLflow (Partie F).

Critères, fixés avant de regarder les résultats :
  0. exigence de la Tâche 6 : accepter une modalité absente (les unimodaux sont exclus) ;
  1. AUC de VALIDATION à moins d'un écart-type (graines) de la meilleure ;
  2. parmi eux, meilleure AUC de validation avec 50 % de modalités manquantes, à 0,002 près ;
  3. à égalité, le moins de paramètres.
Latence et taille sont mesurées pour tous et doivent rester sous 1 s (CPU, p95).
La graine déployée est celle de meilleure AUC de validation. Le test ne sert qu'à publier.

Sorties : reports/t5/selection.json, deploy/champion/, version « champion » du registre
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from src.common.config import ROOT, load_config
from src.common.tracking import stage_run
from src.evaluation import common as c
from src.finetune import cache_path
from src.heads import load_data, macro_auc, table
from src.models.multimodal import count_parameters
from src.packaging import calibration, export_encoder, reference, summary, write_package
from src.serving import registry
from src.serving.model import ServedModel
from src.train import get_device

FUSIONS = ("late", "concat", "film_gate")


def latency(fn, n: int = 60) -> dict:
    fn()
    t = []
    for _ in range(n):
        s = time.perf_counter()
        fn()
        t.append(1000 * (time.perf_counter() - s))
    return {"p50_ms": float(np.percentile(t, 50)), "p95_ms": float(np.percentile(t, 95))}


def quantize(src, dst, imgs) -> None:
    """Quantification statique int8 (QDQ), calibrée sur des images de validation."""
    from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"image": x[None, None].astype(np.float32) / 255} for x in imgs])

        def get_next(self):
            return next(self.it, None)
    pre = dst.with_suffix(".pre.onnx")
    quant_pre_process(str(src), str(pre), skip_symbolic_shape=True)
    quantize_static(str(pre), str(dst), Reader(), per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    pre.unlink()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/params.yaml")
    cfg = load_config(ap.parse_args(argv).config)
    seeds = cfg["evaluation"]["seeds"]
    with stage_run("select", cfg) as rec:
        device = get_device(cfg["train"]["device"])
        prot = json.loads(cfg.report("t5/protocol.json").read_text(encoding="utf-8"))["families"]
        cand = {}
        for f in FUSIONS:
            miss = []
            for s in seeds:
                m, ck = c.load_t5(cfg, f, s, device)
                v = load_data(cfg, ck["encoder"], s, device, splits=("val",))[0]["val"]
                g = torch.Generator(device).manual_seed(s)
                for which in ("image", "tabular"):
                    mk = (torch.rand(len(v.y), device=device, generator=g) >= .5).float()
                    miss.append(macro_auc(v.y_np, c.logits(
                        m, v.img, v.tab, mk if which == "image" else None,
                        mk if which == "tabular" else None)))
            va = prot[f]["val_auc"]
            cand[f] = {"val_auc": float(np.mean(va)),
                       "val_std": float(np.std(va, ddof=1)) if len(va) > 1 else 0.0,
                       "val_auc_missing50": float(np.mean(miss)), "encoder": ck["encoder"],
                       "head_params": count_parameters(m)["total"]}
        best = max(cand.values(), key=lambda q: np.nan_to_num(q["val_auc"]))
        ok = [f for f, q in cand.items()
              if not q["val_auc"] < best["val_auc"] - best["val_std"]]
        top = max(cand[f]["val_auc_missing50"] for f in ok)
        ok2 = [f for f in ok if not cand[f]["val_auc_missing50"] < top - 0.002]
        fam = min(ok2, key=lambda f: cand[f]["head_params"])
        seed = seeds[int(np.argmax(np.nan_to_num(prot[fam]["val_auc"])))]
        rec.info(f"critère 1 : {ok} ; critère 2 : {ok2} ; choix : {fam}, graine {seed}")

        # Paquet du modèle retenu
        head, ck = c.load_t5(cfg, fam, seed, device)
        data, _ = load_data(cfg, ck["encoder"], seed, device, splits=("val", "test"))
        v, t = data["val"], data["test"]
        zv, zt = c.logits(head, v.img, v.tab), c.logits(head, t.img, t.tab)
        cal = calibration(zv, v.y_np)
        enc = c.load_encoder(cfg, ck["encoder"], seed, device)
        work = cfg.path("model_cache") / "build"
        work.mkdir(parents=True, exist_ok=True)
        export_encoder(enc, cfg["features"]["image_size"], work / "encoder.onnx")
        ref = reference(v.img.float().cpu().numpy(), v.tab.cpu().numpy(),
                        c.sigmoid(np.array(cal["a"]) * zv + cal["b"]), cfg["seed"])
        met = summary(t.y_np, zt, cal, cfg["preprocess"]["pathologies"])
        dst = ROOT / cfg["deployment"]["bundle"]
        write_package(dst, cfg, head, work / "encoder.onnx", cal, ref, {
            "family": fam, "seed": seed, "encoder": ck["encoder"], "origin": "tache5",
            "head": {"model_cfg": ck["model_cfg"], "hparams": ck["hparams"]},
            "metrics": met, "n_train": int((table(cfg)["split"] == "train").sum()),
            "n_added": 0})

        # Non-régression ONNX / PyTorch, latence, taille
        served = ServedModel(dst)
        imgs = np.load(cache_path(cfg), mmap_mode="r")
        r = np.random.default_rng(0)
        pick = np.sort(r.choice(len(t.y), min(64, len(t.y)), replace=False))
        gray = imgs[t.rows[pick]].astype(np.float32) / 255
        vec = served.encode(gray)[1]
        zo = served.logits(vec, t.tab[pick].cpu().numpy(), 1.0, 1.0)
        diff = float(np.abs(zo - zt[pick]).max())
        x1, tab1 = gray[:1], t.tab[:1].cpu().numpy()
        lat = {"onnx_cpu": latency(lambda: served.logits(served.encode(x1)[1], tab1, 1., 1.))}
        enc = enc.to(device).eval()
        if device.type == "cuda":
            from src.finetune import to_input
            u = torch.from_numpy(imgs[t.rows[:1]]).to(device)

            def gpu():
                with torch.inference_mode():
                    head_gpu({"image": enc(to_input(u)).mean(2), "tabular": t.tab[:1]}, {})
                torch.cuda.synchronize()
            head_gpu = head.to(device).eval()
            lat["torch_gpu"] = latency(gpu)
        mb = {"encoder_fp32": (dst / "encoder.onnx").stat().st_size / 2**20,
              "head": (dst / "head.onnx").stat().st_size / 2**20}

        # Bonus : quantification int8, effet mesuré sur un échantillon du test
        q8 = work / "encoder_int8.onnx"
        va_rows = v.rows[r.permutation(len(v.rows))[:128]]
        quantize(dst / "encoder.onnx", q8, imgs[np.sort(va_rows)])
        from src.serving.model import _session
        sq = _session(q8)
        sub = np.sort(r.choice(len(t.y), min(4000, len(t.y)), replace=False))
        vq = np.concatenate([sq.run(["vector"], {"image": imgs[t.rows[sub[i:i + 64]]][:, None]
                                                 .astype(np.float32) / 255})[0]
                             for i in range(0, len(sub), 64)])
        zq = served.logits(vq, t.tab[sub].cpu().numpy(), 1.0, 1.0)
        quant = {"size_mb": q8.stat().st_size / 2**20, "n": len(sub),
                 "auc_fp32": macro_auc(t.y_np[sub], zt[sub]), "auc_int8": macro_auc(t.y_np[sub], zq),
                 **latency(lambda: sq.run(["vector"], {"image": x1[:, None]}))}

        version = registry.register(cfg, dst, {"reference_auc": met["auc"],
                                               "reference_ece": met["ece"]},
                                    {"origin": "tache5"}, registry.CHAMPION)
        out = c.write(cfg, "selection", {
            "candidates": cand, "kept_after_auc": ok, "kept_after_missing": ok2, "family": fam,
            "seed": seed, "metrics": met, "onnx_max_abs_diff": diff, "latency": lat,
            "size_mb": mb, "quantization": quant, "registry_version": version})
        rec.outputs(out, dst / "meta.json")
        rec.stats(family=fam, seed=seed, auc=round(met["auc"], 4), onnx_diff=round(diff, 5),
                  version=version)


if __name__ == "__main__":
    main()
