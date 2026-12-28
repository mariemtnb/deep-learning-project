"""Modèle servi : deux graphes ONNX + calibration. NumPy et onnxruntime seulement.

Un paquet (dossier) contient :
  encoder.onnx     image (B,1,224,224) dans [0,1] -> carte (B,1024,7,7) et vecteur (B,1024)
  head.onnx        vecteur, clinique (B,4), masques -> 14 logits
  calibration.json calibration de Platt, seuils, prévalences, modèle « au moins une anomalie »
  reference.npz    référence pour la dérive et la détection d'images hors domaine
  meta.json        version des données, commit Git, métriques, hyperparamètres
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from src.preprocessing.model_input import image_array, tabular_array

FILES = ("encoder.onnx", "head.onnx", "calibration.json", "reference.npz", "meta.json")


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -40, 40)))


def _session(path: Path, providers=None) -> ort.InferenceSession:
    o = ort.SessionOptions()
    o.log_severity_level = 3
    return ort.InferenceSession(str(path), o, providers=providers or ["CPUExecutionProvider"])

UNDETERMINED = "Undetermined"


class ServedModel:
    def __init__(self, folder: Path | str, version: str = "local"):
        folder = Path(folder)
        self.folder, self.version = folder, str(version)
        self.encoder = _session(folder / "encoder.onnx")
        self.head = _session(folder / "head.onnx")
        self.cal = json.loads((folder / "calibration.json").read_text(encoding="utf-8"))
        self.meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        self.ref = dict(np.load(folder / "reference.npz"))
        self.classes: list[str] = self.meta["classes"]
        self.size: int = self.meta["image_size"]
        self.a, self.b = np.array(self.cal["a"]), np.array(self.cal["b"])
        self.thresholds = np.array(self.cal["thresholds"])

    # ---- étapes -----------------------------------------------------------
    def encode(self, gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """gray : (B, H, W) dans [0, 1]."""
        fmap, vec = self.encoder.run(None, {"image": gray[:, None].astype(np.float32)})
        return fmap, vec

    def logits(self, vec, tab, m_img, m_tab) -> np.ndarray:
        n = len(tab)
        return self.head.run(None, {
            "vector": np.asarray(vec, np.float32), "tabular": np.asarray(tab, np.float32),
            "mask_image": np.broadcast_to(np.float32(m_img), (n,)).copy(),
            "mask_tabular": np.broadcast_to(np.float32(m_tab), (n,)).copy()})[0]

    def calibrate(self, z: np.ndarray) -> np.ndarray:
        return sigmoid(self.a * z + self.b)

    def any_finding(self, z: np.ndarray) -> np.ndarray:
        c = self.cal["any_finding"]
        return sigmoid((self.a * z + self.b) @ np.array(c["coef"]) + c["intercept"])

    def domain_distance(self, vec: np.ndarray) -> np.ndarray:
        """Distance au domaine d'entraînement, 1 = seuil (99,5e centile de la validation)."""
        r = self.ref
        c = (vec - r["pca_mean"]) @ r["pca_components"].T
        res = np.linalg.norm(vec - r["pca_mean"] - c @ r["pca_components"], axis=1)
        maha = np.sqrt(((c / r["pca_std"]) ** 2).mean(1))
        return np.maximum(maha / r["maha_limit"], res / r["residual_limit"])

    # ---- prédiction -------------------------------------------------------
    def predict(self, image=None, clinical: dict | None = None) -> dict:
        """image : chemin ou objet fichier. clinical : {age, sex, view, followup}."""
        if image is None and clinical is None:
            raise ValueError("au moins une modalité est nécessaire")
        t0 = time.perf_counter()
        warnings, distance = [], None
        fmap, vec = None, np.zeros((1, self.meta["vector_dim"]), np.float32)
        if image is not None:
            fmap, vec = self.encode(image_array(image, self.size)[None])
            distance = float(self.domain_distance(vec)[0])
            if distance > 1:
                warnings.append("out_of_domain")
        tab = np.zeros((1, 4), np.float32)
        if clinical is not None:
            tab = tabular_array([clinical["age"]], [clinical["sex"] == "M"],
                                [clinical["view"] == "AP"], [clinical["followup"]])
        m = (float(image is not None), float(clinical is not None))
        z = self.logits(vec, tab, *m)
        p, anyf = self.calibrate(z)[0], float(self.any_finding(z)[0])
        if image is None:
            warnings.append("image_missing")
        # Décision : la pathologie qui dépasse le plus son seuil, sinon « aucune anomalie ».
        ratio = p / self.thresholds
        k = int(np.argmax(ratio))
        finding = ratio[k] >= 1
        name, conf = (self.classes[k], float(p[k])) if finding else ("No Finding", 1 - anyf)
        if image is None:
            # Sans radio, l'AUC de test tombe à 0,52 (reports/t5/robustness.json) : on ne conclut pas.
            name, conf, ratio = UNDETERMINED, 0.0, np.zeros_like(ratio)
        return {"prediction": name, "confidence": conf,
                "any_finding": anyf,
                "findings": [{"name": c, "probability": float(p[i]),
                              "threshold": float(self.thresholds[i]),
                              "prevalence": float(self.cal["prevalence"][i]),
                              "flagged": bool(ratio[i] >= 1)} for i, c in enumerate(self.classes)],
                "modalities_used": [n for n, v in zip(("image", "clinical"), m, strict=True) if v],
                "missing_modalities": [n for n, v in zip(("image", "clinical"), m, strict=True)
                                       if not v],
                "domain_distance": distance, "warnings": warnings,
                "latency_ms": round(1000 * (time.perf_counter() - t0), 1),
                "_state": {"fmap": fmap, "vec": vec, "tab": tab, "mask": m, "p": p, "z": z}}

    # ---- explication ------------------------------------------------------
    def explain(self, state: dict, k: int) -> dict:
        vec, tab, (mi, mt) = state["vec"], state["tab"], state["mask"]
        combos = np.array([(0, 0), (1, 0), (0, 1), (1, 1)], np.float32) * (mi, mt)
        z = self.logits(np.repeat(vec, 4, 0), np.repeat(tab, 4, 0), combos[:, 0], combos[:, 1])
        s = (self.a * z + self.b)[:, k]                         # logits calibrés
        out = {"modalities": {"image": float(((s[1] - s[0]) + (s[3] - s[2])) / 2),
                              "clinical": float(((s[2] - s[0]) + (s[3] - s[1])) / 2)},
               "heatmap": None, "clinical": None}
        if mi:
            cam = self.grad_cam(state["fmap"], vec, tab, mt, k)
            out["heatmap"] = np.round(cam / max(cam.max(), 1e-9), 4).tolist()
        if mt:
            out["clinical"] = self.clinical_shapley(vec, tab, mi, k)
        return out

    def grad_cam(self, fmap, vec, tab, m_tab, k, eps: float = 1e-2) -> np.ndarray:
        """Grad-CAM. La tête est petite : son gradient par rapport au vecteur image est pris
        par différences centrées, sans avoir besoin de torch dans le service."""
        d = vec.shape[1]
        x = np.repeat(vec, 2 * d, 0)
        i = np.arange(d)
        x[i, i] += eps
        x[d + i, i] -= eps
        z = self.logits(x, np.repeat(tab, 2 * d, 0), 1.0, m_tab)[:, k].astype(np.float64)
        w = (z[:d] - z[d:]) / (2 * eps)
        return np.maximum(np.tensordot(w, fmap[0].astype(np.float64), 1), 0)

    def clinical_shapley(self, vec, tab, m_img, k) -> dict:
        """Shapley exact des 4 variables ; variable retirée = valeurs de patients de référence."""
        from itertools import combinations
        from math import factorial
        bg = self.ref["tabular_background"]
        subs = [s for n in range(5) for s in combinations(range(4), n)]
        x = np.concatenate([np.where(np.isin(np.arange(4), s), tab, bg) for s in subs])
        z = (self.a * self.logits(np.repeat(vec, len(x), 0), x, m_img, 1.0) + self.b)[:, k]
        v = dict(zip(subs, z.reshape(len(subs), -1).mean(1), strict=True))
        phi = {}
        for j, name in enumerate(("age", "sex", "view", "followup")):
            phi[name] = float(sum(factorial(len(s)) * factorial(3 - len(s)) / 24
                                  * (v[tuple(sorted((*s, j)))] - v[s]) for s in subs if j not in s))
        return phi
