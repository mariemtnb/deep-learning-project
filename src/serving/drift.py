"""Dérive du modèle en production, modalité par modalité (Tâche 6, partie D.2).

  image       MMD (noyau RBF) entre les vecteurs image de la fenêtre et la référence
  clinique    PSI de l'âge, du sexe, de la vue et du suivi
  prédictions PSI de la probabilité maximale ; part de chaque diagnostic
  service     part de modalités manquantes, part d'erreurs

Les seuils ne sont pas des valeurs « usuelles » : pour chaque statistique on tire 500
fenêtres saines dans la référence et on prend le quantile 1 − taux de fausse alerte.
Un PSI de 0,25 n'a pas le même sens sur 200 requêtes que sur 100 000 lignes.
"""
from __future__ import annotations

import json

import numpy as np

from src.serving.store import age_band, followup_band

AGE_ORDER = ["0-18", "19-30", "31-45", "46-60", "61-75", "76+"]
PROB_EDGES = np.array([0, .1, .2, .3, .4, .5, .65, 1.0001])


def psi(ref: np.ndarray, cur: np.ndarray) -> float:
    r = np.clip(ref / max(ref.sum(), 1), 1e-3, None)
    q = np.clip(cur / max(cur.sum(), 1), 1e-3, None)
    return float(((q - r) * np.log(q / r)).sum())


def _k(a, b, gamma):
    d = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
    return np.exp(-gamma * np.maximum(d, 0))


class DriftMonitor:
    def __init__(self, ref: dict, false_alarm: float = 0.01, n_null: int = 500):
        self.emb = ref["embedding_sample"].astype(np.float64)
        half = len(self.emb) // 2
        self.base, self.pool = self.emb[:half], np.arange(half, len(self.emb))
        d = ((self.base[:200, None] - self.base[None, :200]) ** 2).sum(-1)
        med = np.median(d[d > 0]) if (d > 0).any() else 1.0
        self.gamma = 1 / med
        self.kbb = _k(self.base, self.base, self.gamma).mean()
        from src.preprocessing.model_input import AGE_MEAN, AGE_STD
        t = ref["tabular_sample"]
        age = np.round(t[:, 0] * AGE_STD + AGE_MEAN)
        fol = np.round(np.expm1(t[:, 3]))
        self.cat = {"age": np.array([age_band(a) for a in age]),
                    "sex": np.where(t[:, 1] > .5, "M", "F"),
                    "view": np.where(t[:, 2] > .5, "AP", "PA"),
                    "followup": np.array([followup_band(f) for f in fol])}
        self.levels = {"age": AGE_ORDER, "sex": ["F", "M"], "view": ["AP", "PA"],
                       "followup": ["0", "1-9", "10+"]}
        self.pmax = ref["probability_sample"].max(1)
        self.fa, self.n_null = false_alarm, n_null
        self._limits: dict[int, dict] = {}

    def mmd(self, x: np.ndarray) -> float:
        """MMD² biaisé : moyenne des noyaux dans et entre les échantillons."""
        x = np.asarray(x, np.float64)
        return float(_k(x, x, self.gamma).mean() + self.kbb
                     - 2 * _k(x, self.base, self.gamma).mean())

    def _count(self, name, values):
        return np.array([(values == lv).sum() for lv in self.levels[name]], float)

    def statistics(self, emb, cat: dict, pmax) -> dict:
        s = {}
        if emb is not None and len(emb) >= 10:
            s["image_mmd"] = self.mmd(emb)
        for n, v in cat.items():
            if len(v) >= 10:
                s[f"{n}_psi"] = psi(self._count(n, self.cat[n]), self._count(n, np.asarray(v)))
        if len(pmax) >= 10:
            s["prediction_psi"] = psi(np.histogram(self.pmax, PROB_EDGES)[0].astype(float),
                                      np.histogram(pmax, PROB_EDGES)[0].astype(float))
        return s

    def limits(self, n: int) -> dict:
        """Seuils pour une fenêtre de n requêtes (arrondi à la dizaine, mis en cache)."""
        n = max(10, int(round(n, -1)))
        if n not in self._limits:
            g = np.random.default_rng(0)
            acc: dict[str, list] = {}
            for _ in range(self.n_null):
                i = g.choice(self.pool, n, replace=n > len(self.pool))
                for k, v in self.statistics(self.emb[i], {q: c[i] for q, c in self.cat.items()},
                                            self.pmax[i]).items():
                    acc.setdefault(k, []).append(v)
            self._limits[n] = {k: float(np.quantile(v, 1 - self.fa)) for k, v in acc.items()}
        return self._limits[n]

    def report(self, rows: list[dict], classes: list[str], mcfg: dict) -> dict:
        """rows : lignes de la table `requests`, de la plus ancienne à la plus récente."""
        ok = [r for r in rows if r["status"] == 200]
        out = {"n": len(rows), "ready": len(ok) >= mcfg["min_window"], "checks": [],
               "alert": False}
        if not rows:
            return out
        out["from"], out["to"] = rows[0]["ts"], rows[-1]["ts"]
        emb = [np.frombuffer(r["embedding"], np.float32) for r in ok if r["embedding"]]
        cl = [r for r in ok if r["has_clinical"]]
        prob = np.array([np.frombuffer(r["probabilities"], np.float32) for r in ok]) \
            if ok else np.zeros((0, len(classes)))

        def rate(name, v, lim):
            out["checks"].append({"name": name, "value": float(v), "limit": lim,
                                  "alert": bool(out["ready"] and v > lim)})
        if ok:
            s = self.statistics(np.array(emb) if emb else None,
                                {"age": [r["age_band"] for r in cl], "sex": [r["sex"] for r in cl],
                                 "view": [r["view"] for r in cl],
                                 "followup": [r["followup_band"] for r in cl]}, prob.max(1))
            for k, v in s.items():
                n = len(emb) if k == "image_mmd" else len(ok) if k == "prediction_psi" else len(cl)
                rate(k, v, self.limits(n)[k])
            rate("missing_image_rate", 1 - len(emb) / len(ok), mcfg["missing_rate_alert"])
            rate("missing_clinical_rate", 1 - len(cl) / len(ok), mcfg["missing_rate_alert"])
            pred = [r["prediction"] for r in ok]
            out["predictions"] = {c: pred.count(c) for c in ["No Finding", *classes]
                                  if c in pred}
            out["mean_confidence"] = float(np.mean([r["confidence"] for r in ok]))
        rate("error_rate", 1 - len(ok) / len(rows), mcfg["error_rate_alert"])
        fb = [(p, set(json.loads(r["feedback"]))) for p, r in zip(prob, ok, strict=True)
              if r["feedback"] is not None]
        if fb:
            y = np.array([[c in lb for c in classes] for _, lb in fb])
            p = np.array([q for q, _ in fb])
            out["feedback"] = {"n": len(fb), "auc": _micro_auc(y, p)}
        out["alert"] = any(q["alert"] for q in out["checks"])
        return out


def _micro_auc(y, p) -> float | None:
    from scipy.stats import rankdata
    y, p = y.ravel(), p.ravel()
    n1 = int(y.sum())
    n0 = len(y) - n1
    if not n1 or not n0:
        return None
    return float((rankdata(p)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
