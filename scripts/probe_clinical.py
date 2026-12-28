"""La radio contient-elle déjà les données cliniques ? python scripts/probe_clinical.py

Sonde linéaire : prédire sexe, vue, âge et suivi à partir du vecteur image, apprise sur
12 000 radios du train et mesurée sur 12 000 radios du test. Écrit reports/t5/probe.json.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.metrics import r2_score, roc_auc_score  # noqa: E402

from src.common.config import ROOT, load_config  # noqa: E402
from src.heads import table  # noqa: E402

cfg = load_config()
df = table(cfg)
r = np.random.default_rng(0)
split = df["split"].to_numpy()
tr, te = (np.sort(r.choice(np.flatnonzero(split == s), 12000, replace=False)) for s in ("train", "test"))
v = np.load(cfg.path("features_ft") / "seed0" / "image_clean.npy", mmap_mode="r")
assert len(v) == len(df), (v.shape, len(df))
a, b = np.asarray(v[tr], np.float32), np.asarray(v[te], np.float32)
m, s = a.mean(0), a.std(0) + 1e-6
a, b = (a - m) / s, (b - m) / s
out = {"n_train": len(tr), "n_test": len(te)}
for name, y in (("sexe", (df["gender"] == "M").to_numpy()), ("vue", (df["view"] == "AP").to_numpy())):
    clf = LogisticRegression(C=.01, max_iter=300).fit(a, y[tr])
    out[name] = {"auc": float(roc_auc_score(y[te], clf.decision_function(b)))}
for name, y in (("age", df["age_clean"].to_numpy(float)), ("suivi", np.log1p(df["followup"].to_numpy(float)))):
    p = Ridge(alpha=1000).fit(a, y[tr]).predict(b)
    out[name] = {"r2": float(r2_score(y[te], p)), "corr": float(np.corrcoef(y[te], p)[0, 1]),
                 "mae": float(np.abs(y[te] - p).mean())}
(ROOT / "reports/t5/probe.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
