"""Latence et débit de l'API sous charge légère : python scripts/load_test.py [URL] [requêtes]

Mesure p50 / p95 pour 1, 4 et 8 clients simultanés. Écrit reports/t6/load.json.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
URL = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 120
IMAGES = [p.read_bytes() for p in sorted((ROOT / "app/web/public/examples").glob("*.png"))]
DATA = {"age": 56, "sex": "F", "view": "AP", "followup": 2}


def call(i, path="/predict"):
    t = time.perf_counter()
    r = requests.post(URL + path, files={"image": ("x.png", IMAGES[i % len(IMAGES)], "image/png")},
                      data=DATA if path == "/predict" else {**DATA, "finding": "Effusion"},
                      timeout=60)
    r.raise_for_status()
    return 1000 * (time.perf_counter() - t)


for i in range(5):
    call(i)
out = {"requests": N, "predict": {}}
for c in (1, 4, 8):
    t0 = time.perf_counter()
    with ThreadPoolExecutor(c) as ex:
        ms = list(ex.map(call, range(N)))
    out["predict"][str(c)] = {"p50_ms": float(np.percentile(ms, 50)),
                              "p95_ms": float(np.percentile(ms, 95)),
                              "req_per_s": N / (time.perf_counter() - t0)}
ms = [call(i, "/explain") for i in range(20)]
out["explain"] = {"p50_ms": float(np.percentile(ms, 50)), "p95_ms": float(np.percentile(ms, 95))}
p = ROOT / "reports" / "t6" / "load.json"
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
