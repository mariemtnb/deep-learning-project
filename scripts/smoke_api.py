"""Test d'une API déployée, sans dépendance : python scripts/smoke_api.py [URL]"""
import json
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path

URL = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")
IMG = Path(__file__).resolve().parents[1] / "app" / "web" / "public" / "examples" / "effusion.png"


def post(path, fields, image=None):
    b = uuid.uuid4().hex
    body = b"".join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
                    for k, v in fields.items())
    if image:
        body += (f'--{b}\r\nContent-Disposition: form-data; name="image"; filename="x.png"\r\n'
                 "Content-Type: image/png\r\n\r\n").encode() + image + b"\r\n"
    req = urllib.request.Request(URL + path, body + f"--{b}--\r\n".encode(), {
        "Content-Type": f"multipart/form-data; boundary={b}"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status, json.load(r)
    except urllib.error.HTTPError as e:
        return e.code, json.load(e)


with urllib.request.urlopen(URL + "/health", timeout=30) as r:
    h = json.load(r)
assert h["status"] == "ok", h
clinical = {"age": 56, "sex": "F", "view": "AP", "followup": 23}
code, full = post("/predict", clinical, IMG.read_bytes())
assert code == 200 and full["missing_modalities"] == [], full
code, img = post("/predict", {}, IMG.read_bytes())
assert code == 200 and img["missing_modalities"] == ["clinical"], img
code, err = post("/predict", {"age": 999, "sex": "F", "view": "AP"})
assert code == 422, err
code, exp = post("/explain", {**clinical, "finding": "Effusion"}, IMG.read_bytes())
assert code == 200 and len(exp["heatmap"]) == 7, exp
print(f"API OK : version {h['model_version']}, {full['prediction']} "
      f"({full['confidence']:.2f}), {full['latency_ms']} ms")
