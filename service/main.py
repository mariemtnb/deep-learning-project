"""API du projet et site web (même serveur).

    uvicorn service.main:app            # ou start.bat, ou docker compose up

Points d'accès du modèle : POST /predict, POST /explain, GET /health, /model-info, /metrics.
Le reste (/api/…) sert les pages du site : radios, réentraînement, versions, surveillance.
"""
from __future__ import annotations

import hashlib
import io
import os
import subprocess
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlparse

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from PIL import Image
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field, ValidationError

from service import datasets
from src.common.config import ROOT, load_config
from src.serving import labels as label_rules
from src.serving import registry
from src.serving.drift import DriftMonitor
from src.serving.model import ServedModel
from src.serving.store import Store

CFG = load_config(os.environ.get("APP_CONFIG", ROOT / "configs" / "params.yaml"))
DEP, MON = CFG["deployment"], CFG["monitoring"]
CLASSES = CFG["preprocess"]["pathologies"]
DIST, OUT = ROOT / "app" / "web" / "dist", ROOT / "outputs"
MAX_BYTES = DEP["max_image_mb"] * 2**20
# "inline" : l'API lance le réentraînement elle-même ; "worker" : un autre conteneur s'en charge.
TRAINER = os.environ.get("TRAINER", "inline")

PROM = CollectorRegistry()
M_REQ = Counter("xray_requests_total", "Requêtes HTTP", ["route", "status"], registry=PROM)
M_LAT = Histogram("xray_request_seconds", "Durée des requêtes", ["route"], registry=PROM,
                  buckets=(.01, .025, .05, .1, .25, .5, 1, 2.5, 5, 10))
M_PRED = Counter("xray_predictions_total", "Diagnostics rendus", ["prediction"], registry=PROM)
M_MISS = Counter("xray_missing_modality_total", "Modalités absentes", ["modality"], registry=PROM)
M_CONF = Histogram("xray_confidence", "Confiance", registry=PROM,
                   buckets=[i / 10 for i in range(1, 11)])
M_VER = Gauge("xray_model_version", "Version du modèle servi", registry=PROM)
M_DRIFT = Gauge("xray_drift_ratio", "Statistique / seuil d'alerte", ["check"], registry=PROM)
M_CPU = Gauge("xray_process_cpu_percent", "CPU du processus", registry=PROM)
M_RAM = Gauge("xray_process_memory_bytes", "Mémoire du processus", registry=PROM)


class Engine:
    """Modèle en service ; remplacé d'un bloc quand l'alias « champion » change."""

    def __init__(self):
        self.model: ServedModel | None = None
        self.monitor: DriftMonitor | None = None
        self.error: str | None = None
        self.lock = threading.Lock()

    def refresh(self) -> None:
        with self.lock:
            try:
                v = registry.ensure_champion(CFG)
                if self.model is None or self.model.version != v:
                    m = ServedModel(registry.fetch(CFG, v), v)
                    self.monitor = DriftMonitor(m.ref, MON["false_alarm_rate"])
                    self.model = m
                    M_VER.set(int(v))
                self.error = None
            except Exception as e:
                self.error = f"{type(e).__name__}: {e}"
                print("chargement du modèle :", self.error, file=sys.stderr)

    def get(self) -> ServedModel:
        if self.model is None:
            raise HTTPException(503, f"The model is not loaded: {self.error or 'starting'}")
        return self.model


engine = Engine()
store = Store(CFG.path("service"))


def background() -> None:
    """Toutes les 15 s : suit l'alias champion, met à jour les jauges, purge le journal."""
    import psutil
    proc, last = psutil.Process(), 0.0
    while True:
        try:
            engine.refresh()
            M_CPU.set(proc.cpu_percent())
            M_RAM.set(proc.memory_info().rss)
            if engine.monitor:
                rows = store.requests("api", MON["window"])
                for c in engine.monitor.report(rows, CLASSES, MON)["checks"]:
                    M_DRIFT.labels(c["name"]).set(c["value"] / c["limit"] if c["limit"] else 0)
            if time.time() - last > 3600:
                store.purge(DEP["log_retention_days"])
                last = time.time()
        except Exception as e:
            print("surveillance :", e, file=sys.stderr)
        time.sleep(15)


@asynccontextmanager
async def lifespan(_):
    if TRAINER == "inline":
        store.fail_stale_jobs("The server was restarted during this job")
    engine.refresh()
    threading.Thread(target=background, daemon=True).start()
    yield


app = FastAPI(title="Chest X-ray multimodal API", version="1.0.0", lifespan=lifespan,
              description="Educational tool. Not a medical device.")
app.include_router(datasets.router)


@app.middleware("http")
async def guard(request: Request, call_next):
    # Un autre site ouvert dans le navigateur ne doit pas pouvoir écrire dans cette API.
    origin = request.headers.get("origin")
    if request.method not in ("GET", "HEAD", "OPTIONS") and origin \
            and urlparse(origin).netloc != request.headers.get("host"):
        return JSONResponse({"detail": "Cross-site request refused"}, 403)
    t0 = time.perf_counter()
    status = 500
    try:
        resp = await call_next(request)
        status = resp.status_code
        return resp
    finally:
        r = request.scope.get("route")
        route = getattr(r, "path", "other")
        M_REQ.labels(route, status).inc()
        M_LAT.labels(route).observe(time.perf_counter() - t0)


# --------------------------------------------------------------------------- #
# Entrées
# --------------------------------------------------------------------------- #
class Clinical(BaseModel):
    age: int = Field(ge=0, le=120)
    sex: Literal["M", "F"]
    view: Literal["AP", "PA"]
    followup: int = Field(0, ge=0, le=500)


Opt = Annotated[str | None, Form()]


def parse_clinical(age, sex, view, followup) -> dict | None:
    v = {k: x for k, x in (("age", age), ("sex", sex), ("view", view), ("followup", followup))
         if x not in (None, "")}
    if not v:
        return None
    missing = [k for k in ("age", "sex", "view") if k not in v]
    if missing:
        raise HTTPException(422, f"Clinical data is incomplete: {', '.join(missing)} missing. "
                                 "Give age, sex and view together, or none of them.")
    try:
        return Clinical(**v).model_dump()
    except ValidationError as e:
        raise HTTPException(422, "; ".join(f"{q['loc'][0]}: {q['msg']}" for q in e.errors())) from e


def read_image(file: UploadFile | None) -> bytes | None:
    if file is None or not file.filename:
        return None
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"The image is larger than {DEP['max_image_mb']} MB")
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.format not in ("PNG", "JPEG"):
                raise HTTPException(415, f"{im.format} images are not accepted. Use PNG or JPEG.")
            if im.width * im.height > DEP["max_image_pixels"]:
                raise HTTPException(413, "The image has too many pixels")
            if min(im.size) < 64:
                raise HTTPException(422, "The image is too small (at least 64 x 64 pixels)")
            im.load()
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(415, "This file is not a readable PNG or JPEG image") from e
    return data


def looks_coloured(data: bytes) -> bool:
    """Une radio est grise. Une photo en couleur est signalée même si son vecteur est banal."""
    with Image.open(io.BytesIO(data)) as im:
        a = np.asarray(im.convert("RGB").resize((64, 64)), np.int16)
    return bool((a.max(2) - a.min(2)).mean() > 12)


def run_model(image: bytes | None, clinical: dict | None) -> tuple[ServedModel, dict]:
    m = engine.get()
    if image is None and clinical is None:
        raise HTTPException(422, "Send an X-ray image, the clinical data, or both")
    r = m.predict(io.BytesIO(image) if image else None, clinical)
    if image and looks_coloured(image) and "out_of_domain" not in r["warnings"]:
        r["warnings"].append("out_of_domain")
    return m, r


# --------------------------------------------------------------------------- #
# Modèle
# --------------------------------------------------------------------------- #
@app.post("/predict")
def predict(image: Annotated[UploadFile | None, File()] = None, age: Opt = None, sex: Opt = None,
            view: Opt = None, followup: Opt = None):
    t0, rid = time.perf_counter(), uuid.uuid4().hex
    try:
        clinical = parse_clinical(age, sex, view, followup)
        data = read_image(image)
        m, r = run_model(data, clinical)
    except HTTPException as e:
        store.log_request(source="api", version=engine.model and engine.model.version,
                          clinical=None, has_image=image is not None, status=e.status_code,
                          latency_ms=1000 * (time.perf_counter() - t0))
        raise
    st = r.pop("_state")
    emb = None
    if data:
        ref = m.ref
        emb = ((st["vec"] - ref["pca_mean"]) @ ref["pca_components"].T / ref["pca_std"])[0]
    ms = 1000 * (time.perf_counter() - t0)
    store.log_request(source="api", version=m.version, clinical=clinical, has_image=bool(data),
                      result=r, embedding=emb, latency_ms=ms, rid=rid)
    M_PRED.labels(r["prediction"]).inc()
    if data:                                        # sans radio : pas de conclusion, pas de confiance
        M_CONF.observe(r["confidence"])
    for q in r["missing_modalities"]:
        M_MISS.labels(q).inc()
    return {"request_id": rid, **r, "latency_ms": round(ms, 1),
            "model_version": f"{DEP['model_name']}:{m.version}"}


@app.post("/explain")
def explain(finding: Annotated[str, Form()], image: Annotated[UploadFile | None, File()] = None,
            age: Opt = None, sex: Opt = None, view: Opt = None, followup: Opt = None):
    if finding not in CLASSES:
        raise HTTPException(422, f"Unknown finding. Use one of: {', '.join(CLASSES)}")
    m, r = run_model(read_image(image), parse_clinical(age, sex, view, followup))
    return {"finding": finding, "model_version": f"{DEP['model_name']}:{m.version}",
            "unit": "calibrated log-odds", **m.explain(r["_state"], CLASSES.index(finding))}


@app.get("/health")
def health():
    ok = engine.model is not None
    return JSONResponse({"status": "ok" if ok else "unavailable", "model_loaded": ok,
                         "model_version": engine.model.version if ok else None,
                         "error": engine.error}, 200 if ok else 503)


@app.get("/model-info")
def model_info():
    m = engine.get()
    k = ("family", "seed", "encoder", "origin", "trained_at", "git_commit", "data_md5", "n_train",
         "n_added", "metrics", "classes")
    return {"name": DEP["model_name"], "version": m.version, **{q: m.meta.get(q) for q in k},
            "thresholds": m.cal["thresholds"], "sensitivity": m.cal["sensitivity"],
            "specificity": m.cal["specificity"], "model_card": "/model-card"}


@app.get("/model-card", response_class=PlainTextResponse)
def model_card():
    return (ROOT / "docs" / "MODEL_CARD.md").read_text(encoding="utf-8")


@app.get("/metrics")
def metrics():
    return Response(generate_latest(PROM), media_type=CONTENT_TYPE_LATEST)


# --------------------------------------------------------------------------- #
# Surveillance
# --------------------------------------------------------------------------- #
class Feedback(BaseModel):
    request_id: str = Field(max_length=64)
    labels: list[str] = Field(max_length=14)


def check_labels(v: list[str]) -> list[str]:
    bad = [x for x in v if x not in CLASSES]
    if bad:
        raise HTTPException(422, f"Unknown finding: {', '.join(bad)}")
    return sorted(set(v))


@app.post("/api/feedback")
def feedback(body: Feedback):
    """Vrai diagnostic d'une prédiction passée : c'est ce qui permet de suivre l'AUC réelle."""
    if not store.feedback(body.request_id, check_labels(body.labels)):
        raise HTTPException(404, "This prediction is not in the log")
    return {"ok": True}


@app.get("/api/monitoring")
def monitoring():
    engine.get()
    rows = store.requests("api")
    lat = [r["latency_ms"] for r in rows[-1000:] if r["status"] == 200]
    days: dict[str, list] = {}
    for r in rows:
        days.setdefault(time.strftime("%Y-%m-%d", time.localtime(r["ts"])), []).append(r)
    return {"total": len(rows), "window": MON["window"], "min_window": MON["min_window"],
            "latency": {"p50": float(np.percentile(lat, 50)), "p95": float(np.percentile(lat, 95))}
            if lat else None,
            "days": [{"day": d, "requests": len(v),
                      "errors": sum(q["status"] != 200 for q in v),
                      "missing_image": sum(not q["has_image"] for q in v if q["status"] == 200),
                      "missing_clinical": sum(not q["has_clinical"] for q in v
                                              if q["status"] == 200)}
                     for d, v in sorted(days.items())[-30:]],
            "current": engine.monitor.report(rows[-MON["window"]:], CLASSES, MON),
            "recent": [{k: r[k] for k in ("id", "ts", "version", "has_image", "has_clinical",
                                          "age_band", "prediction", "confidence", "latency_ms",
                                          "status", "feedback")} for r in rows[-15:][::-1]]}


# --------------------------------------------------------------------------- #
# Nouvelles radios
# --------------------------------------------------------------------------- #
class XrayEdit(BaseModel):
    description: str | None = Field(None, max_length=4000)
    labels: list[str] | None = Field(None, max_length=14)


class Text(BaseModel):
    text: str = Field(max_length=4000)


@app.get("/api/xrays")
def xrays():
    return store.xrays()


@app.post("/api/xrays/suggest-labels")
def suggest_labels(body: Text):
    return {"labels": label_rules.suggest(body.text)}


@app.post("/api/xrays", status_code=201)
def add_xray(image: Annotated[UploadFile, File()], labels: Annotated[str, Form()] = "",
             normal: Annotated[bool, Form()] = False,
             description: Annotated[str, Form(max_length=4000)] = "",
             patient: Annotated[str, Form(max_length=60)] = "", age: Opt = None, sex: Opt = None,
             view: Opt = None, followup: Opt = None,
             force: Annotated[bool, Form()] = False):
    m = engine.get()
    clinical = parse_clinical(age, sex, view, followup)
    if clinical is None:
        raise HTTPException(422, "Age, sex and view are needed to train on this X-ray")
    lb = check_labels([x for x in labels.split(",") if x])
    if not lb and not normal:
        raise HTTPException(422, "Tick at least one finding, or mark the X-ray as normal")
    if lb and normal:
        raise HTTPException(422, "An X-ray cannot be normal and have findings")
    data = read_image(image)
    if data is None:
        raise HTTPException(422, "Choose an image")
    sha = hashlib.sha256(data).hexdigest()
    if store.find_xray("sha256", sha):
        raise HTTPException(409, "This X-ray is already in the dataset")
    from src.preprocessing.model_input import image_array
    vec = m.encode(image_array(io.BytesIO(data), m.size)[None])[1]
    dist = float(m.domain_distance(vec)[0])
    if (dist > 1 or looks_coloured(data)) and not force:
        raise HTTPException(409, "NOT_XRAY: this image does not look like the chest X-rays the "
                                 "model was trained on. Add it anyway?")
    xid = uuid.uuid4().hex[:12]
    # On réécrit les pixels : les métadonnées du fichier (EXIF, texte PNG) ne sont pas gardées.
    with Image.open(io.BytesIO(data)) as im:
        im.convert("L").save(store.folder / "xrays" / f"{xid}.png")
    store.add_xray({"id": xid, "created": time.time(), "sha256": sha,
                    "filename": Path(image.filename or "xray").name[:120],
                    "description": description.strip(), "patient": patient.strip(),
                    **clinical, "labels": _json(lb), "domain_distance": dist,
                    "vector": vec[0].astype(np.float32).tobytes(), "used_in": None})
    return {"id": xid}


def _json(v) -> str:
    import json
    return json.dumps(v)


@app.get("/api/xrays/{xid}/image")
def xray_image(xid: str):
    if not store.find_xray("id", xid):
        raise HTTPException(404, "X-ray not found")
    return FileResponse(store.folder / "xrays" / f"{xid}.png")


@app.patch("/api/xrays/{xid}")
def edit_xray(xid: str, body: XrayEdit):
    if not store.find_xray("id", xid):
        raise HTTPException(404, "X-ray not found")
    ch = {}
    if body.description is not None:
        ch["description"] = body.description.strip()
    if body.labels is not None:
        ch["labels"] = _json(check_labels(body.labels))
    if ch:
        store.update_xray(xid, **ch)
    return {"ok": True}


@app.delete("/api/xrays/{xid}")
def delete_xray(xid: str):
    if not store.find_xray("id", xid):
        raise HTTPException(404, "X-ray not found")
    store.delete_xray(xid)
    return {"ok": True}


# --------------------------------------------------------------------------- #
# Tâches et versions
# --------------------------------------------------------------------------- #
class Retrain(BaseModel):
    auto_promote: bool = False
    weight: float = Field(1, ge=1, le=100)


def start(kind: str, params: dict) -> dict:
    jid = store.create_job(kind, params)
    if jid is None:
        raise HTTPException(409, "A job is already running. Wait for it to finish.")
    if TRAINER == "inline":
        log = (store.folder / "jobs.log").open("ab")
        proc = subprocess.Popen([sys.executable, "-m", "src.retrain", "once", "--config",
                                 str(CFG.source)], cwd=ROOT, stdout=log, stderr=log)
        log.close()

        def watch():
            code = proc.wait()
            j = next((q for q in store.jobs() if q["id"] == jid), None)
            if j and j["status"] in ("queued", "running"):
                store.update_job(jid, status="failed", finished=time.time(),
                                 message=f"The job stopped (code {code}). See data/service/jobs.log")
            engine.refresh()
        threading.Thread(target=watch, daemon=True).start()
    return {"id": jid}


@app.post("/api/retrain", status_code=202)
def retrain(body: Retrain):
    engine.get()
    return start("retrain", body.model_dump())


@app.post("/api/drift-demo", status_code=202)
def drift_demo():
    engine.get()
    return start("drift", {})


@app.get("/api/jobs")
def jobs():
    return store.jobs()


@app.get("/api/models")
def models():
    return registry.versions(CFG)


@app.post("/api/models/{version}/promote")
def promote(version: str):
    if version not in {v["version"] for v in registry.versions(CFG)}:
        raise HTTPException(404, "Unknown version")
    registry.promote(CFG, version)
    engine.refresh()
    return {"version": engine.get().version}


# --------------------------------------------------------------------------- #
# Pages
# --------------------------------------------------------------------------- #
PAGES = {"report": "dashboard.html", "results": "results.html", "evaluation": "evaluation.html"}


@app.get("/pages/{name}")
def page(name: str):
    p = OUT / PAGES.get(name, "-")
    if not p.is_file():
        raise HTTPException(404, "This page has not been generated. Run `dvc repro`.")
    return FileResponse(p)


@app.get("/{path:path}", include_in_schema=False)
def web(path: str):
    p = (DIST / (path or "index.html")).resolve()
    if not p.is_relative_to(DIST.resolve()) or not p.is_file():
        raise HTTPException(404, "Not found")
    return FileResponse(p)
