"""Tâche 6 : paquet ONNX, cohérence entraînement / inférence, API, dérive, réentraînement.

Le modèle est petit et non entraîné : on teste le système, pas la qualité des prédictions.
"""
from __future__ import annotations

import io
import os
import shutil

import numpy as np
import pytest
import torch
from PIL import Image

from src.common.config import ROOT, load_config
from src.data.dataset import MultimodalDataset
from src.evaluation.explain import grad_cam as torch_cam
from src.heads import fast_auc, head_config, logits, sigmoid, table
from src.models.encoders.image import DenseNetEncoder
from src.models.full import FullModel
from src.models.multimodal import MultimodalModel
from src.packaging import calibration, export_encoder, reference, summary, write_package
from src.preprocessing.model_input import image_array, tabular_array

WORK = ROOT / "build" / "test"
CLINICAL = {"age": "54", "sex": "F", "view": "PA", "followup": "2"}


@pytest.fixture(scope="module")
def tcfg(pipeline_done):
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    names = ["features_ft", "models", "model_cache", "service", "reports"]
    (WORK / "config.yaml").write_text(
        "extends: ../../configs/sample.yaml\npaths:\n"
        + "".join(f"  {n}: build/test/{n}\n" for n in names)
        + "tracking:\n  uri: sqlite:///build/test/mlflow.db\n  experiment: test\n"
          "deployment:\n  bundle: build/test/champion\nmonitoring:\n  stream: build/test/stream.npz\n"
          "retrain:\n  n_boot: 5\n", encoding="utf-8")
    return load_config(WORK / "config.yaml")


@pytest.fixture(scope="module")
def built(tcfg):
    """Vecteurs aléatoires, tête et encodeur non entraînés, paquet complet."""
    torch.manual_seed(0)
    r, df = np.random.default_rng(0), table(tcfg)
    v = np.abs(r.normal(size=(len(df), 1024))).astype(np.float16)
    d = tcfg.path("features_ft") / "seed0"
    d.mkdir(parents=True)
    np.save(d / "image_clean.npy", v)
    np.save(d / "image_aug.npy", v)
    np.savez(d / "stats.npz", mean=v.mean(0), std=v.std(0))
    m, h = head_config(tcfg, "concat", {"dim": 32, "tab_dim": 16})
    head = MultimodalModel(m, 14, dict(np.load(d / "stats.npz")), pretrained=False).eval()
    enc = DenseNetEncoder(pretrained=False).eval()
    sel = df["split"].to_numpy() == "val"
    y = df.loc[sel, [f"lbl_{p}" for p in tcfg["preprocess"]["pathologies"]]].to_numpy(np.float32)
    tab = tabular_array(df["age_clean"][sel], df["gender"][sel] == "M", df["view"][sel] == "AP",
                        df["followup"][sel])
    z = logits(head, torch.from_numpy(v[sel]), torch.from_numpy(tab))
    cal = calibration(z, y)
    (WORK / "enc").mkdir()
    export_encoder(enc, 224, WORK / "enc" / "encoder.onnx")
    write_package(WORK / "champion", tcfg, head, WORK / "enc" / "encoder.onnx", cal,
                  reference(v[sel], tab, sigmoid(z)), {
                      "family": "concat", "seed": 0, "encoder": "finetuned", "origin": "test",
                      "head": {"model_cfg": m, "hparams": h},
                      "metrics": summary(y, z, cal, tcfg["preprocess"]["pathologies"]),
                      "n_train": 1, "n_added": 0})
    n = 60
    np.savez_compressed(WORK / "stream.npz", images=r.integers(0, 255, (n, 224, 224), np.uint8),
                        age=r.integers(20, 80, n), sex=r.choice(["M", "F"], n),
                        view=r.choice(["AP", "PA"], n), followup=r.integers(0, 9, n),
                        labels=np.zeros((n, 14), np.uint8))
    return FullModel(enc, head).eval()


@pytest.fixture(scope="module")
def served(built):
    from src.serving.model import ServedModel
    return ServedModel(WORK / "champion")


@pytest.fixture(scope="module")
def client(built):
    os.environ["APP_CONFIG"] = str(WORK / "config.yaml")
    from fastapi.testclient import TestClient

    from service.main import app
    with TestClient(app) as c:
        yield c


def png(seed=0, size=256, mode="L") -> bytes:
    shape = (size, size) if mode == "L" else (size, size, 3)
    b = io.BytesIO()
    Image.fromarray(np.random.default_rng(seed).integers(0, 255, shape, np.uint8)).save(b, "PNG")
    return b.getvalue()


def img(seed=0, **k):
    return {"image": ("x.png", png(seed, **k), "image/png")}


# --- paquet et cohérence ------------------------------------------------------------------
def test_onnx_matches_pytorch(built, served):
    x = np.random.default_rng(1).random((3, 224, 224), np.float32)
    t = tabular_array([30, 60, 80], [1, 0, 1], [0, 1, 1], [0, 3, 9])
    for mi, mt in ((1, 1), (1, 0), (0, 1)):
        with torch.no_grad():
            ref = built(torch.from_numpy(x)[:, None], torch.from_numpy(t),
                        torch.full((3,), float(mi)), torch.full((3,), float(mt))).numpy()
        np.testing.assert_allclose(served.logits(served.encode(x)[1], t, mi, mt), ref, atol=1e-4)


def test_same_representation_in_training_and_serving(tcfg):
    df = table(tcfg)
    ds = MultimodalDataset(df, "test", tcfg["preprocess"]["pathologies"], image_source="pixels",
                           image_root=tcfg.path("nih_images"), image_size=224)
    r, s = ds.df.iloc[0], ds[0]
    gray = image_array(tcfg.path("nih_images") / r.image_folder / "images" / r.image, 224)
    full = FullModel(torch.nn.Identity(), torch.nn.Identity())
    x = (torch.from_numpy(gray)[None, None].expand(-1, 3, -1, -1) - full.mean) / full.std
    torch.testing.assert_close(x[0], s["inputs"]["image"], rtol=0, atol=0)
    t = tabular_array(r.age_clean, r.gender == "M", r["view"] == "AP", r.followup)
    np.testing.assert_array_equal(t, s["inputs"]["tabular"].numpy())


def test_grad_cam_without_torch_matches_autograd(built, served):
    x = np.random.default_rng(2).random((1, 224, 224), np.float32)
    t = tabular_array([50], [1], [0], [1])
    fmap, vec = served.encode(x)
    a = served.grad_cam(fmap, vec, t, 1.0, 3)
    b = torch_cam(built, torch.from_numpy(x)[:, None], torch.from_numpy(t), torch.tensor([3]))[0]
    a = torch.nn.functional.interpolate(torch.from_numpy(a)[None, None], size=(14, 14),
                                        mode="bilinear")[0, 0].numpy()
    b = b.numpy()
    np.testing.assert_allclose(a / max(a.max(), 1e-12), b / max(b.max(), 1e-12), atol=0.02)


def test_shapley_sums_to_the_change(served):
    r = served.predict(io.BytesIO(png()), {"age": 54, "sex": "F", "view": "PA", "followup": 2})
    st, k = r["_state"], 2
    e = served.explain(st, k)
    z = served.logits(np.repeat(st["vec"], 2, 0), np.repeat(st["tab"], 2, 0),
                      np.array([0, 1]), np.array([0, 1]))
    s = (served.a * z + served.b)[:, k]
    assert sum(e["modalities"].values()) == pytest.approx(s[1] - s[0], abs=1e-4)


def test_fast_auc_equals_sklearn():
    from sklearn.metrics import roc_auc_score
    r = np.random.default_rng(0)
    y, p = (r.random((400, 2)) < .2).astype(float), np.round(r.random((400, 2)), 2)
    np.testing.assert_allclose(fast_auc(y, p), [roc_auc_score(y[:, k], p[:, k]) for k in (0, 1)])


# --- API : cas nominal, modalité manquante, entrées invalides ------------------------------
def test_health_and_info(client):
    assert client.get("/health").json()["model_loaded"] is True
    i = client.get("/model-info").json()
    assert i["version"] == "1" and len(i["classes"]) == 14 and "auc" in i["metrics"]


def test_predict_both_modalities(client):
    r = client.post("/predict", files=img(), data=CLINICAL).json()
    assert r["modalities_used"] == ["image", "clinical"] and r["missing_modalities"] == []
    assert len(r["findings"]) == 14 and 0 <= r["confidence"] <= 1
    assert r["model_version"] == "chest-xray-fusion:1"


@pytest.mark.parametrize("files,data,missing", [(img(), {}, "clinical"), (None, CLINICAL, "image")])
def test_predict_one_modality_missing(client, files, data, missing):
    r = client.post("/predict", files=files, data=data)
    assert r.status_code == 200 and r.json()["missing_modalities"] == [missing]


def test_no_diagnosis_without_an_xray(client):
    r = client.post("/predict", data=CLINICAL).json()
    assert r["prediction"] == "Undetermined" and "image_missing" in r["warnings"]
    assert not any(f["flagged"] for f in r["findings"])


@pytest.mark.parametrize("files,data,code", [
    (None, {}, 422),
    ({"image": ("x.png", b"not an image", "image/png")}, {}, 415),
    (img(size=32), {}, 422),
    (None, {**CLINICAL, "age": "400"}, 422),
    (None, {**CLINICAL, "sex": "X"}, 422),
    (None, {"age": "50"}, 422),
])
def test_predict_invalid_input(client, files, data, code):
    r = client.post("/predict", files=files, data=data)
    assert r.status_code == code and r.json()["detail"]


def test_colour_photo_is_flagged(client):
    r = client.post("/predict", files=img(mode="RGB")).json()
    assert "out_of_domain" in r["warnings"]


def test_explain(client):
    r = client.post("/explain", files=img(), data={**CLINICAL, "finding": "Effusion"}).json()
    assert np.array(r["heatmap"]).shape == (7, 7) and set(r["modalities"]) == {"image", "clinical"}
    assert client.post("/explain", files=img(), data={"finding": "Flu"}).status_code == 422


def test_other_site_cannot_write(client):
    r = client.post("/api/retrain", json={}, headers={"origin": "http://evil.example"})
    assert r.status_code == 403


def test_log_keeps_no_raw_personal_data(client):
    from service.main import store
    rid = client.post("/predict", files=img(5), data=CLINICAL).json()["request_id"]
    row = next(r for r in store.requests("api") if r["id"] == rid)
    assert row["age_band"] == "46-60" and "age" not in row and "filename" not in row
    assert client.post("/api/feedback", json={"request_id": rid, "labels": ["Mass"]}).json()["ok"]
    assert client.get("/api/monitoring").json()["current"]["feedback"]["n"] == 1


def test_metrics_are_exposed(client):
    client.get("/health")
    t = client.get("/metrics").text
    assert "xray_requests_total" in t and "xray_request_seconds_bucket" in t


# --- radios ajoutées et réentraînement ----------------------------------------------------
def test_label_suggestions():
    from src.serving.labels import suggest
    assert suggest("Large pleural effusion, no pneumothorax") == ["Effusion"]
    assert suggest("Pas d'épanchement. Cardiomégalie avec œdème") == ["Cardiomegaly", "Edema"]


def test_dataset_description(client):
    i = client.post("/api/datasets/upload", files={"file": ("a.csv", b"a,b\n1,2\n", "text/csv")},
                    data={"description": "first"}).json()["id"]
    try:
        assert client.get(f"/api/datasets/{i}").json()["description"] == "first"
        client.patch(f"/api/datasets/{i}", json={"description": "second"})
        assert client.get(f"/api/datasets/{i}").json()["description"] == "second"
        assert client.get(f"/api/datasets/{i}/profile", params={"file": "a.csv"}).json()["rows"] == 1
    finally:
        client.delete(f"/api/datasets/{i}")


def test_add_xray_then_retrain_and_promote(client, tcfg):
    from service.main import engine, store
    from src.retrain import run_job
    form = {**CLINICAL, "labels": "Effusion", "description": "right effusion", "force": "true"}
    assert client.post("/api/xrays", files=img(9), data={**CLINICAL}).status_code == 422
    xid = client.post("/api/xrays", files=img(9), data=form).json()["id"]
    assert client.post("/api/xrays", files=img(9), data=form).status_code == 409      # doublon
    client.patch(f"/api/xrays/{xid}", json={"description": "edited"})
    x = client.get("/api/xrays").json()[0]
    assert x["description"] == "edited" and x["labels"] == ["Effusion"]

    store.create_job("retrain", {"auto_promote": False, "weight": 5})
    assert client.post("/api/retrain", json={}).status_code == 409                    # une à la fois
    run_job(tcfg, store, store.claim_job())
    job = store.jobs(1)[0]
    assert job["status"] == "done", job["message"]
    assert job["result"]["n_added"] == 1 and job["result"]["challenger"] == "2"
    assert client.get("/model-info").json()["version"] == "1"        # pas de promotion sans accord
    assert client.post("/api/models/2/promote").json()["version"] == "2"
    assert engine.model.meta["n_added"] == 1
    client.post("/api/models/1/promote")
    client.delete(f"/api/xrays/{xid}")


def test_promotion_rules():
    from src.retrain import decide
    r = {"max_auc_loss": .002, "max_class_loss": .03}
    a = {"auc": .8, "ece": .01, "auc_per_class": {"A": .8, "B": .8}}
    assert decide(a, {"auc": .799, "ece": .01, "auc_per_class": {"A": .80, "B": .798}}, r)[0]
    assert not decide(a, {"auc": .79, "ece": .01, "auc_per_class": {"A": .79, "B": .79}}, r)[0]
    assert not decide(a, {"auc": .8, "ece": .01, "auc_per_class": {"A": .85, "B": .75}}, r)[0]
    assert not decide(a, {"auc": .8, "ece": .05, "auc_per_class": {"A": .8, "B": .8}}, r)[0]


# --- dérive ------------------------------------------------------------------------------
def test_drift_monitor_alerts_on_shift_only():
    from src.serving.drift import DriftMonitor
    g = np.random.default_rng(0)
    n = 1500
    ref = {"embedding_sample": g.normal(size=(n, 8)).astype(np.float32),
           "tabular_sample": tabular_array(g.integers(10, 90, n), g.random(n) < .5,
                                           g.random(n) < .4, g.integers(0, 12, n)),
           "probability_sample": g.random((n, 14)) * .4}
    m = DriftMonitor(ref, n_null=200)
    lim = m.limits(100)["image_mmd"]
    clean = [m.mmd(g.normal(size=(100, 8))) > lim for _ in range(100)]
    assert np.mean(clean) < .08
    assert m.mmd(g.normal(.7, 1, (100, 8))) > lim


def test_drift_simulation_runs(client, tcfg):
    from service.main import store
    from src.drift_scenario import simulate
    before = len(store.requests("api"))
    r = simulate(tcfg, store)
    assert len(r["windows"]) == 10 and len(store.requests("api")) == before


def test_mcnemar_and_holm():
    from src.evaluation.common import holm, mcnemar
    a = np.array([1] * 10 + [0] * 0 + [1] * 5, bool)
    b = np.array([0] * 10 + [1] * 5, bool)
    assert mcnemar(a, b)["p"] == pytest.approx(2 * .5 ** 10)
    assert holm([.01, .04, .03]) == pytest.approx([.03, .06, .06])


def test_corruptions_keep_format():
    from src.evaluation.robustness import LEVELS, corrupt
    x = torch.randint(0, 255, (2, 224, 224), dtype=torch.uint8)
    for k, lv in LEVELS.items():
        y = corrupt(x, k, lv[-1], torch.Generator().manual_seed(0))
        assert y.shape == x.shape and y.dtype == torch.uint8 and not torch.equal(x, y)


def test_launcher_loads_src_before_uvicorn():
    """L'ordre inverse fait planter le serveur sur un Python 3.13 incomplet (src/__init__.py)."""
    s = (ROOT / "app" / "run.py").read_text(encoding="utf-8")
    assert s.index('__import__("src")') < s.index("import uvicorn")
