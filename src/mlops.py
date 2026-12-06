"""Suivi d'expériences MLflow : configuration, traçabilité (Git + DVC) et petits utilitaires."""
from __future__ import annotations

import hashlib
import json
import subprocess

import src.common.tracking  # noqa: F401  (contournement du plantage logging/asyncio, Python 3.13)
from src.common.config import ROOT, Config

MODEL_TYPE = {
    "image_only": "unimodal-image",
    "tabular_only": "unimodal-tabulaire",
    "late": "fusion-simple",
    "concat": "fusion-simple",
    "film_gate": "fusion-retenue",
}


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                              timeout=10).stdout.strip()
    except Exception:
        return ""


def _md5(path) -> str:
    if not path.exists():
        return "absent"
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def provenance(cfg: Config) -> dict:
    """Version du code et des données, enregistrée en tags de chaque exécution."""
    manifest = cfg.path("features") / "manifest.json"
    return {
        "git_commit": _git("rev-parse", "HEAD") or "unknown",
        # Code modifié depuis le commit ? On ignore les sorties que le pipeline réécrit
        # lui-même pendant l'exécution (rapports, dvc.lock, PDF).
        "git_dirty": str(bool(_git("status", "--porcelain", "--untracked-files=no", "--",
                                   ".", ":!reports", ":!outputs", ":!dvc.lock", ":!report"))),
        "dvc_lock_md5": _md5(ROOT / "dvc.lock"),
        "data_md5": _md5(cfg.processed("dataset.parquet")),
        "features_manifest_md5": _md5(manifest),
        "config": cfg.source.name,
    }


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = json.dumps(v) if isinstance(v, (list, tuple)) else v
    return out


def setup(cfg: Config):
    import mlflow
    t = cfg["tracking"]
    uri = t["uri"]
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        db = ROOT / uri.removeprefix("sqlite:///")
        db.parent.mkdir(parents=True, exist_ok=True)
        uri = "sqlite:///" + db.as_posix()
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(t["experiment"]) is None:
        art = (ROOT / "mlruns" / t["experiment"]).as_uri()
        mlflow.create_experiment(t["experiment"], artifact_location=art)
    mlflow.set_experiment(t["experiment"])
    return mlflow
