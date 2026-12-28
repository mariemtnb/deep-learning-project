"""Registre de modèles MLflow. Le service ne charge un modèle que par l'alias « champion »."""
from __future__ import annotations

import json
import os
from pathlib import Path

import src.common.tracking  # noqa: F401  (plantage logging / asyncio sous Python 3.13)

# Chargé ici, dans le fil principal : importé plus tard depuis la boucle asyncio du serveur,
# MLflow fait planter Python 3.13 sous Windows.
import mlflow  # isort: skip
from src.common.config import ROOT, Config

CHAMPION, CHALLENGER = "champion", "challenger"


def client(cfg: Config):
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if uri:                                   # docker compose : serveur MLflow distant
        mlflow.set_tracking_uri(uri)
        name = cfg["tracking"]["experiment"]
        if mlflow.get_experiment_by_name(name) is None:
            mlflow.create_experiment(name)
        mlflow.set_experiment(name)
    else:
        from src import mlops
        mlops.setup(cfg)
    return mlflow, mlflow.MlflowClient()


def register(cfg: Config, package: Path, metrics: dict, tags: dict, alias: str | None) -> str:
    """Enregistre un paquet comme nouvelle version (journalisé dans une exécution MLflow)."""
    from mlflow.exceptions import MlflowException
    mlflow, cl = client(cfg)
    name = cfg["deployment"]["model_name"]
    meta = json.loads((package / "meta.json").read_text(encoding="utf-8"))
    tags = {"git_commit": meta["git_commit"], "data_md5": meta["data_md5"],
            "family": meta.get("family", ""), **{k: str(v) for k, v in tags.items()}}
    with mlflow.start_run(run_name=f"package-{tags.get('origin', 'model')}") as run:
        mlflow.set_tags({**tags, "task": "T6", "stage": "registry",
                         "author": cfg["tracking"]["author"]})
        mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, float)})
        mlflow.log_artifacts(str(package), "package")
        source = mlflow.get_artifact_uri("package")
    try:
        cl.create_registered_model(name, description="Radiographie thoracique + clinique, 14 "
                                   "pathologies. Fiche : docs/MODEL_CARD.md")
    except MlflowException as e:
        if "exist" not in str(e).lower():
            raise
    v = cl.create_model_version(name, source, run.info.run_id, tags=tags).version
    if alias:
        promote(cfg, v) if alias == CHAMPION else cl.set_registered_model_alias(name, alias, v)
    return str(v)


def promote(cfg: Config, version: str) -> None:
    _, cl = client(cfg)
    name = cfg["deployment"]["model_name"]
    cl.set_registered_model_alias(name, CHAMPION, version)
    try:
        if str(cl.get_model_version_by_alias(name, CHALLENGER).version) == str(version):
            cl.delete_registered_model_alias(name, CHALLENGER)
    except Exception:                         # pas de challenger en attente
        pass


def champion_version(cfg: Config) -> str | None:
    from mlflow.exceptions import MlflowException
    _, cl = client(cfg)
    try:
        return str(cl.get_model_version_by_alias(cfg["deployment"]["model_name"],
                                                 CHAMPION).version)
    except MlflowException:
        return None


def fetch(cfg: Config, version: str) -> Path:
    """Dossier local du paquet d'une version (téléchargé une seule fois)."""
    mlflow, cl = client(cfg)
    v = cl.get_model_version(cfg["deployment"]["model_name"], version)
    dst = cfg.path("model_cache") / f"{cfg['deployment']['model_name']}-{version}-{v.run_id[:8]}"
    if not (dst / "package" / "meta.json").exists():
        dst.mkdir(parents=True, exist_ok=True)
        mlflow.artifacts.download_artifacts(run_id=v.run_id, artifact_path="package",
                                            dst_path=str(dst))
    return dst / "package"


def versions(cfg: Config) -> list[dict]:
    from mlflow.exceptions import MlflowException
    _, cl = client(cfg)
    name = cfg["deployment"]["model_name"]
    try:
        alias = {str(v): a for a, v in cl.get_registered_model(name).aliases.items()}
    except MlflowException:
        return []
    out = []
    for v in cl.search_model_versions(f"name = '{name}'"):
        m = cl.get_run(v.run_id).data.metrics
        out.append({"version": str(v.version), "alias": alias.get(str(v.version)),
                    "created": v.creation_timestamp / 1000, "tags": dict(v.tags), "metrics": m})
    return sorted(out, key=lambda q: -int(q["version"]))


def ensure_champion(cfg: Config) -> str:
    """Premier démarrage après un `git clone` : le registre est vide, on y enregistre le
    paquet versionné dans deploy/champion (mêmes fichiers, même provenance)."""
    v = champion_version(cfg)
    if v is None:
        seed = ROOT / cfg["deployment"]["bundle"]
        if not (seed / "meta.json").exists():
            raise RuntimeError(f"aucun modèle champion et {seed} est absent")
        m = json.loads((seed / "meta.json").read_text(encoding="utf-8"))["metrics"]
        v = register(cfg, seed, {"reference_auc": m["auc"], "reference_ece": m["ece"]},
                     {"origin": "bundle"}, CHAMPION)
    return v
