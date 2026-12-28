"""Ouvre MLflow sur http://127.0.0.1:5000 (python scripts/mlflow_ui.py).

`mlflow ui` plante sous Windows si la mise à jour de Python est incomplète (voir src/__init__.py).
Ce script lance la même interface sans passer par asyncio.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    __import__("src")  # doit être chargé avant mlflow
    os.environ["_MLFLOW_SERVER_FILE_STORE"] = "sqlite:///mlflow.db"
    os.environ["_MLFLOW_SERVER_REGISTRY_STORE"] = "sqlite:///mlflow.db"
    os.environ["_MLFLOW_SERVER_ARTIFACT_ROOT"] = "./mlruns"
    from mlflow.server import app
    from waitress import serve
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 5000
    print(f"MLflow : http://127.0.0.1:{port}")
    serve(app, host="127.0.0.1", port=port, threads=8)
