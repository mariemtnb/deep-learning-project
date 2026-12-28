"""Démarre le site et l'API sur http://localhost:8000 (python app/run.py [--open])."""
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
URL = "http://localhost:8000"


def open_when_ready():
    for _ in range(240):
        try:
            urllib.request.urlopen(URL + "/health", timeout=2)
            webbrowser.open(URL)
            return
        except Exception:
            time.sleep(.5)


if __name__ == "__main__":
    # src doit être chargé AVANT uvicorn (voir src/__init__.py) : deux instructions séparées
    # pour qu'un tri automatique des imports ne les inverse pas.
    __import__("src")
    import uvicorn
    if "--open" in sys.argv:
        threading.Thread(target=open_when_ready, daemon=True).start()
    uvicorn.run("service.main:app", host="127.0.0.1", port=8000, log_level="warning")
