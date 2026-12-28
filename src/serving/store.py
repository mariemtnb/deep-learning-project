"""Petite base SQLite du service : requêtes, retours, nouvelles radios, tâches.

Le journal des requêtes ne contient ni image, ni nom de fichier, ni âge exact : seulement la
tranche d'âge, la vue, les probabilités et la projection PCA du vecteur image (32 nombres),
ce qui suffit pour mesurer la dérive. Les lignes sont purgées après `log_retention_days`.
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
  id TEXT PRIMARY KEY, ts REAL, source TEXT, version TEXT, has_image INT, has_clinical INT,
  age_band TEXT, sex TEXT, view TEXT, followup_band TEXT, prediction TEXT, confidence REAL,
  latency_ms REAL, status INT, embedding BLOB, probabilities BLOB, feedback TEXT);
CREATE INDEX IF NOT EXISTS i_req ON requests (source, ts);
CREATE TABLE IF NOT EXISTS xrays (
  id TEXT PRIMARY KEY, created REAL, sha256 TEXT UNIQUE, filename TEXT, description TEXT,
  patient TEXT, age INT, sex TEXT, view TEXT, followup INT, labels TEXT,
  domain_distance REAL, vector BLOB, used_in TEXT);
CREATE TABLE IF NOT EXISTS jobs (
  id TEXT PRIMARY KEY, kind TEXT, created REAL, started REAL, finished REAL, status TEXT,
  params TEXT, progress REAL, message TEXT, result TEXT);
"""
AGE_BANDS = [(18, "0-18"), (30, "19-30"), (45, "31-45"), (60, "46-60"), (75, "61-75")]


def age_band(age) -> str:
    return next((n for m, n in AGE_BANDS if age <= m), "76+")


def followup_band(n) -> str:
    return "0" if n == 0 else "1-9" if n < 10 else "10+"


class Store:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        (self.folder / "xrays").mkdir(parents=True, exist_ok=True)
        self.path = self.folder / "service.db"
        with self.db() as d:
            d.executescript("PRAGMA journal_mode=WAL;" + SCHEMA)

    @contextmanager
    def db(self):
        d = sqlite3.connect(self.path, timeout=30)
        d.row_factory = sqlite3.Row
        try:
            with d:
                yield d
        finally:
            d.close()

    # ---- requêtes ---------------------------------------------------------
    def log_request(self, *, source, version, clinical, has_image, result=None, embedding=None,
                    status=200, latency_ms=0.0, rid=None, ts=None) -> str:
        rid = rid or uuid.uuid4().hex
        cl = clinical or {}
        row = (rid, ts or time.time(), source, version, int(has_image), int(clinical is not None),
               age_band(cl["age"]) if cl else None, cl.get("sex"), cl.get("view"),
               followup_band(cl["followup"]) if cl else None,
               result and result["prediction"], result and result["confidence"], latency_ms, status,
               None if embedding is None else np.asarray(embedding, np.float32).tobytes(),
               None if result is None else np.array([f["probability"] for f in result["findings"]],
                                                    np.float32).tobytes(), None)
        with self.db() as d:
            d.execute(f"INSERT INTO requests VALUES ({','.join('?' * len(row))})", row)
        return rid

    def requests(self, source: str, limit: int | None = None) -> list[dict]:
        with self.db() as d:
            q = "SELECT * FROM requests WHERE source = ? ORDER BY ts DESC, rowid DESC"
            rows = d.execute(q + (f" LIMIT {int(limit)}" if limit else ""), (source,)).fetchall()
        return [dict(r) for r in rows][::-1]

    def feedback(self, rid: str, labels: list[str]) -> bool:
        with self.db() as d:
            return d.execute("UPDATE requests SET feedback = ? WHERE id = ?",
                             (json.dumps(labels), rid)).rowcount == 1

    def purge(self, days: int) -> int:
        with self.db() as d:
            return d.execute("DELETE FROM requests WHERE ts < ?",
                             (time.time() - 86400 * days,)).rowcount

    def clear(self, source: str) -> None:
        with self.db() as d:
            d.execute("DELETE FROM requests WHERE source = ?", (source,))

    # ---- radios ajoutées --------------------------------------------------
    def add_xray(self, row: dict) -> None:
        cols = ",".join(row)
        with self.db() as d:
            d.execute(f"INSERT INTO xrays ({cols}) VALUES ({','.join('?' * len(row))})",
                      tuple(row.values()))

    def xrays(self, with_vector: bool = False) -> list[dict]:
        cols = "*" if with_vector else ("id, created, filename, description, patient, age, sex, "
                                        "view, followup, labels, domain_distance, used_in")
        with self.db() as d:
            rows = d.execute(f"SELECT {cols} FROM xrays ORDER BY created DESC").fetchall()
        return [{**dict(r), "labels": json.loads(r["labels"])} for r in rows]

    def find_xray(self, column: str, value: str) -> dict | None:
        if column not in ("id", "sha256"):
            raise ValueError(column)
        with self.db() as d:
            r = d.execute(f"SELECT * FROM xrays WHERE {column} = ?", (value,)).fetchone()
        return dict(r) if r else None

    def update_xray(self, xid: str, **changes) -> None:
        with self.db() as d:
            d.execute(f"UPDATE xrays SET {', '.join(f'{k} = ?' for k in changes)} WHERE id = ?",
                      (*changes.values(), xid))

    def delete_xray(self, xid: str) -> None:
        with self.db() as d:
            d.execute("DELETE FROM xrays WHERE id = ?", (xid,))
        (self.folder / "xrays" / f"{xid}.png").unlink(missing_ok=True)

    # ---- tâches -----------------------------------------------------------
    def create_job(self, kind: str, params: dict) -> str | None:
        """None si une tâche est déjà en cours : une seule à la fois."""
        jid = uuid.uuid4().hex[:12]
        with self.db() as d:
            d.execute("BEGIN IMMEDIATE")
            if d.execute("SELECT 1 FROM jobs WHERE status IN ('queued','running')").fetchone():
                return None
            d.execute("INSERT INTO jobs VALUES (?,?,?,NULL,NULL,'queued',?,0,'Queued',NULL)",
                      (jid, kind, time.time(), json.dumps(params)))
        return jid

    def claim_job(self) -> dict | None:
        with self.db() as d:
            d.execute("BEGIN IMMEDIATE")
            r = d.execute("SELECT * FROM jobs WHERE status = 'queued' ORDER BY created").fetchone()
            if r is None:
                return None
            d.execute("UPDATE jobs SET status = 'running', started = ? WHERE id = ?",
                      (time.time(), r["id"]))
        return {**dict(r), "params": json.loads(r["params"])}

    def update_job(self, jid: str, **changes) -> None:
        if "result" in changes:
            changes["result"] = json.dumps(changes["result"])
        with self.db() as d:
            d.execute(f"UPDATE jobs SET {', '.join(f'{k} = ?' for k in changes)} WHERE id = ?",
                      (*changes.values(), jid))

    def fail_stale_jobs(self, message: str) -> None:
        with self.db() as d:
            d.execute("UPDATE jobs SET status = 'failed', finished = ?, message = ? "
                      "WHERE status IN ('queued','running')", (time.time(), message))

    def jobs(self, limit: int = 20) -> list[dict]:
        with self.db() as d:
            rows = d.execute("SELECT * FROM jobs ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
        return [{**dict(r), "params": json.loads(r["params"]),
                 "result": json.loads(r["result"]) if r["result"] else None} for r in rows]
