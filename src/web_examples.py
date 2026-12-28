"""Radios d'exemple de la page Predict : tirées au hasard dans le test, une par diagnostic.

Le tirage ne regarde pas les prédictions du modèle : les exemples ne sont donc pas choisis
parce qu'ils sont bien classés.
"""
from __future__ import annotations

import argparse
import json

from PIL import Image

from src.common.config import ROOT, load_config
from src.common.io import read_table
from src.common.tracking import stage_run

WANTED = ["Effusion", "Cardiomegaly", "Pneumothorax", "Atelectasis", "Emphysema", None]


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/params.yaml")
    cfg = load_config(ap.parse_args(argv).config)
    names = cfg["preprocess"]["pathologies"]
    out = ROOT / "app" / "web" / "public" / "examples"
    out.mkdir(parents=True, exist_ok=True)
    with stage_run("web_examples", cfg) as rec:
        df = read_table(cfg.processed("dataset.parquet"))
        df = df[(df["split"] == "test") & df["age_clean"].notna()]
        lb = df[[f"lbl_{n}" for n in names]].to_numpy()
        rows = []
        for i, w in enumerate(WANTED):
            ok = lb.sum(1) == (0 if w is None else 1)
            if w is not None:
                ok &= lb[:, names.index(w)] == 1
            r = df[ok].sample(1, random_state=i).iloc[0]
            f = f"{(w or 'normal').lower()}.png"
            src = cfg.path("nih_images") / r["image_folder"] / "images" / r["image"]
            with Image.open(src) as im:
                im.convert("L").resize((512, 512), Image.BILINEAR).save(out / f, optimize=True)
            rows.append({"file": f, "source": r["image"], "age": int(r["age_clean"]),
                         "sex": r["gender"], "view": r["view"], "followup": int(r["followup"]),
                         "labels": [w] if w else []})
        (out / "examples.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
        rec.stats(examples=len(rows))


if __name__ == "__main__":
    main()
