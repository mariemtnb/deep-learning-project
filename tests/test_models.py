"""Tests du chargement des données et des modèles (Tâche 4).

Ils tournent sur l'échantillon (data/sample) : le pipeline, puis l'étape `features`
(DenseNet non pré-entraîné en CI pour ne rien télécharger), sont exécutés une fois.
"""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

import numpy as np  # noqa: E402

from src import features  # noqa: E402
from src.data.dataset import multimodal_collate  # noqa: E402
from src.data.transforms import augment_image, augment_tabular, load_image  # noqa: E402
from src.models.multimodal import MultimodalModel, model_loss  # noqa: E402
from src.train import make_datasets, make_loader, model_config, train_one  # noqa: E402

EXPS = ["image_only", "tabular_only", "late", "concat", "film_gate"]


@pytest.fixture(scope="module")
def feats_done(pipeline_done):
    cfg = pipeline_done
    if not (cfg.path("features") / "image_clean.npy").exists():
        features.run(cfg)
    return cfg


def _batch(cfg, exp, split="train", n=8, source=None):
    mcfg = model_config(cfg, exp)
    if source:
        mcfg["encoders"]["image"] = source
    ds, stats = make_datasets(cfg, mcfg, 0, splits=(split,))
    batch = next(iter(make_loader(ds[split], n, False, 0)))
    return mcfg, stats, batch


# ---- Données ---------------------------------------------------------------------
def test_dataset_reads_pipeline_split_only(feats_done):
    import pandas as pd
    table = pd.read_parquet(feats_done.processed("dataset.parquet"))
    ds, _ = make_datasets(feats_done, model_config(feats_done, "film_gate"), 0)
    assert sum(len(d) for d in ds.values()) == len(table)
    for s, d in ds.items():
        assert (d.df["split"] == s).all()


def test_sample_dict_has_inputs_mask_target(feats_done):
    mcfg = model_config(feats_done, "film_gate")
    mcfg["encoders"]["image"] = "densenet121"            # chemin « pixels »
    ds, _ = make_datasets(feats_done, mcfg, 0, splits=("train",))
    item = ds["train"][0]
    assert set(item) == {"inputs", "mask", "y", "index"}
    assert item["inputs"]["image"].shape == (3, 224, 224)
    assert item["inputs"]["tabular"].shape == (4,)
    assert item["mask"] == {"image": True, "tabular": True}
    assert item["y"].shape == (14,)


def test_collate_handles_missing_modality_and_variable_sizes():
    a = {"inputs": {"image": torch.ones(3, 4, 4), "tabular": torch.ones(4)},
         "mask": {"image": True, "tabular": True}, "y": torch.zeros(14), "index": 0}
    b = {"inputs": {"image": torch.ones(3, 6, 5), "tabular": None},
         "mask": {"image": True, "tabular": False}, "y": torch.zeros(14), "index": 1}
    out = multimodal_collate([a, b])
    assert out["inputs"]["image"].shape == (2, 3, 6, 5)          # complété par des 0
    assert out["inputs"]["image"][0, :, 4:, :].abs().sum() == 0
    assert out["inputs"]["tabular"][1].abs().sum() == 0
    assert out["mask"]["tabular"].tolist() == [True, False]


def test_augmentations_train_only_and_coherent(feats_done):
    mcfg = model_config(feats_done, "film_gate")
    mcfg["encoders"]["image"] = "densenet121"
    ds, _ = make_datasets(feats_done, mcfg, 0, splits=("train", "val"))
    tr, va = ds["train"], ds["val"]
    assert tr.augment and not va.augment
    # En validation : deux lectures identiques.
    assert torch.equal(va[0]["inputs"]["image"], va[0]["inputs"]["image"])
    # En entraînement : l'image change mais les labels et les variables catégorielles non.
    x0 = tr[0]
    tr.set_epoch(1)
    x1 = tr[0]
    assert not torch.equal(x0["inputs"]["image"], x1["inputs"]["image"])
    assert torch.equal(x0["y"], x1["y"])
    assert torch.equal(x0["inputs"]["tabular"][1:], x1["inputs"]["tabular"][1:])  # sexe, AP, suivi
    assert abs(float(x0["inputs"]["tabular"][0] - x1["inputs"]["tabular"][0])) < 0.5


def test_image_augmentation_keeps_shape_and_range(feats_done):
    cfg = feats_done
    import pandas as pd
    t = pd.read_parquet(cfg.processed("dataset.parquet")).iloc[0]
    x = load_image(cfg.path("nih_images") / t.image_folder / "images" / t.image, 224)
    y = augment_image(x, torch.Generator().manual_seed(0))
    assert y.shape == x.shape and float(y.min()) >= 0 and float(y.max()) <= 1
    tab = torch.tensor([[0.1, 1.0, 0.0, 0.7]])
    assert torch.equal(augment_tabular(tab)[:, 1:], tab[:, 1:])


def test_cached_features_are_aligned(feats_done):
    import json
    cfg = feats_done
    clean = np.load(cfg.path("features") / "image_clean.npy")
    man = json.loads((cfg.path("features") / "manifest.json").read_text())
    assert clean.shape == (man["n_rows"], 1024)
    assert np.isfinite(clean.astype(np.float32)).all()


# ---- Modèles -----------------------------------------------------------------------
@pytest.mark.parametrize("exp", EXPS)
def test_forward_shapes_on_real_batch(feats_done, exp):
    mcfg, stats, batch = _batch(feats_done, exp)
    model = MultimodalModel(mcfg, 14, stats, pretrained=False).eval()
    out = model(batch["inputs"], batch["mask"])
    assert out["logits"].shape == (8, 14)
    assert torch.isfinite(out["logits"]).all()


def test_forward_end_to_end_from_pixels(feats_done):
    mcfg, stats, batch = _batch(feats_done, "film_gate", n=2, source="densenet121")
    model = MultimodalModel(mcfg, 14, stats, pretrained=False).eval()
    out = model(batch["inputs"], batch["mask"])
    assert out["logits"].shape == (2, 14) and out["gate"].shape == (2, 256)


@pytest.mark.parametrize("exp", ["late", "concat", "film_gate"])
@pytest.mark.parametrize("missing", ["image", "tabular"])
def test_forward_with_missing_modality(feats_done, exp, missing):
    mcfg, stats, batch = _batch(feats_done, exp)
    model = MultimodalModel(mcfg, 14, stats, pretrained=False).eval()
    inputs = dict(batch["inputs"])
    inputs[missing] = None                                    # modalité absente du batch
    mask = {**batch["mask"], missing: torch.zeros(8, dtype=torch.bool)}
    out = model(inputs, mask)
    assert out["logits"].shape == (8, 14) and torch.isfinite(out["logits"]).all()
    # Masquer revient à ignorer les valeurs : du bruit à la place ne change rien.
    noisy = dict(batch["inputs"])
    noisy[missing] = torch.randn_like(batch["inputs"][missing]) * 50
    assert torch.allclose(model(noisy, mask)["logits"], out["logits"], atol=1e-5)


@pytest.mark.parametrize("exp", ["film_gate", "concat", "late", "image_only"])
def test_overfits_one_batch(feats_done, exp):
    torch.manual_seed(0)
    mcfg, stats, batch = _batch(feats_done, exp, n=16)
    mcfg = {**mcfg, "dropout": 0.0, "modality_dropout": {}}
    model = MultimodalModel(mcfg, 14, stats, pretrained=False)
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = None
    for _ in range(150):
        loss = model_loss(model(batch["inputs"], batch["mask"]), batch["y"], None,
                          mcfg.get("aux_weight", 0.0))
        first = first or loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.02 * first + 1e-3, (first, loss.item())


def test_training_is_reproducible_on_cpu(feats_done):
    cfg = feats_done
    cfg.raw["train"]["device"] = "cpu"
    a = train_one(cfg, "film_gate", seed=0, epochs=2, use_mlflow=False, log=lambda *_: None)
    wa = torch.load(a["checkpoint"], weights_only=False)["state_dict"]
    b = train_one(cfg, "film_gate", seed=0, epochs=2, use_mlflow=False, log=lambda *_: None)
    wb = torch.load(b["checkpoint"], weights_only=False)["state_dict"]
    assert [h["train_loss"] for h in a["history"]] == [h["train_loss"] for h in b["history"]]
    assert all(torch.equal(wa[k], wb[k]) for k in wa)


def test_film_starts_as_image_only(feats_done):
    mcfg, stats, batch = _batch(feats_done, "film_gate")
    model = MultimodalModel(mcfg, 14, stats, pretrained=False).eval()
    out = model(batch["inputs"], batch["mask"])
    assert torch.count_nonzero(out["gamma"]) == 0
