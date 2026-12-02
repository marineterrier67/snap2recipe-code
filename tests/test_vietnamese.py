"""Tests for the 30 Vietnamese dishes (30VNFoods)."""
import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from test_v4_bundle import trained  # noqa: E402,F401

from snap2recipe.data import vietnamese  # noqa: E402
from snap2recipe.retrieval import RecipeRetriever  # noqa: E402

DISHES = {"Bánh xèo": (240, 220, 60), "Pho": (200, 120, 60), "Bún bò Huế": (200, 30, 30)}


def fake_vn(root, splits=("Train", "Validate", "Test")):
    for split in splits:
        for name, colour in DISHES.items():
            folder = Path(root, "Images", split, name) if split else Path(root, name)
            folder.mkdir(parents=True)
            for i in range(8):
                rng = np.random.default_rng(i)
                pixels = np.clip(np.array(colour) + rng.integers(-20, 20, (48, 48, 3)), 0, 255).astype("uint8")
                Image.fromarray(pixels).save(folder / f"{i}.jpg")
    return root


def test_class_names_and_splits(tmp_path):
    assert vietnamese.class_slug("Bánh xèo") == "banh_xeo"
    assert vietnamese.class_slug("Bún bò Huế") == "bun_bo_hue"
    samples, classes = vietnamese.load_samples(fake_vn(tmp_path / "a"))
    assert classes == ["banh_xeo", "bun_bo_hue", "pho"]
    assert {len(samples[s]) for s in ("train", "val", "test")} == {24}
    samples, _ = vietnamese.load_samples(fake_vn(tmp_path / "b", splits=(None,)))  # no split folders
    assert sum(len(v) for v in samples.values()) == 24 and samples["test"] and samples["val"]


def test_recipes():
    records = vietnamese.load_recipes(to_vocab=lambda line: "rice" if "rice" in line else None)
    assert len(records) == 30
    assert len({vietnamese.class_slug(r["title"]) for r in records}) == 30
    xeo = next(r for r in records if r["title"] == "Banh xeo")
    assert xeo["ingredients"] == ["rice"] and xeo["instructions"]
    search = RecipeRetriever([{"title": "Rice salad", "ingredients": ["rice"], "raw_ingredients": [],
                               "instructions": ""}])
    search.add(records)
    assert search.search(["rice"], dish="Banh xeo", k=1)[0][1]["title"] == "Banh xeo"


def test_add_vietnamese(trained, tmp_path):
    from snap2recipe.models import load_classifier
    from snap2recipe.web_export import export_web

    ck = trained
    vn = fake_vn(tmp_path / "vn")
    subprocess.run([sys.executable, str(ROOT / "scripts/add_vietnamese.py"), "--classifier", str(ck / "cls/best.pt"),
                    "--vn-root", str(vn), "--fake-food101", "--image-size", "64", "--epochs", "5",
                    "--num-workers", "0", "--out-dir", str(tmp_path / "ck"), "--run-name", "vn"],
                   check=True, cwd=tmp_path)
    old, old_classes, _ = load_classifier(ck / "cls/best.pt")
    new, classes, _ = load_classifier(tmp_path / "ck/vn/best.pt")
    assert classes[:len(old_classes)] == old_classes and "banh_xeo" in classes
    assert all(torch.equal(a, b) for a, b in zip(old.backbone.state_dict().values(),
                                                 new.backbone.state_dict().values()))  # same CNN
    results = json.loads((tmp_path / "ck/vn/results.json").read_text())
    assert "test_acc_vietnamese" in results

    site = tmp_path / "site"
    info = export_web(tmp_path / "ck/vn/best.pt", ck / "ingr/ingredients.pt", ck / "rec/recipe.pt", site,
                      image_size=64)
    assert info["shared_backbone"]  # stage 3 still uses the same CNN: no retraining
    meta = json.loads((site / "meta.json").read_text())
    assert "banh_xeo" in meta["classes"]
    with gzip.open(site / "recipes_index.json.gz", "rt") as f:
        assert any(r["title"] == "Banh xeo" for r in json.load(f))
