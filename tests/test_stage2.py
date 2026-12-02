"""Stage 2 tests on the fake dataset."""
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from snap2recipe.data.recipes import (load_prepared, merge_meat_cuts, normalize_ingredient,  # noqa: E402
                                     prepare_recipes, protein_type)
from snap2recipe.inference import IngredientPredictor  # noqa: E402
from snap2recipe.models import IngredientModel  # noqa: E402


@pytest.mark.parametrize("line,expected", [
    ("2 Tbsp. finely chopped fresh parsley, divided", "parsley"),
    ("1 (3½–4-lb.) whole chicken", "chicken"),
    ("2¾ tsp. kosher salt, divided, plus more", "salt"),
    ("3 Tbsp. extra-virgin olive oil", "olive oil"),
    ("1 lb. boneless, skinless chicken thighs", "chicken thigh"),
    ("3 medium tomatoes", "tomato"),
    ("Lemon wedges (for serving)", "lemon"),
])
def test_normalize_ingredient(line, expected):
    assert normalize_ingredient(line) == expected


@pytest.mark.parametrize("name,merged,family", [
    ("chicken thigh", "chicken", "chicken"),
    ("ground beef", "beef", "beef"),
    ("pork shoulder", "pork", "pork"),
    ("chicken broth", "chicken broth", None),
    ("fish sauce", "fish sauce", None),
    ("salmon", "salmon", "fish"),
    ("bacon", "bacon", "pork"),
    ("shrimp", "shrimp", "seafood"),
    ("tomato", "tomato", None),
])
def test_meat_families(name, merged, family):
    assert merge_meat_cuts(name) == merged
    assert protein_type(name) == family


def test_prepare_recipes(fake_kaggle, tmp_path):
    records, vocab = prepare_recipes(fake_kaggle / "recipes.csv", fake_kaggle / "Food Images", tmp_path, min_count=1)
    assert len(records) == 60
    assert {"tomato", "garlic", "olive oil", "egg", "butter", "soy sauce", "chicken"} <= set(vocab)
    assert "chicken thigh" not in vocab
    assert {r["split"] for r in records} == {"train", "val", "test"}
    loaded, vocab2, _ = load_prepared(tmp_path)
    assert vocab2 == vocab and len(loaded) == 60


def test_embedding_head_shapes():
    vectors = torch.randn(12, 16)
    model = IngredientModel("simplecnn", 12, pretrained=False, ingredient_vectors=vectors).eval()
    assert model(torch.randn(2, 3, 64, 64)).shape == (2, 12)


def test_stage2_end_to_end(fake_kaggle, tmp_path):
    """Full stage 2 pipeline: prepare, word2vec, ingredient model, prediction."""
    py, prepared, ck = sys.executable, tmp_path / "recipes", tmp_path / "ck"
    subprocess.run([py, str(ROOT / "scripts/prepare_recipes.py"), "--root", str(fake_kaggle),
                    "--out-dir", str(prepared), "--min-count", "1"], check=True)
    subprocess.run([py, str(ROOT / "scripts/train_word2vec.py"), "--prepared-dir", str(prepared),
                    "--epochs", "2", "--dim", "16", "--out-dir", str(ck), "--run-name", "w2v"], check=True)
    subprocess.run([py, str(ROOT / "scripts/train_ingredients.py"), "--prepared-dir", str(prepared),
                    "--model", "simplecnn", "--word2vec", str(ck / "w2v/embeddings.pt"),
                    "--epochs", "2", "--freeze-epochs", "0", "--batch-size", "8", "--image-size", "64",
                    "--num-workers", "0", "--out-dir", str(ck), "--run-name", "ingr"], check=True)

    predictor = IngredientPredictor(ck / "ingr/ingredients.pt", image_size=64)
    items = predictor.predict(Image.new("RGB", (80, 80), (200, 30, 30)))
    assert 3 <= len(items) <= 15
    assert all(name in predictor.vocab and 0 <= p <= 1 for name, p in items)
    proteins = predictor.proteins(predictor.probabilities(Image.new("RGB", (80, 80), (60, 160, 60))))
    assert proteins[0][0] == "chicken"  # the only meat in the fake data
