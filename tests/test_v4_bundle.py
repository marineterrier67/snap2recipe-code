"""Tests for the one-file bundle: same predictions as the checkpoints."""
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from snap2recipe.bundle import export_bundle, load_bundle  # noqa: E402
from snap2recipe.inference import DishPredictor, IngredientPredictor, RecipePredictor  # noqa: E402


@pytest.fixture(scope="module")
def trained(fake_kaggle, tmp_path_factory):
    """Train small models on fake data (stages 1, 2 and 3)."""
    tmp = tmp_path_factory.mktemp("v4")
    py, prepared, ck = sys.executable, tmp / "recipes", tmp / "ck"
    small = ["--image-size", "64", "--num-workers", "0", "--batch-size", "8", "--out-dir", str(ck)]
    subprocess.run([py, str(ROOT / "scripts/train_classifier.py"), "--fake-data", "--model", "simplecnn",
                    "--epochs", "1", *small, "--run-name", "cls"], check=True)
    subprocess.run([py, str(ROOT / "scripts/prepare_recipes.py"), "--root", str(fake_kaggle),
                    "--out-dir", str(prepared), "--min-count", "1"], check=True)
    init = ["--prepared-dir", str(prepared), "--init-from", str(ck / "cls/best.pt"), "--epochs", "1"]
    subprocess.run([py, str(ROOT / "scripts/train_ingredients.py"), *init, *small, "--run-name", "ingr"],
                   check=True)
    subprocess.run([py, str(ROOT / "scripts/train_recipes.py"), *init, *small, "--decoder", "transformer",
                    "--d-model", "32", "--num-layers", "1", "--min-word-count", "1", "--max-len", "30",
                    "--bleu-samples", "4", "--run-name", "rec"], check=True)
    return ck


def test_bundle_matches_checkpoints(trained, tmp_path):
    ck = trained
    info = export_bundle(ck / "cls/best.pt", ck / "ingr/ingredients.pt", ck / "rec/recipe.pt",
                         tmp_path / "models/snap2recipe_v4.pt")
    assert info["shared_backbone"] and info["recipes_index"]
    assert info["size_mb"] < 0.6 * info["before_mb"]  # float16 and one shared CNN

    dish, ingr, rec = load_bundle(info["path"])
    assert rec.model.backbone is dish.model.backbone and rec.shares_classifier_backbone
    image = Image.new("RGB", (90, 70), (60, 160, 60))
    for p in (dish, ingr, rec):
        p.transform = DishPredictor(ck / "cls/best.pt", image_size=64).transform

    ref_dish = DishPredictor(ck / "cls/best.pt", image_size=64).predict(image)
    got_dish = dish.predict(image, features=dish.features(image))
    assert list(got_dish) == list(ref_dish)
    assert all(abs(got_dish[k] - ref_dish[k]) < 1e-2 for k in ref_dish)

    ref_ingr = IngredientPredictor(ck / "ingr/ingredients.pt", image_size=64).probabilities(image)
    assert torch.allclose(ingr.probabilities(image), ref_ingr, atol=1e-2)

    ref_rec = RecipePredictor(ck / "rec/recipe.pt", image_size=64)
    names = ["chicken", "soy sauce"]
    ref_text = ref_rec.generate(image, names)[0]
    # stage 3 reuses the stage 1 features
    assert rec.generate(image, names, features=dish.features(image))[0] == ref_text
    assert rec.generate(image, names)[0] == ref_text
    assert rec.retriever is not None


def test_demo_builds_from_bundle(trained, tmp_path):
    from snap2recipe.demo import build_demo

    ck = trained
    path = export_bundle(ck / "cls/best.pt", ck / "ingr/ingredients.pt", ck / "rec/recipe.pt",
                         tmp_path / "snap2recipe_v4.pt")["path"]
    assert build_demo(*load_bundle(path, image_size=64)) is not None


def test_deploy_space_folder(trained, tmp_path):
    ck, out = trained, tmp_path / "space"
    subprocess.run([sys.executable, str(ROOT / "scripts/deploy_space.py"), "--out", str(out),
                    "--classifier", str(ck / "cls/best.pt"), "--ingredients", str(ck / "ingr/ingredients.pt"),
                    "--recipe", str(ck / "rec/recipe.pt")], check=True)
    for f in ("app.py", "requirements.txt", "README.md", "models/snap2recipe_v4.pt",
              "models/recipes_index.json.gz", "src/snap2recipe/demo.py"):
        assert (out / f).exists(), f
    assert "sdk: gradio" in (out / "README.md").read_text()
    # the Space app works with the bundle only
    code = ("import sys; sys.path.insert(0, 'src'); from snap2recipe.bundle import load_bundle; "
            "d, i, r = load_bundle('models/snap2recipe_v4.pt'); print(len(i.vocab), r.retriever is not None)")
    result = subprocess.run([sys.executable, "-c", code], cwd=out, check=True, capture_output=True, text=True)
    assert result.stdout.split()[1] == "True"
