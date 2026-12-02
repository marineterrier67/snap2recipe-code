"""Tests for your own dishes (added without retraining)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from test_v4_bundle import trained  # noqa: E402,F401

from snap2recipe.custom_dishes import CustomDishes  # noqa: E402

N = 101


def fake_log_probs(image):
    """Fake Food-101 scores from the photo colour: red = a clear Food-101 dish (class 0),
    yellow = an unknown dish (spread over classes 3 and 7), blue = another unknown dish."""
    r, g, b = np.asarray(image.convert("RGB"), float).reshape(-1, 3).mean(0)
    rng = np.random.default_rng(int(r + g + b))
    z = rng.normal(0, 0.3, N)
    if r > 150 and g < 100:
        z[0] += 9
    elif r > 150 and g > 150:
        z[3] += 3
        z[7] += 2.5
        z[20] -= 2
    else:
        z[50] += 3
        z[60] += 2.5
    return z - np.log(np.exp(z).sum())


def photo(colour, seed=0):
    rng = np.random.default_rng(seed)
    pixels = np.clip(np.array(colour) + rng.integers(-10, 10, (40, 40, 3)), 0, 255).astype("uint8")
    return Image.fromarray(pixels)


def test_add_match_reload(tmp_path):
    custom = CustomDishes(tmp_path / "custom_dishes")
    custom.add("Banh xeo", [photo((230, 200, 40), s) for s in range(4)], "200 g rice flour\n- 2 eggs",
               "Mix. Fry.", fake_log_probs, to_vocab=lambda n: "egg" if "egg" in n else None)
    assert custom.names() == ["Banh xeo"]
    assert custom.recipe("Banh xeo")["ingredients"] == ["egg"]

    name, score = custom.match(fake_log_probs(photo((228, 205, 45), 9)))
    assert name == "Banh xeo" and score > 0.9                    # a new photo of the dish
    assert custom.match(fake_log_probs(photo((220, 30, 30))))[1] < 0.1  # a clear Food-101 dish
    assert custom.match(fake_log_probs(photo((40, 60, 220))))[1] < 0.1  # another unknown dish

    dishes = custom.combine({"Pizza": 0.5, "Omelette": 0.3, "Crepe": 0.2}, fake_log_probs(photo((230, 200, 40), 5)))
    assert list(dishes)[0] == "Banh xeo" and len(dishes) == 3

    calls = []
    again = CustomDishes(tmp_path / "custom_dishes").load(lambda im: calls.append(1) or fake_log_probs(im))
    assert again.names() == ["Banh xeo"] and not calls             # profiles are read from the cache
    again.remove("Banh xeo")
    assert not len(again) and not any((tmp_path / "custom_dishes").iterdir())


def test_json_round_trip(tmp_path):
    custom = CustomDishes(tmp_path / "c")
    custom.add("Pho", [photo((40, 60, 220), s) for s in range(3)], "noodles", "Cook.", fake_log_probs)
    custom.to_json(tmp_path / "c.json")
    loaded = CustomDishes.from_json(tmp_path / "c.json")
    image = photo((40, 60, 220), 7)
    assert loaded.match(fake_log_probs(image))[0] == "Pho"
    assert abs(loaded.match(fake_log_probs(image))[1] - custom.match(fake_log_probs(image))[1]) < 1e-3


def test_demo_and_exports(trained, tmp_path):
    from snap2recipe import demo as demo_app
    from snap2recipe.inference import DishPredictor, IngredientPredictor, RecipePredictor
    from snap2recipe.web_export import export_web

    ck = trained
    dish = DishPredictor(ck / "cls/best.pt", image_size=64)
    ingr = IngredientPredictor(ck / "ingr/ingredients.pt", image_size=64)
    rec = RecipePredictor(ck / "rec/recipe.pt", image_size=64)
    folder = tmp_path / "custom_dishes"
    custom = demo_app.load_custom(folder, dish, rec)
    custom.add("Banh xeo", [photo((250, 250, 250), s) for s in range(3)], "2 eggs\nrice flour", "Fry.",
               dish.log_probs, rec.to_vocab)
    demo = demo_app.build_demo(dish, ingr, rec, custom=custom)
    labels = [c.get("props", {}).get("label") for c in demo.config["components"]]
    assert "Dish name" in labels and "Photos of the dish" in labels   # the "Add a dish" tab

    # reloading in the app adds the recipe to the closest-recipe search
    rec2 = RecipePredictor(ck / "rec/recipe.pt", image_size=64)
    demo_app.load_custom(folder, dish, rec2)
    assert any(r["title"] == "Banh xeo" for r in rec2.retriever.recipes)

    site = tmp_path / "web_space"
    info = export_web(ck / "cls/best.pt", ck / "ingr/ingredients.pt", ck / "rec/recipe.pt", site, image_size=64,
                      custom_dir=folder)
    assert info["custom_dishes"] == 1
    data = json.loads((site / "custom_dishes.json").read_text())
    assert data["dishes"][0]["name"] == "Banh xeo" and len(data["dishes"][0]["prototype"]) == len(dish.class_names)

    app = tmp_path / "render_app"
    subprocess.run([sys.executable, str(ROOT / "scripts/deploy_render.py"), "--site", str(site), "--out", str(app),
                    "--custom-dishes", str(folder)], check=True)
    assert (app / "custom_dishes" / "banh_xeo" / "profiles.npz").exists()
    code = ("import sys; sys.modules['torch'] = None; sys.path.insert(0, sys.argv[1]);"
            "from snap2recipe.demo import load_onnx, load_custom;"
            "p = load_onnx(sys.argv[1] + '/web_space'); c = load_custom(sys.argv[1] + '/custom_dishes', p[0], p[2]);"
            "print(c.names())")
    res = subprocess.run([sys.executable, "-c", code, str(app)], capture_output=True, text=True)
    assert res.returncode == 0 and "Banh xeo" in res.stdout, res.stderr

    dist = os.environ.get("ORT_WEB_DIST")
    if dist and shutil.which("node"):  # browser demo with the custom dish
        white = tmp_path / "white.jpg"
        photo((250, 250, 250), 11).save(white)
        res = subprocess.run(["node", str(ROOT / "tests/web_browser_check.js"), str(site), str(white), dist],
                             capture_output=True, text=True, timeout=300)
        assert res.returncode == 0, res.stderr
        result = json.loads(res.stdout.strip().splitlines()[-1])
        assert not result["errors"] and len(result["dishes"]) <= 3, result
