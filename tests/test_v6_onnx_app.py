"""Tests for the ONNX Gradio app: same results as the PyTorch demo."""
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

pytest.importorskip("onnxruntime")
from snap2recipe.inference import DishPredictor, IngredientPredictor, RecipePredictor  # noqa: E402
from snap2recipe.onnx_predictors import load_onnx_predictors  # noqa: E402
from snap2recipe.web_export import export_web  # noqa: E402


@pytest.fixture(scope="module")
def site(trained, tmp_path_factory):
    out = tmp_path_factory.mktemp("v6") / "web_space"
    export_web(trained / "cls/best.pt", trained / "ingr/ingredients.pt", trained / "rec/recipe.pt", out,
               image_size=64)
    return trained, out


def test_onnx_predictors_match_torch(site):
    ck, out = site
    dish, ingr, rec = load_onnx_predictors(out)
    t_dish = DishPredictor(ck / "cls/best.pt", image_size=64)
    t_ingr = IngredientPredictor(ck / "ingr/ingredients.pt", image_size=64)
    t_rec = RecipePredictor(ck / "rec/recipe.pt", image_size=64)
    t_rec.shares_classifier_backbone = True
    assert rec.shares_classifier_backbone and rec.retriever is not None
    for color, names in [((200, 30, 30), ["egg", "butter"]),
                         ((60, 160, 60), ["2 boneless chicken breasts", "soy sauce", "unicorn"])]:
        image = Image.new("RGB", (100, 80), color)
        got, ref = dish.predict(image, features=dish.features(image)), t_dish.predict(image)
        assert list(got)[0] == list(ref)[0]
        assert all(abs(got[k] - ref[k]) < 0.02 for k in ref if k in got)
        p, p_ref = ingr.probabilities(image), t_ingr.probabilities(image).numpy()
        assert np.abs(p - p_ref).max() < 0.02
        assert ingr.proteins(p)[0][0] == t_ingr.proteins(t_ingr.probabilities(image))[0][0]
        text, heat, unknown = rec.generate(image, names, features=dish.features(image))
        ref_text, ref_heat, ref_unknown = t_rec.generate(image, names, features=t_dish.features(image))
        assert text == ref_text and unknown == ref_unknown
        assert heat.size == ref_heat.size
        assert np.abs(np.asarray(heat, float) - np.asarray(ref_heat, float)).mean() < 8


def test_render_app_folder(site, tmp_path):
    _, out = site
    app = tmp_path / "render_app"
    subprocess.run([sys.executable, str(ROOT / "scripts/deploy_render.py"), "--site", str(out),
                    "--out", str(app)], check=True)
    for f in ["app.py", "requirements.txt", "Dockerfile", "web_space/meta.json",
              "web_space/models/classifier.onnx", "snap2recipe/onnx_predictors.py"]:
        assert (app / f).exists(), f
    # the app must work without torch
    code = ("import sys; sys.modules['torch'] = None; sys.path.insert(0, sys.argv[1]);"
            "from snap2recipe.demo import build_demo, load_onnx;"
            "build_demo(*load_onnx(sys.argv[1] + '/web_space')); print('ok')")
    res = subprocess.run([sys.executable, "-c", code, str(app)], capture_output=True, text=True)
    assert res.returncode == 0 and "ok" in res.stdout, res.stderr
