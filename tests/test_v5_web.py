"""Tests for the browser demo: the ONNX models give the same outputs as PyTorch.

The last test opens the page in Chromium (needs node, playwright and ORT_WEB_DIST).
"""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
from test_v4_bundle import trained  # noqa: E402,F401

from snap2recipe.models import load_classifier, load_ingredient_model, load_recipe_model  # noqa: E402
from snap2recipe.web_export import RecipeStepWeb, export_web  # noqa: E402

ort = pytest.importorskip("onnxruntime")


@pytest.fixture(scope="module")
def site(trained, tmp_path_factory):
    ck = trained
    out = tmp_path_factory.mktemp("v5") / "site"
    info = export_web(ck / "cls/best.pt", ck / "ingr/ingredients.pt", ck / "rec/recipe.pt", out, image_size=64)
    assert info["shared_backbone"] and info["recipes_index"]
    return ck, out


def test_site_files(site):
    _, out = site
    for f in ["index.html", "app.js", "style.css", "meta.json", "recipes_index.json.gz",
              "models/classifier.onnx", "models/ingredients.onnx", "models/recipe_encoder.onnx",
              "models/recipe_step.onnx"]:
        assert (out / f).exists(), f
    meta = json.loads((out / "meta.json").read_text())
    assert meta["recipe"]["shares_backbone"] and meta["classes"] and meta["ingredients"]["vocab"]


def test_onnx_matches_torch(site):
    ck, out = site
    image = torch.randn(1, 3, 64, 64)
    cls, _, _ = load_classifier(ck / "cls/best.pt")
    ingr, _ = load_ingredient_model(ck / "ingr/ingredients.pt")
    rec, _ = load_recipe_model(ck / "rec/recipe.pt")
    run = lambda name, **kw: ort.InferenceSession(str(out / "models" / name)).run(None, kw)  # noqa: E731
    with torch.no_grad():
        feats = cls.forward_features(image)
        ref_p = cls.head(cls.pool(feats).flatten(1)).softmax(-1)
        probs, feats_onnx = run("classifier.onnx", image=image.numpy())
        assert np.abs(probs - ref_p.numpy()).max() < 0.02  # int8 weights
        ref_i = torch.sigmoid(ingr(image))
        (ip,) = run("ingredients.onnx", image=image.numpy())
        assert np.abs(ip - ref_i.numpy()).max() < 0.02

        ingredients = torch.tensor([[4, 5]])
        memory, pad, n_regions = rec.encode(None, ingredients, feats)
        tokens = torch.tensor([[1, 7, 8, 9, 10]])
        # our decoder step gives the same result as PyTorch
        step_logits, attn = RecipeStepWeb(rec, n_regions).eval()(tokens, memory, pad)
        rec.eval()
        ref_logits = rec.out(rec._transformer(tokens, rec.init_state(memory, pad))[:, -1])
        assert torch.allclose(step_logits, ref_logits, atol=1e-4)
        assert attn.shape == (1, n_regions)
        mem_o, pad_o = run("recipe_encoder.onnx", features=feats.numpy(), ingredients=ingredients.numpy())
        logits_o, attn_o = run("recipe_step.onnx", tokens=tokens.numpy(), memory=mem_o, mem_pad=pad_o)
        assert logits_o.shape == tuple(step_logits.shape)
        assert np.abs(logits_o - step_logits.numpy()).max() < 0.05 * max(1.0, float(step_logits.abs().max()))
        # works with another length
        logits_short, _ = run("recipe_step.onnx", tokens=tokens[:, :2].numpy(), memory=mem_o, mem_pad=pad_o)
        assert logits_short.shape == logits_o.shape


def test_in_browser(site, tmp_path):
    dist = os.environ.get("ORT_WEB_DIST")
    if not (dist and shutil.which("node")):
        pytest.skip("set ORT_WEB_DIST and install node + playwright to run the browser check")
    from PIL import Image
    _, out = site
    photo = tmp_path / "photo.jpg"
    Image.new("RGB", (120, 90), (60, 160, 60)).save(photo)
    env = dict(os.environ, NODE_PATH=os.environ.get("NODE_PATH", ""))
    res = subprocess.run(["node", str(ROOT / "tests/web_browser_check.js"), str(out), str(photo), dist],
                         capture_output=True, text=True, timeout=300, env=env)
    assert res.returncode == 0, res.stderr
    result = json.loads(res.stdout.strip().splitlines()[-1])
    assert result["status"].startswith("Done") and not result["errors"], result
    assert result["steps"] and result["dishes"]
