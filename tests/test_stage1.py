"""Stage 1 tests (CPU, no download).  Run: pytest -q"""
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from snap2recipe.inference import DishPredictor  # noqa: E402
from snap2recipe.models import FoodClassifier, save_classifier  # noqa: E402
from snap2recipe.utils import EarlyStopping  # noqa: E402


@pytest.mark.parametrize("name,dim", [("simplecnn", 512), ("resnet18", 512), ("efficientnet_b0", 1280)])
def test_shapes(name, dim):
    model = FoodClassifier(name, num_classes=101, pretrained=False).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert model.forward_features(x).shape == (2, dim, 7, 7)
        assert model(x).shape == (2, 101)


def test_freeze_backbone():
    model = FoodClassifier("resnet18", 10, pretrained=False)
    model.freeze_backbone(True)
    assert not any(p.requires_grad for p in model.backbone.parameters())
    assert all(p.requires_grad for p in model.head.parameters())


def test_early_stopping():
    es = EarlyStopping(patience=2, mode="max")
    for v in [0.5, 0.6, 0.55, 0.58]:
        es.step(v)
    assert es.best == 0.6 and es.should_stop


def test_predictor_roundtrip(tmp_path):
    model = FoodClassifier("simplecnn", 3, pretrained=False)
    path = tmp_path / "best.pt"
    save_classifier(model, path, ["apple_pie", "pho", "sushi"])
    pred = DishPredictor(path).predict(Image.new("RGB", (300, 200), "orange"), top_k=2)
    assert list(pred)[0] in {"Apple pie", "Pho", "Sushi"}
    assert len(pred) == 2 and 0 < sum(pred.values()) <= 1 + 1e-6


def test_train_script_fake_data(tmp_path):
    cmd = [sys.executable, str(ROOT / "scripts/train_classifier.py"), "--fake-data", "--model", "simplecnn",
           "--epochs", "2", "--batch-size", "8", "--image-size", "64", "--num-workers", "0",
           "--out-dir", str(tmp_path), "--run-name", "smoke"]
    subprocess.run(cmd, check=True)
    assert (tmp_path / "smoke" / "best.pt").exists()
    assert (tmp_path / "smoke" / "results.json").exists()
