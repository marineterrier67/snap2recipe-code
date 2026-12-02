"""Stage 3 tests on the fake dataset."""
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from snap2recipe.data.text import Tokenizer, detokenize, tokenize_text  # noqa: E402
from snap2recipe.metrics import corpus_bleu  # noqa: E402
from snap2recipe.models import DECODERS, RecipeModel  # noqa: E402
from snap2recipe.retrieval import RecipeRetriever  # noqa: E402


def test_tokenizer_roundtrip():
    text = "Preheat oven to 350°F. Mix the flour (and sugar), then bake 8-10 minutes; let cool."
    tok = Tokenizer.build([text], min_count=1)
    assert tok.decode(tok.encode(text)) == text
    assert detokenize(tokenize_text("serve. enjoy!")) == "Serve. Enjoy!"


def test_bleu():
    ref = "cook the pasta in salted water".split()
    assert corpus_bleu([ref], [ref])["bleu4"] == pytest.approx(1.0)
    assert corpus_bleu([ref], ["bake the cake".split()])["bleu4"] == 0.0


def test_retriever_prefers_rare_shared_ingredients():
    recipes = [{"title": "Tomato pasta", "ingredients": ["tomato", "pasta", "salt"], "raw_ingredients": [],
                "instructions": ""},
               {"title": "Saffron rice", "ingredients": ["saffron", "rice", "salt"], "raw_ingredients": [],
                "instructions": ""},
               {"title": "Plain rice", "ingredients": ["rice", "salt"], "raw_ingredients": [], "instructions": ""}]
    best = RecipeRetriever(recipes).search(["saffron", "salt"], k=1)[0][1]
    assert best["title"] == "Saffron rice"


@pytest.mark.parametrize("decoder", DECODERS)
def test_decoder_shapes(decoder):
    model = RecipeModel("simplecnn", 10, 40, decoder=decoder, d_model=32, max_len=12, pretrained=False)
    images, ingredients = torch.randn(2, 3, 64, 64), torch.tensor([[1, 2, 3], [4, 0, 0]])
    tokens = torch.randint(1, 40, (2, 9))
    assert model(images, ingredients, tokens).shape == (2, 9, 40)
    ids, attn = model.eval().generate(images, ingredients)
    assert ids.shape[0] == 2 and ids.shape[1] <= 11
    if decoder == "lstm":
        assert attn is None
    else:  # attention weights sum to 1
        assert attn.shape[-1] == 4 and torch.allclose(attn.sum(-1), torch.ones(attn.shape[:2]), atol=1e-4)


@pytest.mark.parametrize("decoder", DECODERS)
def test_stage3_end_to_end(fake_kaggle, tmp_path, decoder):
    """Full stage 3 pipeline with edited ingredients."""
    from snap2recipe.inference import RecipePredictor

    py, prepared, ck = sys.executable, tmp_path / "recipes", tmp_path / "ck"
    subprocess.run([py, str(ROOT / "scripts/prepare_recipes.py"), "--root", str(fake_kaggle),
                    "--out-dir", str(prepared), "--min-count", "1"], check=True)
    subprocess.run([py, str(ROOT / "scripts/train_recipes.py"), "--prepared-dir", str(prepared),
                    "--model", "simplecnn", "--decoder", decoder, "--d-model", "32", "--num-layers", "1",
                    "--epochs", "2", "--batch-size", "8", "--image-size", "64", "--num-workers", "0",
                    "--min-word-count", "1", "--max-len", "40", "--bleu-samples", "8",
                    "--out-dir", str(ck), "--run-name", "r"], check=True)
    for f in ("recipe.pt", "results.json", "samples.json", "recipes_index.json.gz"):
        assert (ck / "r" / f).exists()

    predictor = RecipePredictor(ck / "r/recipe.pt", image_size=64)
    assert predictor.to_vocab("2 boneless chicken breasts") == "chicken"
    text, heat, unknown = predictor.generate(Image.new("RGB", (80, 80), (60, 160, 60)),
                                             ["chicken", "soy sauce", "dragon fruit"])
    assert isinstance(text, str) and unknown == ["dragon fruit"]
    assert (heat is None) == (decoder == "lstm")
    best = predictor.retriever.search(["chicken", "soy sauce"], k=1)[0][1]
    assert "chicken" in best["ingredients"]


def test_demo_builds(fake_kaggle, tmp_path):
    """The Gradio app runs with the three models."""
    from snap2recipe import demo as demo_app
    from snap2recipe.inference import IngredientPredictor, RecipePredictor
    py, prepared, ck = sys.executable, tmp_path / "recipes", tmp_path / "ck"
    common = ["--prepared-dir", str(prepared), "--model", "simplecnn", "--epochs", "1", "--batch-size", "8",
              "--image-size", "64", "--num-workers", "0", "--out-dir", str(ck)]
    subprocess.run([py, str(ROOT / "scripts/prepare_recipes.py"), "--root", str(fake_kaggle),
                    "--out-dir", str(prepared), "--min-count", "1"], check=True)
    subprocess.run([py, str(ROOT / "scripts/train_ingredients.py"), *common, "--run-name", "i"], check=True)
    subprocess.run([py, str(ROOT / "scripts/train_recipes.py"), *common, "--decoder", "lstm_attn",
                    "--d-model", "32", "--min-word-count", "1", "--max-len", "40", "--bleu-samples", "4",
                    "--run-name", "r"], check=True)
    demo = demo_app.build_demo(None, IngredientPredictor(ck / "i/ingredients.pt", image_size=64),
                               RecipePredictor(ck / "r/recipe.pt", image_size=64))
    assert demo is not None
