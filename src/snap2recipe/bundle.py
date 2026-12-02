"""Pack the three trained models into one smaller file (float16, shared CNN) for the demo."""
import shutil
from pathlib import Path

import torch

from .inference import DishPredictor, IngredientPredictor, RecipePredictor
from .models import FoodClassifier, IngredientModel, RecipeModel
from .retrieval import RecipeRetriever

FORMAT = "snap2recipe-bundle"
VERSION = 4


def _half(state_dict):
    return {k: v.half() if v.is_floating_point() else v for k, v in state_dict.items()}


def _float(state_dict):
    return {k: v.float() if v.is_floating_point() else v for k, v in state_dict.items()}


def _backbone(state_dict):
    return {k: v for k, v in state_dict.items() if k.startswith("backbone.")}


def same_backbone(sd_a, sd_b):
    a, b = _backbone(sd_a), _backbone(sd_b)
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def export_bundle(classifier_path, ingredients_path, recipe_path, out_path, half=True):
    """Write the bundle file and return its size."""
    load = lambda p: torch.load(p, map_location="cpu", weights_only=False)  # noqa: E731
    convert = _half if half else (lambda sd: sd)
    cls, ingr, rec = load(classifier_path), load(ingredients_path), load(recipe_path)

    shared = same_backbone(cls["state_dict"], rec["state_dict"])
    rec_sd = {k: v for k, v in rec["state_dict"].items() if not (shared and k.startswith("backbone."))}
    bundle = {
        "format": FORMAT, "version": VERSION,
        "classifier": {"model_name": cls["model_name"], "num_classes": cls["num_classes"],
                       "class_names": cls["class_names"], "state_dict": convert(cls["state_dict"])},
        "ingredients": {k: ingr[k] for k in ("model_name", "head_type", "emb_dim", "vocab", "threshold")}
        | {"state_dict": convert(ingr["state_dict"])},
        "recipe": {"config": rec["config"], "tokenizer": rec["tokenizer"], "ingredient_vocab": rec["ingredient_vocab"],
                   "shares_classifier_backbone": shared, "state_dict": convert(rec_sd)},
        "metrics": {name: {k: v for k, v in ck.items() if k in ("epoch", "val_acc", "val_f1", "val_perplexity")}
                    for name, ck in (("classifier", cls), ("ingredients", ingr), ("recipe", rec))},
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, out_path)

    index = Path(recipe_path).parent / "recipes_index.json.gz"
    if index.exists():
        shutil.copy(index, out_path.parent / "recipes_index.json.gz")
    before = sum(Path(p).stat().st_size for p in (classifier_path, ingredients_path, recipe_path))
    return {"path": str(out_path), "size_mb": out_path.stat().st_size / 2**20, "before_mb": before / 2**20,
            "shared_backbone": shared, "recipes_index": index.exists()}


def load_bundle(path, device="cpu", image_size=224):
    """Load the bundle and return the three predictors."""
    b = torch.load(path, map_location="cpu", weights_only=False)
    if b.get("format") != FORMAT:
        raise ValueError(f"{path} is not a Snap2Recipe bundle (make one with scripts/export_bundle.py)")

    c = b["classifier"]
    classifier = FoodClassifier(c["model_name"], c["num_classes"], pretrained=False)
    classifier.load_state_dict(_float(c["state_dict"]))
    dish = DishPredictor(device=device, image_size=image_size, loaded=(classifier.eval(), c))

    i = b["ingredients"]
    vectors = torch.zeros(len(i["vocab"]), i["emb_dim"]) if i["head_type"] == "word2vec" else None
    ingr_model = IngredientModel(i["model_name"], len(i["vocab"]), pretrained=False, ingredient_vectors=vectors)
    ingr_model.load_state_dict(_float(i["state_dict"]))
    ingredients = IngredientPredictor(device=device, image_size=image_size, loaded=(ingr_model.eval(), i))

    r = b["recipe"]
    cfg = dict(r["config"])
    w2v_dim = cfg.pop("w2v_dim", None)
    vectors = torch.zeros(len(r["ingredient_vocab"]), w2v_dim) if w2v_dim else None
    rec_model = RecipeModel(pretrained=False, ingredient_vectors=vectors, **cfg)
    state = _float(r["state_dict"])
    if r["shares_classifier_backbone"]:
        rec_model.backbone = classifier.backbone  # stages 1 and 3 use the same CNN
        missing, unexpected = rec_model.load_state_dict(state, strict=False)
        if unexpected or any(not k.startswith("backbone.") for k in missing):
            raise RuntimeError(f"bundle recipe weights do not match: {missing[:3]} {unexpected[:3]}")
    else:
        rec_model.load_state_dict(state)
    index = Path(path).parent / "recipes_index.json.gz"
    retriever = RecipeRetriever.load(index) if index.exists() else None
    recipe = RecipePredictor(device=device, image_size=image_size, loaded=(rec_model.eval(), r), retriever=retriever)
    recipe.shares_classifier_backbone = r["shares_classifier_backbone"]
    return dish, ingredients, recipe
