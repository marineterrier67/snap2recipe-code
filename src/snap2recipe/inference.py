"""Prediction helpers for the demo (one class per stage)."""
from pathlib import Path

import torch
from PIL import Image

from .data import get_transforms
from .data.recipes import map_to_vocab, merge_meat_cuts, normalize_ingredient, protein_type
from .data.text import Tokenizer
from .models import load_classifier, load_ingredient_model, load_recipe_model
from .retrieval import RecipeRetriever


def prettify(class_name: str) -> str:
    return class_name.replace("_", " ").capitalize()


class DishPredictor:
    """Stage 1: photo -> top dishes."""

    def __init__(self, checkpoint_path=None, device="cpu", image_size=224, loaded=None):
        self.device = torch.device(device)
        if loaded is None:
            self.model, self.class_names, self.ckpt = load_classifier(checkpoint_path, map_location=self.device)
        else:
            (self.model, self.ckpt), self.class_names = loaded, loaded[1]["class_names"]
        self.model.to(self.device).eval()
        self.transform = get_transforms(train=False, image_size=image_size)

    @torch.no_grad()
    def features(self, image: Image.Image):
        """CNN feature map of the photo."""
        return self.model.forward_features(self.transform(image.convert("RGB")).unsqueeze(0).to(self.device))

    @torch.no_grad()
    def log_probs(self, image: Image.Image, features=None):
        """Food-101 log-probabilities (used to recognize custom dishes)."""
        feats = self.features(image) if features is None else features
        return torch.log_softmax(self.model.head(self.model.pool(feats).flatten(1)), dim=1)[0].cpu().numpy()

    @torch.no_grad()
    def predict(self, image: Image.Image, top_k=5, features=None):
        feats = self.features(image) if features is None else features
        probs = torch.softmax(self.model.head(self.model.pool(feats).flatten(1)), dim=1)[0]
        values, indices = probs.topk(min(top_k, len(self.class_names)))
        return {prettify(self.class_names[i]): float(v) for v, i in zip(values.tolist(), indices.tolist())}


class IngredientPredictor:
    """Stage 2: photo -> ingredients."""

    def __init__(self, checkpoint_path=None, device="cpu", image_size=224, loaded=None):
        self.device = torch.device(device)
        if loaded is None:
            self.model, self.ckpt = load_ingredient_model(checkpoint_path, map_location=self.device)
        else:
            self.model, self.ckpt = loaded
        self.model.to(self.device).eval()
        self.vocab = self.ckpt["vocab"]
        self.threshold = self.ckpt["threshold"]
        self.transform = get_transforms(train=False, image_size=image_size)
        # ingredient index -> meat or fish type
        self.families = {i: protein_type(name) for i, name in enumerate(self.vocab) if protein_type(name)}

    @torch.no_grad()
    def probabilities(self, image: Image.Image):
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        return torch.sigmoid(self.model(x))[0].cpu()

    def top_ingredients(self, probs, min_items=3, max_items=15):
        """Ingredients above the threshold, most likely first."""
        order = probs.argsort(descending=True).tolist()
        n = max(min_items, int((probs >= self.threshold).sum()))
        return [(self.vocab[i], float(probs[i])) for i in order[:min(n, max_items)]]

    def proteins(self, probs):
        """Meat or fish types, most likely first."""
        scores = {}
        for i, family in self.families.items():
            scores[family] = max(scores.get(family, 0.0), float(probs[i]))
        return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)

    def predict(self, image: Image.Image, min_items=3, max_items=15):
        return self.top_ingredients(self.probabilities(image), min_items, max_items)


def overlay_attention(image: Image.Image, weights, size=224):
    """Draw the attention map on the photo."""
    import matplotlib
    import numpy as np

    side = int(round(len(weights) ** 0.5))
    grid = torch.as_tensor(weights, dtype=torch.float).view(1, 1, side, side)
    heat = torch.nn.functional.interpolate(grid, size=(size, size), mode="bilinear", align_corners=False)[0, 0]
    heat = ((heat - heat.min()) / (heat.max() - heat.min() + 1e-8)).numpy()
    colored = matplotlib.colormaps["jet"](heat)[..., :3]
    resize, crop = get_transforms(False, size).transforms[:2]  # same crop as the model input
    photo = np.asarray(crop(resize(image.convert("RGB")))) / 255.0
    return Image.fromarray((255 * (0.55 * photo + 0.45 * colored)).astype("uint8"))


class RecipePredictor:
    """Stage 3: photo + ingredients -> recipe."""

    def __init__(self, checkpoint_path=None, device="cpu", image_size=224, loaded=None, retriever=None):
        self.device = torch.device(device)
        if loaded is None:
            self.model, self.ckpt = load_recipe_model(checkpoint_path, map_location=self.device)
            index_path = Path(checkpoint_path).parent / "recipes_index.json.gz"
            retriever = retriever or (RecipeRetriever.load(index_path) if index_path.exists() else None)
        else:
            self.model, self.ckpt = loaded
        self.retriever = retriever
        self.model.to(self.device).eval()
        self.tokenizer = Tokenizer(self.ckpt["tokenizer"])
        self.vocab = self.ckpt["ingredient_vocab"]
        self.index = {name: i + 1 for i, name in enumerate(self.vocab)}
        self.transform = get_transforms(train=False, image_size=image_size)
        # True if stage 3 uses the same CNN as stage 1
        self.shares_classifier_backbone = False

    def to_vocab(self, name):
        """Map a typed ingredient to a known one, e.g. '2 chicken breasts' -> 'chicken'."""
        if name in self.index:
            return name
        clean = merge_meat_cuts(normalize_ingredient(name))
        return map_to_vocab(clean, set(self.index)) if clean else None

    @torch.no_grad()
    def generate(self, image: Image.Image, ingredients, temperature=0.0, features=None):
        """Return the recipe text, the attention image and the unknown ingredients."""
        known, unknown = [], []
        for name in ingredients:
            mapped = self.to_vocab(name)
            (known if mapped else unknown).append(mapped or name)
        ids = torch.tensor([[self.index[n] for n in dict.fromkeys(known)] or [0]], device=self.device)
        x = None
        if features is None or not self.shares_classifier_backbone:
            x, features = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device), None
        tokens, attn = self.model.generate(x, ids, temperature=temperature, features=features)
        text = self.tokenizer.decode(tokens[0].tolist())
        heat = None
        if attn is not None:
            n = len(self.tokenizer.encode(text)) - 1  # number of generated words
            heat = overlay_attention(image, attn[0, :max(n, 1)].mean(0).cpu())
        return text, heat, unknown
