"""Same predictors as inference.py, but with ONNX models (no torch).

Used by the Gradio app on Render: it needs less memory.
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from .data.ingredient_names import map_to_vocab, merge_meat_cuts, normalize_ingredient
from .data.text import Tokenizer
from .retrieval import RecipeRetriever


def prettify(class_name):
    return class_name.replace("_", " ").capitalize()


def _session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1          # free servers have little CPU
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False      # use less memory
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


class _Preprocess:
    """Resize, crop and normalize the photo (same as torchvision)."""

    def __init__(self, meta, size=None):
        self.size = size or meta["image_size"]
        self.resize = int(self.size * 256 / 224) if size else meta["resize"]
        self.mean = np.array(meta["mean"], np.float32)[:, None, None]
        self.std = np.array(meta["std"], np.float32)[:, None, None]

    def crop(self, image):
        image = image.convert("RGB")
        w, h = image.size
        if w <= h:
            nw, nh = self.resize, int(self.resize * h / w)
        else:
            nw, nh = int(self.resize * w / h), self.resize
        image = image.resize((nw, nh), Image.BILINEAR)
        left, top = int(round((nw - self.size) / 2)), int(round((nh - self.size) / 2))
        return image.crop((left, top, left + self.size, top + self.size))

    def __call__(self, image):
        x = np.asarray(self.crop(image), np.float32).transpose(2, 0, 1) / 255.0
        return ((x - self.mean) / self.std)[None].astype(np.float32)


class OnnxDishPredictor:
    def __init__(self, models_dir, meta):
        self.session = _session(Path(models_dir) / "classifier.onnx")
        self.class_names = meta["classes"]
        self.preprocess = _Preprocess(meta)
        self._cache = (None, None)

    def _run(self, image):
        if self._cache[0] is not image:
            self._cache = (image, self.session.run(None, {"image": self.preprocess(image)}))
        return self._cache[1]

    def features(self, image):
        return self._run(image)[1]

    def log_probs(self, image, features=None):
        """Food-101 log-probabilities (used to recognize custom dishes)."""
        return np.log(np.maximum(self._run(image)[0][0].astype(np.float64), 1e-30))

    def predict(self, image, top_k=5, features=None):
        probs = self._run(image)[0][0]
        order = np.argsort(-probs)[:top_k]
        return {prettify(self.class_names[i]): float(probs[i]) for i in order}


class OnnxIngredientPredictor:
    def __init__(self, models_dir, meta):
        self.session = _session(Path(models_dir) / "ingredients.onnx")
        self.vocab = meta["ingredients"]["vocab"]
        self.threshold = meta["ingredients"]["threshold"]
        self.families = {int(i): f for i, f in meta["ingredients"]["families"].items()}
        self.preprocess = _Preprocess(meta)

    def probabilities(self, image):
        return self.session.run(None, {"image": self.preprocess(image)})[0][0]

    def top_ingredients(self, probs, min_items=3, max_items=15):
        order = np.argsort(-probs, kind="stable")
        n = max(min_items, int((probs >= self.threshold).sum()))
        return [(self.vocab[i], float(probs[i])) for i in order[:min(n, max_items)]]

    def proteins(self, probs):
        scores = {}
        for i, family in self.families.items():
            scores[family] = max(scores.get(family, 0.0), float(probs[i]))
        return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)

    def predict(self, image, min_items=3, max_items=15):
        return self.top_ingredients(self.probabilities(image), min_items, max_items)


def _jet(x):
    """Jet colormap (blue -> red)."""
    return np.clip(np.stack([1.5 - np.abs(4 * x - 3), 1.5 - np.abs(4 * x - 2), 1.5 - np.abs(4 * x - 1)], -1), 0, 1)


class OnnxRecipePredictor:
    def __init__(self, models_dir, meta, retriever=None):
        models_dir = Path(models_dir)
        rec = meta["recipe"]
        self.encoder = _session(models_dir / "recipe_encoder.onnx")
        self.step = _session(models_dir / "recipe_step.onnx")
        self.shares_classifier_backbone = rec["shares_backbone"]
        self.backbone = None if self.shares_classifier_backbone else _session(models_dir / "recipe_backbone.onnx")
        self.tokenizer = Tokenizer(rec["itos"][4:])
        self.bos, self.eos, self.max_len, self.n_regions = rec["bos"], rec["eos"], rec["max_len"], rec["n_regions"]
        self.vocab = meta["ingredients"]["vocab"]
        self.index = {name: i + 1 for i, name in enumerate(self.vocab)}
        self.preprocess = _Preprocess(meta)
        self.overlay_crop = _Preprocess(meta, size=224).crop  # same size as the PyTorch demo
        self.retriever = retriever
        self.rng = np.random.default_rng()

    def to_vocab(self, name):
        if name in self.index:
            return name
        clean = merge_meat_cuts(normalize_ingredient(name))
        return map_to_vocab(clean, set(self.index)) if clean else None

    def generate(self, image, ingredients, temperature=0.0, features=None, no_repeat_ngram=3):
        known, unknown = [], []
        for name in ingredients:
            mapped = self.to_vocab(name)
            (known if mapped else unknown).append(mapped or name)
        ids = np.array([[self.index[n] for n in dict.fromkeys(known)] or [0]], np.int64)
        if self.backbone is not None:  # stage 3 has its own CNN
            features = self.backbone.run(None, {"image": self.preprocess(image)})[0]
        elif features is None:
            raise ValueError("pass the stage 1 features: dish_predictor.features(image)")
        memory, mem_pad = self.encoder.run(None, {"features": features, "ingredients": ids})

        tokens, attn = [self.bos], []
        for _ in range(self.max_len - 1):
            logits, weights = self.step.run(None, {"tokens": np.array([tokens], np.int64), "memory": memory,
                                                   "mem_pad": mem_pad})
            logits, weights = logits[0].astype(np.float64), weights[0]
            attn.append(weights / max(weights.sum(), 1e-8))
            logits[0] = -np.inf  # never predict <pad>
            if no_repeat_ngram and len(tokens) >= no_repeat_ngram:
                n = no_repeat_ngram
                prefix = tuple(tokens[-(n - 1):])
                banned = [tokens[i + n - 1] for i in range(len(tokens) - n + 1)
                          if tuple(tokens[i:i + n - 1]) == prefix]
                logits[banned] = -np.inf
            if temperature > 0:
                p = np.exp((logits - logits.max()) / temperature)
                nxt = int(self.rng.choice(len(p), p=p / p.sum()))
            else:
                nxt = int(logits.argmax())
            tokens.append(nxt)
            if nxt == self.eos:
                break
        text = self.tokenizer.decode(tokens[1:])
        n = len(self.tokenizer.encode(text)) - 1
        heat = self.overlay(image, np.mean(attn[:max(n, 1)], 0))
        return text, heat, unknown

    def overlay(self, image, weights):
        side = int(round(len(weights) ** 0.5))
        size = 224
        grid = Image.fromarray(weights.reshape(side, side).astype(np.float32), mode="F")
        heat = np.asarray(grid.resize((size, size), Image.BILINEAR), np.float32)
        heat = (heat - heat.min()) / (heat.max() - heat.min() + 1e-8)
        photo = np.asarray(self.overlay_crop(image), np.float32) / 255.0
        return Image.fromarray((255 * (0.55 * photo + 0.45 * _jet(heat))).astype("uint8"))


def load_onnx_predictors(site_dir):
    """Load the three ONNX predictors."""
    site_dir = Path(site_dir)
    meta = json.loads((site_dir / "meta.json").read_text())
    models = site_dir / "models"
    index = site_dir / "recipes_index.json.gz"
    retriever = RecipeRetriever.load(index) if index.exists() else None
    return (OnnxDishPredictor(models, meta), OnnxIngredientPredictor(models, meta),
            OnnxRecipePredictor(models, meta, retriever))
