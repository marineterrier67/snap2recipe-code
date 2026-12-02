"""Add your own dishes (photos + recipe) without retraining.

Each photo is described by its Food-101 scores (log-probabilities, centered and normalized).
A new dish is the mean of its photos (a prototype). A new photo is your dish when it is
closer to the prototype than to any Food-101 dish (cosine similarity).

Folder layout:
  custom_dishes/<dish>/recipe.json   {"name", "ingredients": [lines], "instructions"}
  custom_dishes/<dish>/*.jpg         photos of the dish (3 to 10 is good)
  custom_dishes/<dish>/profiles.npz  saved photo profiles (computed automatically)
"""
import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

THRESHOLD = 0.5        # minimum similarity to recognize a custom dish
SOFTNESS = 0.05        # how fast the score goes from 0 to 1
PHOTO_TYPES = (".jpg", ".jpeg", ".png", ".webp")


def profile(log_probs):
    """Food-101 log-probabilities -> centered vector of length 1."""
    v = np.asarray(log_probs, np.float64).ravel()
    v = np.maximum(v, -60.0)  # avoid -inf when a probability is 0
    v = v - v.mean()
    return v / (np.linalg.norm(v) + 1e-8)


def slugify(name):
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return slug or "dish"


def split_lines(text):
    if isinstance(text, (list, tuple)):
        lines = text
    else:
        lines = (text or "").splitlines()
    return [line.strip(" -•\t") for line in lines if line.strip(" -•\t")]


class CustomDishes:
    def __init__(self, root=None, threshold=THRESHOLD):
        self.root = Path(root) if root else None
        self.threshold = threshold
        self.dishes = []  # dicts: name, prototype, n_photos, record

    def __len__(self):
        return len(self.dishes)

    def names(self):
        return [d["name"] for d in self.dishes]

    # ------------------------------------------------------------------ loading and saving

    def load(self, log_probs_fn, to_vocab=None):
        """Read every dish folder. log_probs_fn: PIL image -> Food-101 log-probabilities."""
        self.dishes = []
        if self.root is None or not self.root.exists():
            return self
        for folder in sorted(p for p in self.root.iterdir() if (p / "recipe.json").exists()):
            self._load_dish(folder, log_probs_fn, to_vocab)
        return self

    def _load_dish(self, folder, log_probs_fn, to_vocab):
        info = json.loads((folder / "recipe.json").read_text(encoding="utf-8"))
        photos = sorted(p.name for p in folder.iterdir() if p.suffix.lower() in PHOTO_TYPES)
        if not photos:
            return
        cache = folder / "profiles.npz"
        vectors = None
        if cache.exists():
            saved = np.load(cache)
            if list(saved["files"]) == photos:
                vectors = saved["vectors"]
        if vectors is None:
            vectors = np.stack([profile(log_probs_fn(Image.open(folder / p).convert("RGB"))) for p in photos])
            np.savez(cache, files=np.array(photos), vectors=vectors)
        self.dishes = [d for d in self.dishes if d["name"].lower() != info["name"].lower()]
        self.dishes.append({"name": info["name"], "prototype": vectors.mean(0), "n_photos": len(photos),
                            "record": self._record(info, to_vocab), "folder": folder})

    @staticmethod
    def _record(info, to_vocab):
        lines = split_lines(info.get("ingredients", []))
        known = [to_vocab(line) for line in lines] if to_vocab else []
        return {"title": info["name"], "ingredients": list(dict.fromkeys(k for k in known if k)),
                "raw_ingredients": lines, "instructions": info.get("instructions", "")}

    def add(self, name, photos, ingredients, instructions, log_probs_fn, to_vocab=None):
        """Save a new dish (or replace a dish with the same name). photos: file paths or PIL images."""
        name = (name or "").strip()
        if not name:
            raise ValueError("Give the dish a name.")
        if not photos:
            raise ValueError("Add at least one photo (3 to 10 is better).")
        if self.root is None:
            raise ValueError("No folder to save the dishes.")
        self.remove(name)
        folder = self.root / slugify(name)
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        for i, photo in enumerate(photos, 1):
            image = photo if isinstance(photo, Image.Image) else Image.open(photo)
            image.convert("RGB").save(folder / f"photo_{i:02d}.jpg", quality=90)
        info = {"name": name, "ingredients": split_lines(ingredients), "instructions": (instructions or "").strip()}
        (folder / "recipe.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
        self._load_dish(folder, log_probs_fn, to_vocab)
        return self.dishes[-1]

    def remove(self, name):
        for d in [d for d in self.dishes if d["name"].lower() == (name or "").strip().lower()]:
            if d.get("folder") is not None and Path(d["folder"]).exists():
                shutil.rmtree(d["folder"])
            self.dishes.remove(d)

    def to_json(self, path):
        """Save prototypes + recipes in one file (used by the browser demo)."""
        data = {"threshold": self.threshold, "softness": SOFTNESS,
                "dishes": [{"name": d["name"], "prototype": [round(float(x), 5) for x in d["prototype"]],
                            "recipe": d["record"]} for d in self.dishes]}
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        out = cls(None, data.get("threshold", THRESHOLD))
        out.dishes = [{"name": d["name"], "prototype": np.array(d["prototype"]), "n_photos": None,
                       "record": d["recipe"]} for d in data["dishes"]]
        return out

    # ------------------------------------------------------------------ prediction

    def match(self, log_probs):
        """-> (best custom dish name, score between 0 and 1), or (None, 0.0)."""
        if not self.dishes:
            return None, 0.0
        v = profile(log_probs)
        sims = [float(v @ (d["prototype"] / (np.linalg.norm(d["prototype"]) + 1e-8))) for d in self.dishes]
        best = int(np.argmax(sims))
        # similarity with a clear Food-101 dish (its profile is one peak at that dish)
        food = float(v.max()) / math.sqrt(1.0 - 1.0 / len(v))
        margin = sims[best] - max(food, self.threshold)
        score = 1.0 / (1.0 + math.exp(-margin / SOFTNESS))
        return self.dishes[best]["name"], score

    def combine(self, dishes, log_probs, top_k=3):
        """Put the custom dish in the Food-101 top list ({name: probability})."""
        name, score = self.match(log_probs)
        if name is None or score < 0.01:
            return dishes
        out = {name: score}
        for k, p in dishes.items():
            out[k] = out.get(k, 0.0) + p * (1.0 - score)
        return dict(sorted(out.items(), key=lambda kv: kv[1], reverse=True)[:top_k])

    def recipe(self, name):
        for d in self.dishes:
            if d["name"] == name:
                return d["record"]
        return None

    def records(self):
        return [d["record"] for d in self.dishes]
