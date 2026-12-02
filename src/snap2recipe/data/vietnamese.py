"""30VNFoods: 30 Vietnamese dishes, about 25,000 photos (Kaggle: quandang/vietnamese-foods).

No torch here, so the ONNX app can use the recipes too.
"""
import json
import random
import re
import unicodedata
from pathlib import Path

KAGGLE_ID = "quandang/vietnamese-foods"
IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
SPLIT_NAMES = {"train": "train", "training": "train", "val": "val", "valid": "val", "validate": "val",
               "validation": "val", "test": "test", "testing": "test"}
RECIPES_FILE = Path(__file__).resolve().parent / "vietnamese_recipes.json"


def download():
    """Download the dataset with kagglehub and return its folder."""
    import kagglehub
    return Path(kagglehub.dataset_download(KAGGLE_ID))


def class_slug(name):
    """'Bánh xèo' -> 'banh_xeo' (same style as the Food-101 class names)."""
    name = unicodedata.normalize("NFKD", name.replace("đ", "d").replace("Đ", "D"))
    name = "".join(c for c in name if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _images(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_TYPES)


def _is_class_root(folder):
    """True if most sub-folders contain images (one sub-folder per dish)."""
    subs = [d for d in folder.iterdir() if d.is_dir()]
    return len(subs) >= 2 and sum(1 for d in subs if _images(d)) >= 0.8 * len(subs)


def find_splits(root):
    """Return {split: folder with one sub-folder per dish}. Split names can be train/validate/test."""
    roots = [d for d in [Path(root), *sorted(Path(root).rglob("*"))] if d.is_dir() and _is_class_root(d)]
    splits = {}
    for d in roots:
        split = SPLIT_NAMES.get(d.name.lower())
        if split and split not in splits:
            splits[split] = d
    if "train" not in splits:
        if not roots:
            raise FileNotFoundError(f"no folder with one sub-folder per dish in {root}")
        splits = {"all": roots[0]}
    return splits


def load_samples(root, val_fraction=0.1, test_fraction=0.1, seed=42):
    """Return {"train"|"val"|"test": [(image path, class slug)]} and the sorted class slugs."""
    splits = find_splits(root)
    samples = {s: [(p, class_slug(d.name)) for d in sorted(f.iterdir()) if d.is_dir() for p in _images(d)]
               for s, f in splits.items()}
    if "all" in samples or "test" not in samples or "val" not in samples:
        rng = random.Random(seed)
        pool = samples.pop("all", []) or samples.get("train", [])
        rng.shuffle(pool)
        n_test = 0 if "test" in samples else int(len(pool) * test_fraction)
        n_val = 0 if "val" in samples else int(len(pool) * val_fraction)
        if n_test:
            samples["test"] = pool[:n_test]
        if n_val:
            samples["val"] = pool[n_test:n_test + n_val]
        samples["train"] = pool[n_test + n_val:]
    classes = sorted({c for items in samples.values() for _, c in items})
    return samples, classes


def load_recipes(to_vocab=None):
    """The recipe of each Vietnamese dish, in the same format as recipes_index.json.gz."""
    records = json.loads(RECIPES_FILE.read_text(encoding="utf-8"))
    for r in records:
        known = [to_vocab(line) for line in r["raw_ingredients"]] if to_vocab else []
        r["ingredients"] = list(dict.fromkeys(k for k in known if k))
    return records
