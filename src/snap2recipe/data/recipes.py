"""Epicurious recipes dataset (stages 2 and 3): about 13,500 recipes with photos."""
import ast
import json
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from .ingredient_names import (  # noqa: F401
    DESCRIPTORS, MERGE_CUTS, NOT_MEAT, PROTEIN_TYPES, UNITS, _FRACTIONS, map_to_vocab, merge_meat_cuts,
    normalize_ingredient, protein_type, singularize)


def parse_ingredient_list(cell) -> list:
    """Read the ingredient list from the CSV cell."""
    if isinstance(cell, list):
        return cell
    try:
        items = ast.literal_eval(cell)
        return [str(x) for x in items] if isinstance(items, (list, tuple)) else []
    except (ValueError, SyntaxError):
        return []


def build_vocab(ingredient_lists, min_count=20, max_size=300):
    """Keep the most frequent ingredients."""
    counts = Counter(name for names in ingredient_lists for name in set(names) if name)
    vocab = [name for name, c in counts.most_common(max_size) if c >= min_count]
    return vocab, counts


def prepare_recipes(csv_path, images_dir, out_dir, min_count=20, max_vocab=300, seed=42, merge_cuts=True):
    """Clean the Kaggle CSV and save recipes.jsonl and vocab.json."""
    df = pd.read_csv(csv_path)
    images_dir = Path(images_dir)
    column = "Cleaned_Ingredients" if "Cleaned_Ingredients" in df.columns else "Ingredients"

    rows = []
    for _, r in df.iterrows():
        image = images_dir / f"{r['Image_Name']}.jpg"
        if not isinstance(r["Image_Name"], str) or not image.exists():
            continue
        raw = parse_ingredient_list(r[column])
        names = [normalize_ingredient(x) for x in raw]
        if merge_cuts:
            names = [merge_meat_cuts(n) for n in names]
        rows.append({"title": str(r["Title"]), "image": image.name, "raw_ingredients": raw,
                     "names": [n for n in names if n],
                     "instructions": str(r["Instructions"]) if isinstance(r["Instructions"], str) else ""})

    vocab, _ = build_vocab([r["names"] for r in rows], min_count, max_vocab)
    vocab_set = set(vocab)
    for r in rows:
        mapped = {map_to_vocab(n, vocab_set) for n in r["names"]}
        r["ingredients"] = sorted(m for m in mapped if m)

    rows = [r for r in rows if r["ingredients"]]
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(rows), generator=g).tolist()
    n_val = n_test = int(0.1 * len(rows))
    for i, idx in enumerate(perm):
        rows[idx]["split"] = "val" if i < n_val else "test" if i < n_val + n_test else "train"

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "recipes.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(out_dir / "vocab.json", "w") as f:
        json.dump({"ingredients": vocab, "images_dir": str(images_dir.resolve())}, f, indent=2)
    return rows, vocab


def load_prepared(prepared_dir):
    prepared_dir = Path(prepared_dir)
    with open(prepared_dir / "recipes.jsonl") as f:
        records = [json.loads(line) for line in f]
    meta = json.loads((prepared_dir / "vocab.json").read_text())
    return records, meta["ingredients"], Path(meta["images_dir"])


class RecipeImageDataset(Dataset):
    """Stage 2 data: (image, ingredient vector)."""

    def __init__(self, records, vocab, images_dir, transform):
        self.records = records
        self.index = {name: i for i, name in enumerate(vocab)}
        self.images_dir = Path(images_dir)
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        image = Image.open(self.images_dir / r["image"]).convert("RGB")
        target = torch.zeros(len(self.index))
        for name in r["ingredients"]:
            target[self.index[name]] = 1.0
        return self.transform(image), target


class RecipeTextDataset(Dataset):
    """Stage 3 data: (image, ingredient ids, recipe word ids). Id 0 is padding."""

    def __init__(self, records, vocab, tokenizer, images_dir, transform, max_len=150, max_ingredients=20):
        self.records = records
        self.index = {name: i + 1 for i, name in enumerate(vocab)}
        self.tokenizer = tokenizer
        self.images_dir = Path(images_dir)
        self.transform = transform
        self.max_len = max_len
        self.max_ingredients = max_ingredients

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        image = Image.open(self.images_dir / r["image"]).convert("RGB")
        ingredients = [self.index[n] for n in r["ingredients"] if n in self.index][:self.max_ingredients]
        tokens = self.tokenizer.encode(r["instructions"], self.max_len)
        return self.transform(image), torch.tensor(ingredients, dtype=torch.long), torch.tensor(tokens, dtype=torch.long)


def collate_recipes(batch):
    """Pad the batch with 0."""
    images, ingredients, tokens = zip(*batch)
    pad = torch.nn.utils.rnn.pad_sequence
    return torch.stack(images), pad(list(ingredients), batch_first=True), pad(list(tokens), batch_first=True)
