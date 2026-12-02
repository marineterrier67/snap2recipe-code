"""Find the closest real recipe in the dataset.

Score = overlap of the ingredients (rare ingredients count more) + a bonus if the
title contains the predicted dish.
"""
import gzip
import json
import math
import re
from collections import Counter


class RecipeRetriever:
    def __init__(self, recipes):
        """recipes: list of dicts (title, ingredients, raw_ingredients, instructions)."""
        self.recipes = list(recipes)
        self._update_idf()

    def _update_idf(self):
        df = Counter(name for r in self.recipes for name in set(r["ingredients"]))
        self.idf = {name: math.log(len(self.recipes) / c) + 1 for name, c in df.items()}

    def add(self, records):
        """Add recipes (e.g. your own dishes), replacing recipes with the same title."""
        titles = {r["title"] for r in records}
        self.recipes = [r for r in self.recipes if r["title"] not in titles] + list(records)
        self._update_idf()

    @classmethod
    def load(cls, path):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return cls(json.load(f))

    @staticmethod
    def save(records, path):
        keep = ("title", "ingredients", "raw_ingredients", "instructions")
        with gzip.open(path, "wt", encoding="utf-8") as f:
            json.dump([{k: r[k] for k in keep} for r in records], f)

    def search(self, ingredients, dish=None, k=3):
        query = set(ingredients)
        dish_words = {w for w in re.findall(r"[a-z]+", (dish or "").lower()) if len(w) > 2}
        dish_key = " ".join(re.findall(r"[a-z0-9]+", (dish or "").lower()))
        scored = []
        for r in self.recipes:
            have = set(r["ingredients"])
            inter = sum(self.idf.get(n, 1.0) for n in query & have)
            union = sum(self.idf.get(n, 1.0) for n in query | have)
            score = inter / union if union else 0.0
            if dish_words and dish_words <= set(re.findall(r"[a-z]+", r["title"].lower())):
                score += 0.3
            if dish_key and " ".join(re.findall(r"[a-z0-9]+", r["title"].lower())) == dish_key:
                score += 1.0  # the recipe of this exact dish (e.g. a Vietnamese dish)
            scored.append((score, r))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [(round(s, 3), r) for s, r in scored[:k]]
