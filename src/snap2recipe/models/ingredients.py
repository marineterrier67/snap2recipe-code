"""Stage 2: predict the ingredients of the photo (multi-label).

Two heads: a linear layer, or a head that compares the photo with the word2vec
vector of each ingredient.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .classifier import FoodClassifier


class EmbeddingHead(nn.Module):
    def __init__(self, feature_dim, ingredient_vectors, dropout=0.3, freeze_vectors=False):
        super().__init__()
        n, emb_dim = ingredient_vectors.shape
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(feature_dim, emb_dim))
        self.ingredient_emb = nn.Parameter(ingredient_vectors.clone().float(), requires_grad=not freeze_vectors)
        self.bias = nn.Parameter(torch.zeros(n))

    def forward(self, feats):
        return self.proj(feats) @ F.normalize(self.ingredient_emb, dim=1).T + self.bias


class IngredientModel(FoodClassifier):
    def __init__(self, model_name, num_ingredients, pretrained=True, dropout=0.3,
                 ingredient_vectors=None, freeze_vectors=False):
        super().__init__(model_name, num_ingredients, pretrained, dropout)
        self.head_type = "linear"
        if ingredient_vectors is not None:
            self.head_type = "word2vec"
            self.head = EmbeddingHead(self.feature_dim, ingredient_vectors, dropout, freeze_vectors)

    def load_backbone_from(self, classifier_ckpt_path):
        """Start from the stage 1 model."""
        ckpt = torch.load(classifier_ckpt_path, map_location="cpu", weights_only=False)
        if ckpt["model_name"] != self.model_name:
            raise ValueError(f"checkpoint is {ckpt['model_name']}, model is {self.model_name}")
        backbone = {k[len("backbone."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("backbone.")}
        self.backbone.load_state_dict(backbone)


def save_ingredient_model(model, path, vocab, threshold, extra=None):
    emb = getattr(model.head, "ingredient_emb", None)
    torch.save({
        "task": "ingredients",
        "model_name": model.model_name,
        "head_type": model.head_type,
        "emb_dim": None if emb is None else emb.size(1),
        "vocab": vocab,
        "threshold": threshold,
        "state_dict": model.state_dict(),
        **(extra or {}),
    }, path)


def load_ingredient_model(path, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    vectors = None
    if ckpt["head_type"] == "word2vec":
        vectors = torch.zeros(len(ckpt["vocab"]), ckpt["emb_dim"])  # replaced below
    model = IngredientModel(ckpt["model_name"], len(ckpt["vocab"]), pretrained=False, ingredient_vectors=vectors)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
