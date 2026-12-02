"""Export the models to ONNX so the demo can run in a web browser.

The weights are saved as int8 to make the files about 4x smaller.
"""
import json
import math
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import IMAGENET_MEAN, IMAGENET_STD
from .data import recipes as recipe_rules
from .data.text import Tokenizer
from .models import load_classifier, load_ingredient_model, load_recipe_model

WEB_TEMPLATE = Path(__file__).resolve().parent / "web"
OPSET = 17


class ClassifierWeb(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        features = self.model.forward_features(image)
        logits = self.model.head(self.model.pool(features).flatten(1))
        return logits.softmax(-1), features


class IngredientsWeb(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return torch.sigmoid(self.model(image))


class RecipeBackboneWeb(nn.Module):
    """Only used if stage 3 has its own CNN."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model.backbone(image)


class RecipeEncoderWeb(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, features, ingredients):
        memory, pad, _ = self.model.encode(None, ingredients, features)
        return memory, pad


def _mha(mha, query, key, key_mask):
    """Multi-head attention that works with any sequence length in ONNX."""
    d, h = mha.embed_dim, mha.num_heads
    w_q, w_k, w_v = mha.in_proj_weight.split(d)
    b_q, b_k, b_v = mha.in_proj_bias.split(d)
    B = query.size(0)
    q = F.linear(query, w_q, b_q).reshape(B, -1, h, d // h).transpose(1, 2)
    k = F.linear(key, w_k, b_k).reshape(B, -1, h, d // h).transpose(1, 2)
    v = F.linear(key, w_v, b_v).reshape(B, -1, h, d // h).transpose(1, 2)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d // h)
    weights = scores.masked_fill(key_mask, float("-inf")).softmax(-1)
    out = (weights @ v).transpose(1, 2).reshape(B, -1, d)
    return mha.out_proj(out), weights.mean(1)


class RecipeStepWeb(nn.Module):
    """One step of the Transformer decoder: words so far -> next word scores."""

    def __init__(self, model, n_regions):
        super().__init__()
        self.model = model
        self.n_regions = n_regions

    def forward(self, tokens, memory, mem_pad):
        m = self.model
        pos = torch.cumsum(torch.ones_like(tokens), 1) - 1                 # positions 0..T-1
        x = m.word_emb(tokens) + m.pos_emb(pos)
        causal = (pos.unsqueeze(-1) < pos.unsqueeze(-2)).unsqueeze(1)       # causal mask
        mem_mask = mem_pad.unsqueeze(1).unsqueeze(1)
        attn = None
        for layer in m.transformer.layers:
            sa, _ = _mha(layer.self_attn, x, x, causal)
            x = layer.norm1(x + sa)
            ca, attn = _mha(layer.multihead_attn, x, memory, mem_mask)
            x = layer.norm2(x + ca)
            x = layer.norm3(x + layer.linear2(F.relu(layer.linear1(x))))
        if m.transformer.norm is not None:
            x = m.transformer.norm(x)
        return m.out(x[:, -1]), attn[:, -1, :self.n_regions]


def _export(module, args, path, input_names, output_names, dynamic_axes):
    module.eval()
    torch.onnx.export(module, args, str(path), input_names=input_names, output_names=output_names,
                      dynamic_axes=dynamic_axes, opset_version=OPSET, dynamo=False)


def quantize_weights_int8(path, min_size=4096):
    """Save large weights as int8 (in place)."""
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(path))
    graph = model.graph
    new_inits, new_nodes, removed = [], [], set()
    for init in graph.initializer:
        w = numpy_helper.to_array(init)
        if w.dtype != np.float32 or w.ndim < 2 or w.size < min_size:
            continue
        rows = w.reshape(w.shape[0], -1)
        scale = np.abs(rows).max(axis=1) / 127.0
        scale[scale == 0] = 1.0
        q = np.clip(np.round(rows / scale[:, None]), -127, 127).astype(np.int8).reshape(w.shape)
        name = init.name
        new_inits += [numpy_helper.from_array(q, name + "_q"),
                      numpy_helper.from_array(scale.astype(np.float32), name + "_scale"),
                      numpy_helper.from_array(np.zeros(w.shape[0], np.int8), name + "_zp")]
        new_nodes.append(helper.make_node("DequantizeLinear", [name + "_q", name + "_scale", name + "_zp"],
                                          [name], axis=0, name=name + "_dequant"))
        removed.add(name)
    kept = [i for i in graph.initializer if i.name not in removed]
    del graph.initializer[:]
    graph.initializer.extend(kept + new_inits)
    inputs = [i for i in graph.input if i.name not in removed]
    del graph.input[:]
    graph.input.extend(inputs)
    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(new_nodes + nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


def _text_rules():
    r = recipe_rules
    return {"units": sorted(r.UNITS), "descriptors": sorted(r.DESCRIPTORS), "fractions": r._FRACTIONS,
            "not_meat": sorted(r.NOT_MEAT), "merge_cuts": sorted(r.MERGE_CUTS),
            "protein_types": r.PROTEIN_TYPES}


def export_web(classifier_path, ingredients_path, recipe_path, out_dir, quantize=True, image_size=224,
               custom_dir=None):
    """Write the web app and the ONNX models to out_dir."""
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(WEB_TEMPLATE, out)
    models_dir = out / "models"
    models_dir.mkdir()

    classifier, class_names, cls_ckpt = load_classifier(classifier_path)
    ingr_model, ingr_ckpt = load_ingredient_model(ingredients_path)
    rec_model, rec_ckpt = load_recipe_model(recipe_path)
    if rec_model.decoder_type != "transformer":
        raise ValueError("the web demo uses the Transformer decoder: export checkpoints/recipe_transformer")
    if rec_ckpt["ingredient_vocab"] != ingr_ckpt["vocab"]:
        raise ValueError("stage 2 and stage 3 were trained with different ingredient lists")

    shared = all(torch.equal(a, b) for a, b in zip(classifier.backbone.state_dict().values(),
                                                    rec_model.backbone.state_dict().values()))
    image = torch.randn(1, 3, image_size, image_size)
    img_axes = {"image": {0: "batch"}}
    _export(ClassifierWeb(classifier), (image,), models_dir / "classifier.onnx", ["image"],
            ["probs", "features"], img_axes)
    _export(IngredientsWeb(ingr_model), (image,), models_dir / "ingredients.onnx", ["image"], ["probs"], img_axes)
    if not shared:
        _export(RecipeBackboneWeb(rec_model), (image,), models_dir / "recipe_backbone.onnx", ["image"],
                ["features"], img_axes)

    with torch.no_grad():
        features = classifier.forward_features(image)
        ingredients = torch.tensor([[1, 2, 3]])
        memory, pad, n_regions = rec_model.encode(None, ingredients, features)
    _export(RecipeEncoderWeb(rec_model), (features, ingredients), models_dir / "recipe_encoder.onnx",
            ["features", "ingredients"], ["memory", "mem_pad"], {"ingredients": {1: "k"}, "memory": {1: "m"},
                                                                    "mem_pad": {1: "m"}})
    tokens = torch.tensor([[1, 5, 6, 7]])
    _export(RecipeStepWeb(rec_model, n_regions), (tokens, memory, pad), models_dir / "recipe_step.onnx",
            ["tokens", "memory", "mem_pad"], ["logits", "attention"],
            {"tokens": {1: "t"}, "memory": {1: "m"}, "mem_pad": {1: "m"}})

    if quantize:
        for f in models_dir.glob("*.onnx"):
            quantize_weights_int8(f)

    vocab = ingr_ckpt["vocab"]
    n_custom = export_custom_dishes(custom_dir, classifier, cls_ckpt, vocab, out / "custom_dishes.json")
    meta = {
        "version": 5, "image_size": image_size, "resize": int(image_size * 256 / 224),
        "mean": IMAGENET_MEAN, "std": IMAGENET_STD,
        "classes": class_names,
        "ingredients": {"vocab": vocab, "threshold": ingr_ckpt["threshold"],
                        "families": {i: recipe_rules.protein_type(n) for i, n in enumerate(vocab)
                                     if recipe_rules.protein_type(n)}},
        "recipe": {"itos": Tokenizer(rec_ckpt["tokenizer"]).itos, "pad": 0, "bos": 1, "eos": 2,
                   "max_len": rec_model.max_len, "n_regions": n_regions, "shares_backbone": shared},
        "text": _text_rules(),
        "custom_dishes": n_custom > 0,
    }
    (out / "meta.json").write_text(json.dumps(meta))
    index = Path(recipe_path).parent / "recipes_index.json.gz"
    from .data.vietnamese import load_recipes
    from .retrieval import RecipeRetriever
    records = RecipeRetriever.load(index) if index.exists() else RecipeRetriever([])
    records.add(load_recipes(_vocab_mapper(vocab)))  # real recipes + the 30 Vietnamese dishes
    RecipeRetriever.save(records.recipes, out / "recipes_index.json.gz")
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    return {"out": str(out), "size_mb": size / 2**20, "shared_backbone": shared, "recipes_index": index.exists(),
            "custom_dishes": n_custom}


def _vocab_mapper(vocab):
    """Function: ingredient line -> known ingredient or None."""
    from .data.ingredient_names import map_to_vocab, merge_meat_cuts, normalize_ingredient
    names = set(vocab)

    def to_vocab(name):
        if name in names:
            return name
        clean = merge_meat_cuts(normalize_ingredient(name))
        return map_to_vocab(clean, names) if clean else None
    return to_vocab


def export_custom_dishes(custom_dir, classifier, cls_ckpt, vocab, path):
    """Write your own dishes (prototypes + recipes) to custom_dishes.json for the browser."""
    if not custom_dir or not Path(custom_dir).exists():
        return 0
    from .custom_dishes import CustomDishes
    from .inference import DishPredictor

    dish = DishPredictor(loaded=(classifier, cls_ckpt))
    custom = CustomDishes(custom_dir).load(dish.log_probs, _vocab_mapper(vocab))
    if len(custom):
        custom.to_json(path)
    return len(custom)
