"""Gradio demo: photo -> dish, ingredients, recipe.

The user can remove or add ingredients before the recipe is generated.
"""
import argparse
import os
import re
from pathlib import Path

import gradio as gr

TOP_DISHES = 3  # number of dishes shown


def find_latest(root, filename):
    ckpts = sorted((Path(root) / "checkpoints").glob(f"*/{filename}"), key=lambda p: p.stat().st_mtime)
    return ckpts[-1] if ckpts else None


def load(root, path, default_name, cls, device):
    path = Path(path) if path else find_latest(root, default_name)
    if not (path and path.exists()):
        print(f"warning: no {default_name} checkpoint found")
        return None
    print(f"loaded {path}")
    return cls(path, device=device)


def load_onnx(models_dir):
    """Load the ONNX models (no torch needed)."""
    from .onnx_predictors import load_onnx_predictors
    print(f"loaded ONNX models from {models_dir}")
    return load_onnx_predictors(models_dir)


def format_protein(proteins, threshold):
    if not proteins:
        return ""
    family, p = proteins[0]
    others = ", ".join(f"{f} {q:.0%}" for f, q in proteins[1:4])
    if p < threshold:
        return f"**Main protein:** no meat or fish detected (most likely: {family} {p:.0%})"
    return f"**Main protein:** {family.capitalize()} ({p:.0%})" + (f" · other candidates: {others}" if others else "")


def as_steps(text):
    """Split the text into numbered steps."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 2]
    return "\n".join(f"{i}. {s}" for i, s in enumerate(sentences, 1)) or "_(empty)_"


def format_real_recipe(score, r, own=False):
    ingredients = "\n".join(f"- {line}" for line in r["raw_ingredients"])
    steps = "\n\n".join(p.strip() for p in r["instructions"].split("\n") if p.strip())
    note = "_your dish_" if own else f"_match score {score:.2f}_"
    return f"### {r['title']}\n{note}\n\n**Ingredients**\n{ingredients}\n\n**Instructions**\n\n{steps}"


def list_dishes(custom):
    if not custom or not len(custom):
        return "_No dishes added yet._"
    return "\n".join(f"- **{d['name']}** ({d['n_photos']} photos)" if d["n_photos"] else f"- **{d['name']}**"
                     for d in custom.dishes)


def load_custom(folder, dish_predictor, recipe_predictor):
    """Load your own dishes from the folder (see custom_dishes.py)."""
    from .custom_dishes import CustomDishes
    if dish_predictor is None:
        return None
    to_vocab = recipe_predictor.to_vocab if recipe_predictor else None
    custom = CustomDishes(folder).load(dish_predictor.log_probs, to_vocab)
    if recipe_predictor is not None and len(custom):
        if recipe_predictor.retriever is None:
            from .retrieval import RecipeRetriever
            recipe_predictor.retriever = RecipeRetriever([])
        recipe_predictor.retriever.add(custom.records())
    print(f"custom dishes: {len(custom)} in {folder}")
    return custom


def add_dish_recipes(recipe_predictor):
    """Add the recipes of the 30 Vietnamese dishes to the closest-recipe search."""
    from .data.vietnamese import load_recipes
    if recipe_predictor is None:
        return
    if recipe_predictor.retriever is None:
        from .retrieval import RecipeRetriever
        recipe_predictor.retriever = RecipeRetriever([])
    recipe_predictor.retriever.add(load_recipes(recipe_predictor.to_vocab))


def dish_recipe(recipe_predictor, dish_name):
    """The recipe whose title is exactly this dish, or None."""
    if recipe_predictor is None or recipe_predictor.retriever is None or not dish_name:
        return None
    key = dish_name.lower()
    return next((r for r in recipe_predictor.retriever.recipes if r["title"].lower() == key), None)


def build_demo(dish_predictor, ingredient_predictor, recipe_predictor, examples_dir=None, custom=None):
    vocab = (recipe_predictor or ingredient_predictor).vocab if (recipe_predictor or ingredient_predictor) else []
    to_vocab = recipe_predictor.to_vocab if recipe_predictor else None

    def analyse(image):
        """Predict the dish and the ingredients of the photo."""
        if image is None:
            return None, "", gr.update(value=[]), "", None
        features = dish_predictor.features(image) if dish_predictor else None
        dishes = dish_predictor.predict(image, top_k=TOP_DISHES, features=features) if dish_predictor else None
        own = None
        if dishes and custom is not None and len(custom):
            dishes = custom.combine(dishes, dish_predictor.log_probs(image, features=features), top_k=TOP_DISHES)
            own = custom.recipe(next(iter(dishes)))
        dish_name = next(iter(dishes)) if dishes else ""
        if not ingredient_predictor:
            return dishes, "_No ingredient model yet: train one with scripts/train_ingredients.py._", \
                gr.update(value=[]), dish_name, features
        probs = ingredient_predictor.probabilities(image)
        protein = format_protein(ingredient_predictor.proteins(probs), ingredient_predictor.threshold)
        names = [name for name, _ in ingredient_predictor.top_ingredients(probs)]
        own = own or dish_recipe(recipe_predictor, dish_name)
        if own:  # a dish with a known recipe: start with its ingredients
            names = list(dict.fromkeys(own["ingredients"] + names))[:15]
        return dishes, protein, gr.update(choices=vocab, value=names), dish_name, features

    def make_recipe(image, ingredients, dish_name, features, creative):
        if image is None:
            return "", None, ""
        ingredients = list(ingredients or [])
        real = ""
        if recipe_predictor is None:
            generated = "_No recipe model yet: train one with scripts/train_recipes.py._"
            heat = None
        else:
            text, heat, unknown = recipe_predictor.generate(
                image, ingredients, temperature=0.8 if creative else 0.0, features=features)
            generated = as_steps(text)
            if unknown:
                generated += "\n\n_Not in the model's ingredient list (ignored): " + ", ".join(unknown) + "_"
            own = custom.recipe(dish_name) if custom is not None else None
            if own:
                real = format_real_recipe(1.0, own, own=True)
            elif recipe_predictor.retriever:
                known = [recipe_predictor.to_vocab(n) for n in ingredients]
                score, r = recipe_predictor.retriever.search([k for k in known if k], dish=dish_name, k=1)[0]
                real = format_real_recipe(score, r)
        return generated, heat, real

    def add_dish(name, photos, ingredients, instructions):
        try:
            paths = [getattr(f, "name", f) for f in (photos or [])]
            dish = custom.add(name, paths, ingredients, instructions, dish_predictor.log_probs, to_vocab)
        except Exception as err:  # show the problem in the page
            return f"**Not saved:** {err}", list_dishes(custom), gr.update(choices=custom.names())
        if recipe_predictor is not None:
            if recipe_predictor.retriever is None:
                from .retrieval import RecipeRetriever
                recipe_predictor.retriever = RecipeRetriever([])
            recipe_predictor.retriever.add([dish["record"]])
        return (f"**Saved:** {dish['name']} ({dish['n_photos']} photos). Try a new photo of it in the first tab.",
                list_dishes(custom), gr.update(choices=custom.names()))

    def remove_dish(name):
        custom.remove(name)
        return f"**Removed:** {name}" if name else "", list_dishes(custom), gr.update(choices=custom.names(),
                                                                                       value=None)

    with gr.Blocks(title="Snap2Recipe") as demo:
        gr.Markdown("# Snap2Recipe")
        with gr.Tab("Recipe from a photo"):
            gr.Markdown("Upload a photo of a dish. Check the ingredients (remove wrong ones, type missing ones), "
                        "then generate the recipe.")
            dish_name = gr.State("")
            features = gr.State(None)  # CNN output of stage 1, reused by stage 3
            with gr.Row():
                with gr.Column():
                    image = gr.Image(type="pil", label="Food photo")
                    analyse_btn = gr.Button("1. Analyse the photo", variant="primary")
                    examples = sorted(str(p) for p in Path(examples_dir).glob("*.jpg")) \
                        if examples_dir and Path(examples_dir).exists() else []
                    if examples:
                        gr.Examples(examples, inputs=image)
                with gr.Column():
                    dish = gr.Label(num_top_classes=TOP_DISHES, label="Dish")
                    protein = gr.Markdown()
                    ingredients = gr.Dropdown(choices=vocab, value=[], multiselect=True, allow_custom_value=True,
                                              label="Ingredients (click x to remove, type to add)")
                    creative = gr.Checkbox(label="More creative recipe (sampling instead of the most likely words)")
                    recipe_btn = gr.Button("2. Generate the recipe", variant="primary")
            with gr.Row():
                with gr.Column(scale=3):
                    gr.Markdown("## Generated recipe")
                    generated = gr.Markdown()
                with gr.Column(scale=2):
                    attention = gr.Image(label="Where the model looked while writing (attention)", interactive=False)
            with gr.Accordion("Closest real recipe from the dataset (with quantities)", open=True):
                real = gr.Markdown()

        if custom is not None and custom.root is not None and dish_predictor is not None:
            with gr.Tab("Add a dish"):
                gr.Markdown("Add a dish the model does not know: its name, 3 to 10 photos and its recipe. "
                            "No training needed: the dish is recognized right away.")
                with gr.Row():
                    with gr.Column():
                        new_name = gr.Textbox(label="Dish name", placeholder="Banh xeo")
                        new_photos = gr.File(label="Photos of the dish", file_count="multiple", file_types=["image"])
                    with gr.Column():
                        new_ingredients = gr.Textbox(label="Ingredients (one per line)", lines=6,
                                                     placeholder="200 g rice flour\n300 g pork belly\n...")
                        new_instructions = gr.Textbox(label="Instructions", lines=6)
                add_btn = gr.Button("Save the dish", variant="primary")
                add_status = gr.Markdown()
                gr.Markdown("### Your dishes")
                dish_list = gr.Markdown(list_dishes(custom))
                with gr.Row():
                    to_remove = gr.Dropdown(choices=custom.names(), label="Remove a dish")
                    remove_btn = gr.Button("Remove")
                add_btn.click(add_dish, [new_name, new_photos, new_ingredients, new_instructions],
                              [add_status, dish_list, to_remove])
                remove_btn.click(remove_dish, to_remove, [add_status, dish_list, to_remove])

        analysis_out = [dish, protein, ingredients, dish_name, features]
        recipe_in = [image, ingredients, dish_name, features, creative]
        recipe_out = [generated, attention, real]
        analyse_btn.click(analyse, inputs=image, outputs=analysis_out).then(make_recipe, recipe_in, recipe_out)
        image.upload(analyse, inputs=image, outputs=analysis_out).then(make_recipe, recipe_in, recipe_out)
        recipe_btn.click(make_recipe, inputs=recipe_in, outputs=recipe_out)
    return demo


def main(root=".", argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--bundle", default=os.environ.get("SNAP2RECIPE_BUNDLE"),
                   help="one-file bundle from scripts/export_bundle.py")
    p.add_argument("--onnx", default=os.environ.get("SNAP2RECIPE_ONNX"),
                   help="folder with the ONNX models (from scripts/deploy_web.py), no torch needed")
    p.add_argument("--classifier", default=os.environ.get("SNAP2RECIPE_CLASSIFIER"))
    p.add_argument("--ingredients", default=os.environ.get("SNAP2RECIPE_INGREDIENTS"))
    p.add_argument("--recipe", default=os.environ.get("SNAP2RECIPE_RECIPE"))
    p.add_argument("--custom-dishes", default=os.environ.get("SNAP2RECIPE_CUSTOM_DISHES"),
                   help="folder with your own dishes (default: custom_dishes/)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    p.add_argument("--share", action="store_true", help="public gradio.live link")
    args = p.parse_args(argv)

    custom_dir = args.custom_dishes or (Path(root) / "custom_dishes")
    onnx_dir = args.onnx or (Path(root) / "web_space")
    if (Path(onnx_dir) / "meta.json").exists() and not (args.bundle or args.classifier or args.ingredients
                                                         or args.recipe):
        predictors = load_onnx(onnx_dir)
        add_dish_recipes(predictors[2])
        custom = load_custom(custom_dir, predictors[0], predictors[2])
        demo = build_demo(*predictors, examples_dir=Path(root) / "app" / "examples", custom=custom)
        demo.queue(default_concurrency_limit=1).launch(server_name=args.host, server_port=args.port,
                                                       share=args.share)
        return

    import torch

    from .inference import DishPredictor, IngredientPredictor, RecipePredictor
    from .utils import get_device

    torch.set_num_threads(max(os.cpu_count() or 1, 1))
    device = str(get_device())
    bundle = args.bundle or (Path(root) / "models" / "snap2recipe_v4.pt")
    if Path(bundle).exists() and not (args.classifier or args.ingredients or args.recipe):
        from .bundle import load_bundle
        print(f"loaded bundle {bundle}")
        predictors = load_bundle(bundle, device=device)
    else:
        predictors = (load(root, args.classifier, "best.pt", DishPredictor, device),
                      load(root, args.ingredients, "ingredients.pt", IngredientPredictor, device),
                      load(root, args.recipe, "recipe.pt", RecipePredictor, device))
    add_dish_recipes(predictors[2])
    custom = load_custom(custom_dir, predictors[0], predictors[2])
    demo = build_demo(*predictors, examples_dir=Path(root) / "app" / "examples", custom=custom)
    demo.queue(default_concurrency_limit=2).launch(server_name=args.host, server_port=args.port, share=args.share)
