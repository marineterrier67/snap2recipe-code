"""Build the browser demo and upload it to a free static Hugging Face Space.

  python scripts/deploy_web.py --out web_space
  python -m http.server -d web_space 8000      # test it on http://localhost:8000
  python scripts/deploy_web.py --out web_space --upload --space-id <user>/snap2recipe --token hf_...
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snap2recipe.web_export import export_web  # noqa: E402

SPACE_README = """---
title: Snap2Recipe
emoji: 🍲
colorFrom: yellow
colorTo: red
sdk: static
app_file: index.html
pinned: false
---

# Snap2Recipe

Take a photo of a dish and get its name, its ingredients and a recipe. Runs entirely in
the browser (onnxruntime-web). DL course 20261 capstone: CNN dish classifier (Food-101),
multi-label ingredient prediction with word2vec embeddings, Transformer recipe decoder.
"""

DEFAULT_CLASSIFIER = next((c for c in ["checkpoints/resnet50_vn/best.pt", "checkpoints/resnet50/best.pt"]
                           if Path(c).exists()), "checkpoints/resnet50/best.pt")


def upload(out, space_id, token, private):
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(space_id, repo_type="space", space_sdk="static", private=private, exist_ok=True)
    api.upload_folder(folder_path=str(out), repo_id=space_id, repo_type="space",
                      commit_message="Snap2Recipe (browser demo)", delete_patterns=["custom_dishes.json"])
    return f"https://huggingface.co/spaces/{space_id}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--classifier", default=DEFAULT_CLASSIFIER, help="stage 1 model")
    p.add_argument("--ingredients", default="checkpoints/ingr_w2v/ingredients.pt")
    p.add_argument("--recipe", default="checkpoints/recipe_transformer/recipe.pt")
    p.add_argument("--out", default="web_space")
    p.add_argument("--custom-dishes", default="custom_dishes", help="folder with your own dishes")
    p.add_argument("--no-quantize", action="store_true", help="keep float32 weights (4x bigger download)")
    p.add_argument("--upload", action="store_true")
    p.add_argument("--space-id", default=None, help="<hugging face user>/<space name>")
    p.add_argument("--token", default=None, help="Hugging Face token with write access (or HF_TOKEN)")
    p.add_argument("--private", action="store_true", help="only you can open the Space")
    args = p.parse_args()

    info = export_web(args.classifier, args.ingredients, args.recipe, args.out, quantize=not args.no_quantize,
                      custom_dir=args.custom_dishes)
    (Path(args.out) / "README.md").write_text(SPACE_README)
    print(f"built {info['out']}/ ({info['size_mb']:.0f} MB) | stage 1 CNN shared with stage 3: "
          f"{info['shared_backbone']} | closest-recipe index: {info['recipes_index']} | "
          f"your dishes: {info['custom_dishes']}")
    if args.upload:
        if not args.space_id:
            p.error("--upload needs --space-id <user>/<name>")
        url = upload(args.out, args.space_id, args.token, args.private)
        print(f"uploaded: {url}")


if __name__ == "__main__":
    main()
