"""Build a Gradio Hugging Face Space folder and upload it (needs Hugging Face PRO).

  python scripts/deploy_space.py --out space --upload --space-id <user>/snap2recipe --token hf_...
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from snap2recipe.bundle import export_bundle  # noqa: E402

SPACE_APP = '''"""Snap2Recipe demo on Hugging Face Spaces (built by scripts/deploy_space.py)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from snap2recipe.demo import main  # noqa: E402

main(root=ROOT, argv=["--bundle", str(ROOT / "models" / "snap2recipe_v4.pt")])
'''

SPACE_REQUIREMENTS = """--extra-index-url https://download.pytorch.org/whl/cpu
torch
torchvision
numpy
pandas
pillow
matplotlib
tqdm
"""

SPACE_README = """---
title: Snap2Recipe
emoji: 🍲
colorFrom: yellow
colorTo: red
sdk: gradio
sdk_version: {gradio_version}
app_file: app.py
pinned: false
---

# Snap2Recipe

Take a photo of a dish and get its name, its ingredients and a recipe.
DL course 20261 capstone: CNN dish classifier (Food-101), multi-label ingredient
prediction with word2vec embeddings, and a Transformer decoder that writes the recipe
from the photo and the (editable) ingredient list.
"""

DEFAULT_CLASSIFIER = next((c for c in ["checkpoints/resnet50_vn/best.pt", "checkpoints/resnet50/best.pt"]
                           if Path(c).exists()), "checkpoints/resnet50/best.pt")


def build(out, classifier, ingredients, recipe, gradio_version):
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    (out / "models").mkdir(parents=True)
    info = export_bundle(classifier, ingredients, recipe, out / "models" / "snap2recipe_v4.pt")
    shutil.copytree(ROOT / "src" / "snap2recipe", out / "src" / "snap2recipe",
                    ignore=shutil.ignore_patterns("__pycache__"))
    examples = ROOT / "app" / "examples"
    if examples.exists():
        shutil.copytree(examples, out / "app" / "examples")
    (out / "app.py").write_text(SPACE_APP)
    (out / "requirements.txt").write_text(SPACE_REQUIREMENTS)
    (out / "README.md").write_text(SPACE_README.format(gradio_version=gradio_version))
    return info


def upload(out, space_id, token, private):
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(space_id, repo_type="space", space_sdk="gradio", private=private, exist_ok=True)
    api.upload_folder(folder_path=str(out), repo_id=space_id, repo_type="space",
                      commit_message="Snap2Recipe v4 demo")
    return f"https://huggingface.co/spaces/{space_id}"


def main():
    import gradio

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--classifier", default=DEFAULT_CLASSIFIER, help="stage 1 model")
    p.add_argument("--ingredients", default="checkpoints/ingr_w2v/ingredients.pt")
    p.add_argument("--recipe", default="checkpoints/recipe_transformer/recipe.pt")
    p.add_argument("--out", default="space")
    p.add_argument("--gradio-version", default=gradio.__version__)
    p.add_argument("--upload", action="store_true")
    p.add_argument("--space-id", default=None, help="<hugging face user>/<space name>")
    p.add_argument("--token", default=None, help="Hugging Face token with write access (or HF_TOKEN)")
    p.add_argument("--private", action="store_true", help="only you can open the Space")
    args = p.parse_args()

    info = build(args.out, args.classifier, args.ingredients, args.recipe, args.gradio_version)
    print(f"built {args.out}/ | bundle {info['size_mb']:.0f} MB (checkpoints were {info['before_mb']:.0f} MB) | "
          f"shared CNN: {info['shared_backbone']}")
    if args.upload:
        if not args.space_id:
            p.error("--upload needs --space-id <user>/<name>")
        url = upload(args.out, args.space_id, args.token, args.private)
        print(f"uploaded: {url}")


if __name__ == "__main__":
    main()
