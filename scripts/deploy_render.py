"""Put the Gradio demo online for free on Render, with the light ONNX models.

  python scripts/deploy_render.py --out render_app
  python scripts/deploy_render.py --out render_app --upload --repo-id <user>/snap2recipe-app --token hf_...
"""
import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PACKAGE_FILES = ["__init__.py", "demo.py", "onnx_predictors.py", "retrieval.py", "custom_dishes.py",
                 "online_recipes.py", "cloud_sync.py", "data/__init__.py", "data/text.py", "data/ingredient_names.py", "data/vietnamese.py",
                 "data/vietnamese_recipes.json"]
SITE_FILES = ["meta.json", "recipes_index.json.gz", "models"]
REQUIREMENTS = "gradio==6.32.0\nonnxruntime==1.32.0\nhuggingface_hub\nnumpy\npillow\n"

APP = '''"""Snap2Recipe Gradio demo on ONNX models."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from snap2recipe.demo import main  # noqa: E402

if __name__ == "__main__":
    main(root=ROOT, argv=["--onnx", str(ROOT / "web_space")])
'''

# Dockerfile to run the folder locally
LOCAL_DOCKERFILE = """FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 GRADIO_ANALYTICS_ENABLED=False
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python", "app.py"]
"""

# Dockerfile for Render: it downloads the app from Hugging Face
RENDER_DOCKERFILE = """FROM python:3.13-slim
ENV PYTHONUNBUFFERED=1 GRADIO_ANALYTICS_ENABLED=False
RUN pip install --no-cache-dir huggingface_hub \\
 && python -c "from huggingface_hub import snapshot_download; snapshot_download('{repo_id}', local_dir='/app')" \\
 && pip install --no-cache-dir -r /app/requirements.txt
WORKDIR /app
CMD ["python", "app.py"]
"""

MODEL_CARD = """---
license: mit
tags: [onnx, food, recipe-generation, gradio]
---
# Snap2Recipe app

Gradio demo + int8 ONNX models (CNN dish classifier on Food-101, multi-label ingredient
model with word2vec head, Transformer recipe decoder). DL course 20261 capstone.
Run: `pip install -r requirements.txt && python app.py`.
"""

DEFAULT_CLASSIFIER = next((c for c in ["checkpoints/resnet50_vn/best.pt", "checkpoints/resnet50/best.pt"]
                           if Path(c).exists()), "checkpoints/resnet50/best.pt")


def build(site, out, custom_dir=None):
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    (out / "snap2recipe" / "data").mkdir(parents=True)
    for f in PACKAGE_FILES:
        shutil.copy(ROOT / "src" / "snap2recipe" / f, out / "snap2recipe" / f)
    for f in SITE_FILES:
        src = Path(site) / f
        if src.is_dir():
            shutil.copytree(src, out / "web_space" / f)
        elif src.exists():
            (out / "web_space").mkdir(exist_ok=True)
            shutil.copy(src, out / "web_space" / f)
    if custom_dir and Path(custom_dir).exists():  # your own dishes
        shutil.copytree(custom_dir, out / "custom_dishes")
    examples = ROOT / "app" / "examples"
    if examples.exists():
        shutil.copytree(examples, out / "app" / "examples")
    (out / "app.py").write_text(APP)
    (out / "requirements.txt").write_text(REQUIREMENTS)
    (out / "Dockerfile").write_text(LOCAL_DOCKERFILE)
    (out / "README.md").write_text(MODEL_CARD)
    return sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 2**20


def upload(out, repo_id, token):
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="model", private=False, exist_ok=True)
    api.upload_folder(folder_path=str(out), repo_id=repo_id, repo_type="model",
                      commit_message="Snap2Recipe (Gradio + ONNX)", delete_patterns=["custom_dishes/**"])
    return f"https://huggingface.co/{repo_id}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--site", default="web_space", help="folder from scripts/deploy_web.py (built if missing)")
    p.add_argument("--classifier", default=DEFAULT_CLASSIFIER, help="stage 1 model")
    p.add_argument("--ingredients", default="checkpoints/ingr_w2v/ingredients.pt")
    p.add_argument("--recipe", default="checkpoints/recipe_transformer/recipe.pt")
    p.add_argument("--out", default="render_app")
    p.add_argument("--custom-dishes", default="custom_dishes", help="folder with your own dishes")
    p.add_argument("--upload", action="store_true")
    p.add_argument("--repo-id", default=None, help="<hugging face user>/snap2recipe-app (public model repo)")
    p.add_argument("--token", default=None, help="Hugging Face token with write access (or HF_TOKEN)")
    args = p.parse_args()

    if args.upload and args.repo_id:  # keep the dishes and recipes added in the online app
        from snap2recipe.cloud_sync import pull
        try:
            pull(args.repo_id, args.custom_dishes, args.token)
        except Exception as err:
            print(f"no saved dishes yet: {err}")
    if not (Path(args.site) / "meta.json").exists():
        from snap2recipe.web_export import export_web
        export_web(args.classifier, args.ingredients, args.recipe, args.site, custom_dir=args.custom_dishes)
    size = build(args.site, args.out, args.custom_dishes)
    print(f"built {args.out}/ ({size:.0f} MB)")
    if args.upload:
        if not args.repo_id:
            p.error("--upload needs --repo-id <user>/<name>")
        (Path(args.out) / "hf_repo.txt").write_text(args.repo_id)
        print("uploaded:", upload(args.out, args.repo_id, args.token))
        dockerfile = RENDER_DOCKERFILE.format(repo_id=args.repo_id)
        Path("Dockerfile.render").write_text(dockerfile)
        print("\n===== Dockerfile for Render =====")
        print(dockerfile.rstrip())
        print("=" * 32)


if __name__ == "__main__":
    main()
