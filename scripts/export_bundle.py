"""Pack the three trained models into one smaller file for the demo.

  python scripts/export_bundle.py --out models/snap2recipe_v4.pt
  python app/app.py --bundle models/snap2recipe_v4.pt
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snap2recipe.bundle import export_bundle  # noqa: E402

DEFAULT_CLASSIFIER = next((c for c in ["checkpoints/resnet50_vn/best.pt", "checkpoints/resnet50/best.pt"]
                           if Path(c).exists()), "checkpoints/resnet50/best.pt")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--classifier", default=DEFAULT_CLASSIFIER, help="stage 1 model")
    p.add_argument("--ingredients", default="checkpoints/ingr_w2v/ingredients.pt")
    p.add_argument("--recipe", default="checkpoints/recipe_transformer/recipe.pt")
    p.add_argument("--out", default="models/snap2recipe_v4.pt")
    p.add_argument("--float32", action="store_true", help="keep float32 weights (2x bigger)")
    args = p.parse_args()

    info = export_bundle(args.classifier, args.ingredients, args.recipe, args.out, half=not args.float32)
    print(f"bundle: {info['path']} ({info['size_mb']:.0f} MB, the three checkpoints were {info['before_mb']:.0f} MB)")
    print(f"stage 1 CNN shared with stage 3: {info['shared_backbone']} | "
          f"closest-recipe index copied: {info['recipes_index']}")


if __name__ == "__main__":
    main()
