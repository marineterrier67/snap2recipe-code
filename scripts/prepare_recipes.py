"""Download and clean the Epicurious recipes dataset (stages 2 and 3).

  python scripts/prepare_recipes.py --download
  python scripts/prepare_recipes.py --csv recipes.csv --images-dir "Food Images"

Writes data/recipes/recipes.jsonl and data/recipes/vocab.json.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snap2recipe.data.recipes import prepare_recipes  # noqa: E402

KAGGLE_DATASET = "pes12017000148/food-ingredients-and-recipe-dataset-with-images"


def locate(root):
    """Find the CSV file and the image folder."""
    root = Path(root)
    csvs = sorted(root.rglob("*.csv"), key=lambda p: p.stat().st_size, reverse=True)
    dirs = Counter(p.parent for p in root.rglob("*.jpg"))
    if not csvs or not dirs:
        raise FileNotFoundError(f"no CSV or .jpg images found under {root}")
    return csvs[0], dirs.most_common(1)[0][0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--download", action="store_true", help="download with kagglehub")
    p.add_argument("--root", default=None, help="folder of an already unzipped download")
    p.add_argument("--csv", default=None)
    p.add_argument("--images-dir", default=None)
    p.add_argument("--out-dir", default="data/recipes")
    p.add_argument("--min-count", type=int, default=20, help="keep ingredients seen in >= this many recipes")
    p.add_argument("--max-vocab", type=int, default=300)
    p.add_argument("--keep-cuts", action="store_true",
                   help="keep 'chicken thigh', 'ground beef'... as separate labels instead of one label per meat")
    args = p.parse_args()

    if args.download:
        import kagglehub
        root = kagglehub.dataset_download(KAGGLE_DATASET)
        csv, images_dir = locate(root)
    elif args.root:
        csv, images_dir = locate(args.root)
    elif args.csv and args.images_dir:
        csv, images_dir = Path(args.csv), Path(args.images_dir)
    else:
        p.error("use --download, --root, or --csv with --images-dir")
    print(f"csv: {csv}\nimages: {images_dir}")

    records, vocab = prepare_recipes(csv, images_dir, args.out_dir, args.min_count, args.max_vocab,
                                     merge_cuts=not args.keep_cuts)
    splits = Counter(r["split"] for r in records)
    per_recipe = sum(len(r["ingredients"]) for r in records) / max(len(records), 1)
    counts = Counter(name for r in records for name in r["ingredients"])
    print(f"recipes with an image: {len(records)} ({dict(splits)})")
    print(f"label ingredients: {len(vocab)} | mean per recipe: {per_recipe:.1f}")
    print("most common:", ", ".join(f"{n} ({c})" for n, c in counts.most_common(25)))
    print(f"saved to {args.out_dir}/")


if __name__ == "__main__":
    main()
