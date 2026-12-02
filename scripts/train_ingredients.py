"""Stage 2: predict the ingredients from the photo.

  python scripts/train_ingredients.py --init-from checkpoints/resnet50/best.pt --run-name ingr_linear
  python scripts/train_ingredients.py --init-from checkpoints/resnet50/best.pt \
      --word2vec checkpoints/w2v_ingredients/embeddings.pt --run-name ingr_w2v
"""
import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snap2recipe.data import get_transforms  # noqa: E402
from snap2recipe.data.recipes import RecipeImageDataset, load_prepared  # noqa: E402
from snap2recipe.engine import evaluate_multilabel, train_multilabel_epoch  # noqa: E402
from snap2recipe.models import AVAILABLE_MODELS, IngredientModel, save_ingredient_model  # noqa: E402
from snap2recipe.utils import EarlyStopping, count_parameters, get_device, save_json, set_seed  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prepared-dir", default="data/recipes")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--augment", choices=["none", "basic", "strong"], default="basic")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--model", choices=AVAILABLE_MODELS, default="resnet50",
                   help="ignored with --init-from (the checkpoint decides)")
    p.add_argument("--init-from", default=None, help="stage 1 classifier checkpoint")
    p.add_argument("--word2vec", default=None, help="embeddings.pt from train_word2vec.py")
    p.add_argument("--freeze-vectors", action="store_true", help="keep word2vec vectors fixed")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--freeze-epochs", type=int, default=2)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--backbone-lr-mult", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--run-name", default=None)
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    out_dir = Path(args.out_dir) / (args.run_name or f"ingredients_{time.strftime('%Y%m%d-%H%M%S')}")
    out_dir.mkdir(parents=True, exist_ok=True)

    records, vocab, images_dir = load_prepared(args.prepared_dir)
    split = {s: [r for r in records if r["split"] == s] for s in ("train", "val", "test")}
    train_tf = get_transforms(True, args.image_size, args.augment)
    eval_tf = get_transforms(False, args.image_size)
    pin = torch.cuda.is_available()
    loaders = {
        s: DataLoader(RecipeImageDataset(split[s], vocab, images_dir, train_tf if s == "train" else eval_tf),
                      batch_size=args.batch_size, shuffle=(s == "train"), drop_last=(s == "train"),
                      num_workers=args.num_workers, pin_memory=pin)
        for s in split
    }
    print(f"device: {device} | ingredients: {len(vocab)} | "
          + " | ".join(f"{s}: {len(v)}" for s, v in split.items()))

    model_name = args.model
    if args.init_from:
        model_name = torch.load(args.init_from, map_location="cpu", weights_only=False)["model_name"]
    vectors = None
    if args.word2vec:
        emb = torch.load(args.word2vec, map_location="cpu", weights_only=False)
        if emb["ingredient_vocab"] != vocab:
            raise ValueError("word2vec vocabulary differs from data vocabulary: retrain train_word2vec.py")
        vectors = emb["ingredient_vectors"]

    model = IngredientModel(model_name, len(vocab), pretrained=not args.init_from and model_name != "simplecnn",
                            dropout=args.dropout, ingredient_vectors=vectors, freeze_vectors=args.freeze_vectors)
    if args.init_from:
        model.load_backbone_from(args.init_from)
    model.to(device)
    print(f"model: {model_name} | head: {model.head_type} | init: {args.init_from or 'imagenet'} | "
          f"params: {count_parameters(model, False):,}")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.param_groups(args.lr, args.backbone_lr_mult, args.weight_decay), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    early_stopping = EarlyStopping(patience=args.patience, mode="max")

    history = []
    for epoch in range(1, args.epochs + 1):
        frozen = epoch <= args.freeze_epochs
        model.freeze_backbone(frozen)
        train_m = train_multilabel_epoch(model, loaders["train"], criterion, optimizer, device, scaler)
        scheduler.step()
        val_m = evaluate_multilabel(model, loaders["val"], criterion, device)

        row = {"epoch": epoch, "frozen_backbone": frozen, "train_loss": train_m["loss"],
               **{f"val_{k}": v for k, v in val_m.items()}}
        history.append(row)
        print(f"epoch {epoch:3d}/{args.epochs} | train loss {train_m['loss']:.4f} | val loss {val_m['loss']:.4f} "
              f"P {val_m['precision']:.3f} R {val_m['recall']:.3f} F1 {val_m['f1']:.3f} "
              f"(thr {val_m['threshold']:.2f}){' (frozen)' if frozen else ''}")

        if early_stopping.step(val_m["f1"]):
            save_ingredient_model(model, out_dir / "ingredients.pt", vocab, val_m["threshold"],
                                  {"epoch": epoch, "val_f1": val_m["f1"], "args": vars(args)})
        save_json(history, out_dir / "history.json")
        if early_stopping.should_stop:
            print(f"early stopping at epoch {epoch} (best val F1 {early_stopping.best:.4f})")
            break

    ckpt = torch.load(out_dir / "ingredients.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test_m = evaluate_multilabel(model, loaders["test"], criterion, device, threshold=ckpt["threshold"])
    print(f"test (best epoch {ckpt['epoch']}, thr {ckpt['threshold']:.2f}): "
          f"P {test_m['precision']:.3f} R {test_m['recall']:.3f} F1 {test_m['f1']:.3f} "
          f"sample-F1 {test_m['sample_f1']:.3f}")
    save_json({"run": out_dir.name, "best_epoch": ckpt["epoch"], "threshold": ckpt["threshold"],
               **{f"test_{k}": v for k, v in test_m.items()}, "args": vars(args)}, out_dir / "results.json")


if __name__ == "__main__":
    main()
