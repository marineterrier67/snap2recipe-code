"""Stage 1: train a dish classifier on Food-101.

  # quick test with random images
  python scripts/train_classifier.py --fake-data --model simplecnn --epochs 1 --batch-size 8

  # CNN from scratch
  python scripts/train_classifier.py --model simplecnn --epochs 30 --lr 1e-3 --run-name scratch

  # transfer learning
  python scripts/train_classifier.py --model resnet50 --epochs 10 --freeze-epochs 2 --run-name resnet50
"""
import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snap2recipe.data import build_food101_loaders  # noqa: E402
from snap2recipe.engine import evaluate, train_one_epoch  # noqa: E402
from snap2recipe.models import AVAILABLE_MODELS, FoodClassifier, save_classifier  # noqa: E402
from snap2recipe.utils import EarlyStopping, count_parameters, get_device, save_json, set_seed  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # data
    p.add_argument("--data-dir", default="data")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--augment", choices=["none", "basic", "strong"], default="basic")
    p.add_argument("--max-train-samples", type=int, default=None, help="subsample for fast experiments")
    p.add_argument("--fake-data", action="store_true", help="random images, for smoke tests")
    p.add_argument("--num-workers", type=int, default=4)
    # model
    p.add_argument("--model", choices=AVAILABLE_MODELS, default="resnet50")
    p.add_argument("--no-pretrained", action="store_true", help="random init even for ResNet/EfficientNet")
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--freeze-epochs", type=int, default=0, help="epochs with frozen backbone (head only)")
    # optimizer
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--optimizer", choices=["sgd", "adam", "adamw"], default="adamw")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--backbone-lr-mult", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--scheduler", choices=["none", "step", "cosine", "onecycle"], default="cosine")
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=5, help="early stopping on val acc, 0 = off")
    p.add_argument("--amp", action="store_true", help="mixed precision (CUDA only)")
    # other
    p.add_argument("--run-name", default=None)
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_optimizer(args, model):
    groups = model.param_groups(args.lr, args.backbone_lr_mult, args.weight_decay)
    if args.optimizer == "sgd":
        return torch.optim.SGD(groups, lr=args.lr, momentum=0.9, nesterov=True)
    if args.optimizer == "adam":
        return torch.optim.Adam(groups, lr=args.lr)
    return torch.optim.AdamW(groups, lr=args.lr)


def build_scheduler(args, optimizer, steps_per_epoch):
    """Return the scheduler and whether it is updated after each batch."""
    if args.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(args.epochs // 3, 1), gamma=0.1), False
    if args.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs), False
    if args.scheduler == "onecycle":
        max_lrs = [g["lr"] for g in optimizer.param_groups]
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=max_lrs, epochs=args.epochs, steps_per_epoch=steps_per_epoch), True
    return None, False


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    run_name = args.run_name or f"{args.model}_{time.strftime('%Y%m%d-%H%M%S')}"
    out_dir = Path(args.out_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device: {device} | run: {out_dir}")

    train_loader, val_loader, test_loader, class_names = build_food101_loaders(
        root=args.data_dir, image_size=args.image_size, batch_size=args.batch_size,
        num_workers=args.num_workers, augment=args.augment,
        max_train_samples=args.max_train_samples, fake_data=args.fake_data, seed=args.seed)
    print(f"classes: {len(class_names)} | train: {len(train_loader.dataset)} | "
          f"val: {len(val_loader.dataset)} | test: {len(test_loader.dataset)}")

    pretrained = not args.no_pretrained and args.model != "simplecnn"
    model = FoodClassifier(args.model, len(class_names), pretrained=pretrained, dropout=args.dropout).to(device)
    print(f"model: {args.model} (pretrained={pretrained}) | params: {count_parameters(model, False):,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = build_optimizer(args, model)
    scheduler, step_per_batch = build_scheduler(args, optimizer, len(train_loader))
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    early_stopping = EarlyStopping(patience=args.patience, mode="max")

    history = []
    for epoch in range(1, args.epochs + 1):
        frozen = epoch <= args.freeze_epochs
        model.freeze_backbone(frozen)

        train_m = train_one_epoch(model, train_loader, criterion, optimizer, device, scaler,
                                  scheduler if step_per_batch else None)
        if scheduler is not None and not step_per_batch:
            scheduler.step()
        val_m = evaluate(model, val_loader, criterion, device)

        row = {"epoch": epoch, "frozen_backbone": frozen, "lr": optimizer.param_groups[-1]["lr"],
               "train_loss": train_m["loss"], "train_acc": train_m["acc"],
               "val_loss": val_m["loss"], "val_acc": val_m["acc"], "val_top5": val_m["top5"]}
        history.append(row)
        print(f"epoch {epoch:3d}/{args.epochs} | train loss {row['train_loss']:.4f} acc {row['train_acc']:.4f} | "
              f"val loss {row['val_loss']:.4f} acc {row['val_acc']:.4f} top5 {row['val_top5']:.4f}"
              f"{' (frozen)' if frozen else ''}")

        if early_stopping.step(val_m["acc"]):
            save_classifier(model, out_dir / "best.pt", class_names,
                            {"epoch": epoch, "val_acc": val_m["acc"], "args": vars(args)})
        save_json(history, out_dir / "history.json")
        if early_stopping.should_stop:
            print(f"early stopping at epoch {epoch} (best val acc {early_stopping.best:.4f})")
            break

    # test the best model
    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test_m = evaluate(model, test_loader, criterion, device)
    print(f"test (best epoch {ckpt['epoch']}): acc {test_m['acc']:.4f} top5 {test_m['top5']:.4f}")
    save_json({"run": run_name, "best_epoch": ckpt["epoch"], "best_val_acc": ckpt["val_acc"],
               "test_acc": test_m["acc"], "test_top5": test_m["top5"], "args": vars(args)},
              out_dir / "results.json")


if __name__ == "__main__":
    main()
