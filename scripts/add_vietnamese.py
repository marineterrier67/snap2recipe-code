"""Add the 30 Vietnamese dishes (30VNFoods) to the stage 1 model: 101 + 29 = 130 dishes (pho is in both).

The CNN does not change: only the last layer is trained, on saved CNN features.
So stages 2 and 3 do not need retraining.

  python scripts/add_vietnamese.py --download --classifier checkpoints/resnet50/best.pt --run-name resnet50_vn
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snap2recipe.data import get_transforms  # noqa: E402
from snap2recipe.data import vietnamese  # noqa: E402
from snap2recipe.models import load_classifier, save_classifier  # noqa: E402
from snap2recipe.models.classifier import FoodClassifier  # noqa: E402
from snap2recipe.utils import get_device, save_json, set_seed  # noqa: E402


class ImageList(Dataset):
    def __init__(self, items, transform):
        self.items, self.transform = items, transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        return self.transform(Image.open(path).convert("RGB")), label


@torch.no_grad()
def extract(model, dataset, device, batch_size, num_workers):
    """CNN features (N, C) and labels (N,) of a dataset."""
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers, pin_memory=device.type == "cuda")
    feats, labels = [], []
    for i, (x, y) in enumerate(loader):
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            f = model.pool(model.forward_features(x.to(device))).flatten(1)
        feats.append(f.float().cpu())
        labels.append(torch.as_tensor(y))
        if i % 50 == 0:
            print(f"  {i * batch_size}/{len(dataset)} images", flush=True)
    return torch.cat(feats), torch.cat(labels)


def per_class(items, n, seed):
    """Keep at most n images per class."""
    rng = np.random.default_rng(seed)
    out, seen = [], {}
    for i in rng.permutation(len(items)):
        label = items[i][1]
        if seen.get(label, 0) < n:
            seen[label] = seen.get(label, 0) + 1
            out.append(items[i])
    return out


def food101_items(root, split):
    from torchvision.datasets import Food101
    ds = Food101(root, split=split, download=True)
    return list(zip(ds._image_files, ds._labels)), list(ds.classes)


def fake_food101(n_classes=5, n=40):
    """Small random dataset in place of Food-101 (for tests)."""
    root = Path("data/fake_food101")
    items = []
    for c in range(n_classes):
        (root / f"class_{c}").mkdir(parents=True, exist_ok=True)
        for i in range(n):
            path = root / f"class_{c}" / f"{i}.jpg"
            if not path.exists():
                rng = np.random.default_rng(c * 1000 + i)
                Image.fromarray(rng.integers(0, 255, (64, 64, 3)).astype("uint8")).save(path)
            items.append((path, c))
    return items


def accuracy(logits, labels, mask=None):
    ok = logits.argmax(1) == labels
    return float(ok[mask].float().mean()) if mask is not None else float(ok.float().mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--classifier", default="checkpoints/resnet50/best.pt", help="trained stage 1 model")
    p.add_argument("--download", action="store_true", help="download 30VNFoods with kagglehub")
    p.add_argument("--vn-root", default=None, help="folder of 30VNFoods if already downloaded")
    p.add_argument("--data-dir", default="data", help="Food-101 folder")
    p.add_argument("--food101-train", type=int, default=250, help="Food-101 train images per class")
    p.add_argument("--food101-test", type=int, default=50, help="Food-101 test images per class")
    p.add_argument("--fake-food101", action="store_true", help="random images instead of Food-101 (tests)")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--run-name", default="resnet50_vn")
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    set_seed(args.seed)
    device = get_device()
    out_dir = Path(args.out_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    old, old_classes, ckpt = load_classifier(args.classifier, map_location=device)
    old.to(device).eval()

    # ---- the dishes
    vn_root = vietnamese.download() if args.download else Path(args.vn_root)
    vn, vn_classes = vietnamese.load_samples(vn_root, seed=args.seed)
    classes = list(old_classes) + [c for c in vn_classes if c not in old_classes]  # pho is already there
    index = {c: i for i, c in enumerate(classes)}
    vn = {s: [(path, index[c]) for path, c in items] for s, items in vn.items()}
    print(f"30VNFoods: {len(vn_classes)} dishes | train {len(vn['train'])} | val {len(vn['val'])} | "
          f"test {len(vn['test'])} | all dishes: {len(classes)}")

    if args.fake_food101:
        food_train = fake_food101(len(old_classes))
        food_test = food_train[::4]
    else:
        food_train, _ = food101_items(args.data_dir, "train")
        food_test, _ = food101_items(args.data_dir, "test")
    food_train = per_class(food_train, args.food101_train, args.seed)
    food_test = per_class(food_test, args.food101_test, args.seed + 1)
    n_val = len(food_train) // 10
    food_val, food_train = food_train[:n_val], food_train[n_val:]

    # ---- CNN features (computed once)
    tf = get_transforms(False, args.image_size)
    sets = {"train": food_train + vn["train"], "val": food_val + vn["val"], "test": food_test + vn["test"]}
    data = {}
    for split, items in sets.items():
        print(f"features {split}: {len(items)} images")
        data[split] = extract(old, ImageList(items, tf), device, args.batch_size, args.num_workers)

    # ---- new last layer: the 101 old rows are copied, the new rows are learned
    n_old = len(old_classes)
    head = nn.Linear(old.feature_dim, len(classes)).to(device)
    with torch.no_grad():
        head.weight[:n_old] = old.head[1].weight
        head.bias[:n_old] = old.head[1].bias
        head.weight[n_old:].normal_(0, 0.01)
        head.bias[n_old:] = old.head[1].bias.mean()
    x_train, y_train = data["train"][0].to(device), data["train"][1].to(device)
    counts = torch.bincount(y_train, minlength=len(classes)).float().clamp(min=1)
    criterion = nn.CrossEntropyLoss(weight=(counts.mean() / counts), label_smoothing=0.1)  # balance the classes
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    x_val, y_val = data["val"][0].to(device), data["val"][1].to(device)
    dropout = nn.Dropout(0.3)

    history, best, best_state = [], -1.0, None
    for epoch in range(1, args.epochs + 1):
        head.train()
        perm = torch.randperm(len(x_train), device=device)
        total = 0.0
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            loss = criterion(head(dropout(x_train[idx])), y_train[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss) * len(idx)
        scheduler.step()
        head.eval()
        with torch.no_grad():
            val_acc = accuracy(head(x_val), y_val)
        history.append({"epoch": epoch, "train_loss": total / len(perm), "val_acc": val_acc})
        print(f"epoch {epoch:3d}/{args.epochs} | train loss {total / len(perm):.4f} | val acc {val_acc:.4f}")
        if val_acc > best:
            best, best_state = val_acc, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)

    # ---- test: all dishes, Food-101 dishes only, Vietnamese dishes only
    x_test, y_test = data["test"][0].to(device), data["test"][1].to(device)
    with torch.no_grad():
        logits = head(x_test)
        old_logits = old.head(x_test)
    is_food = torch.arange(len(y_test), device=device) < len(food_test)
    results = {"classes": len(classes), "best_val_acc": best,
               "test_acc": accuracy(logits, y_test),
               "test_acc_food101": accuracy(logits, y_test, is_food),
               "test_acc_vietnamese": accuracy(logits, y_test, ~is_food),
               "test_acc_food101_before": accuracy(old_logits, y_test, is_food),
               "test_acc_per_vietnamese_dish": {
                   c: accuracy(logits, y_test, y_test == index[c]) for c in vn_classes
                   if bool((y_test == index[c]).any())}}
    print(f"test acc: all {results['test_acc']:.4f} | Food-101 {results['test_acc_food101']:.4f} "
          f"(before {results['test_acc_food101_before']:.4f}) | Vietnamese {results['test_acc_vietnamese']:.4f}")

    # ---- save a normal stage 1 checkpoint (same CNN, bigger last layer)
    model = FoodClassifier(ckpt["model_name"], len(classes), pretrained=False)
    model.backbone.load_state_dict(old.backbone.state_dict())
    model.head[1].load_state_dict({k: v.cpu() for k, v in head.state_dict().items()})
    save_classifier(model.cpu(), out_dir / "best.pt", classes,
                    {"epoch": args.epochs, "val_acc": best, "args": vars(args), "base": str(args.classifier)})
    save_json(history, out_dir / "history.json")
    save_json(results, out_dir / "results.json")
    size = (out_dir / "best.pt").stat().st_size / 2**20
    print(f"saved {out_dir / 'best.pt'} ({size:.0f} MB)")


if __name__ == "__main__":
    main()
