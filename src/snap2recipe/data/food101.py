"""Food-101 dataset (stage 1): 101 dishes, 1000 images each.

Part of the train split is kept for validation. The test split is used only at the end.
"""
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms(train: bool, image_size: int = 224, augment: str = "basic"):
    """augment: 'none', 'basic' or 'strong'."""
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    if not train or augment == "none":
        return transforms.Compose([
            transforms.Resize(int(image_size * 256 / 224)),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            normalize,
        ])

    steps = [
        transforms.RandomResizedCrop(image_size, scale=(0.5, 1.0)),
        transforms.RandomHorizontalFlip(),
    ]
    if augment == "basic":
        steps.append(transforms.ColorJitter(0.2, 0.2, 0.2))
    elif augment == "strong":
        steps.append(transforms.TrivialAugmentWide())
    else:
        raise ValueError(f"unknown augment mode: {augment}")
    steps += [transforms.ToTensor(), normalize]
    if augment == "strong":
        steps.append(transforms.RandomErasing(p=0.25))
    return transforms.Compose(steps)


def _fake_dataset(n, num_classes, image_size, transform, seed):
    # Random images for quick tests (no download).
    ds = datasets.FakeData(size=n, image_size=(3, image_size, image_size),
                           num_classes=num_classes, transform=transform, random_offset=seed)
    ds.classes = [f"class_{i}" for i in range(num_classes)]
    return ds


def build_food101_loaders(root="data", image_size=224, batch_size=64, num_workers=4,
                          augment="basic", val_fraction=0.1, max_train_samples=None,
                          fake_data=False, seed=42):
    """Return the train, validation and test loaders and the class names."""
    train_tf = get_transforms(True, image_size, augment)
    eval_tf = get_transforms(False, image_size)

    if fake_data:
        num_classes = 5
        train_full = _fake_dataset(200, num_classes, image_size, train_tf, 0)
        val_full = _fake_dataset(200, num_classes, image_size, eval_tf, 0)
        test_set = _fake_dataset(50, num_classes, image_size, eval_tf, 1000)
    else:
        # same images, with and without augmentation
        train_full = datasets.Food101(root, split="train", transform=train_tf, download=True)
        val_full = datasets.Food101(root, split="train", transform=eval_tf, download=False)
        test_set = datasets.Food101(root, split="test", transform=eval_tf, download=False)
    class_names = list(train_full.classes)

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(train_full), generator=g).tolist()
    n_val = int(len(perm) * val_fraction)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    if max_train_samples:
        train_idx = train_idx[:max_train_samples]
        val_idx = val_idx[:max(max_train_samples // 5, 1)]

    train_set = Subset(train_full, train_idx)
    val_set = Subset(val_full, val_idx)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=pin, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=pin)
    return train_loader, val_loader, test_loader, class_names
