"""Stage 1: dish classifiers.

Each model = backbone (photo -> feature map) + head (features -> dish).
Stages 2 and 3 reuse the backbone.
"""
import torch
import torch.nn as nn
from torchvision import models

AVAILABLE_MODELS = ["simplecnn", "resnet18", "resnet50", "efficientnet_b0"]


def conv_block(in_ch, out_ch):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    """Simple CNN trained from scratch (baseline)."""

    def __init__(self, channels=(32, 64, 128, 256, 512)):
        super().__init__()
        layers, in_ch = [], 3
        for ch in channels:
            layers.append(conv_block(in_ch, ch))
            in_ch = ch
        self.features = nn.Sequential(*layers)
        self.out_dim = in_ch

    def forward(self, x):
        return self.features(x)  # 224x224 photo -> (B, 512, 7, 7)


def build_backbone(name, pretrained=True):
    """Return the backbone and its number of output channels."""
    if name == "simplecnn":
        net = SimpleCNN()
        return net, net.out_dim
    if name in ("resnet18", "resnet50"):
        weights = "DEFAULT" if pretrained else None
        net = getattr(models, name)(weights=weights)
        dim = net.fc.in_features
        backbone = nn.Sequential(*list(net.children())[:-2])  # remove the last layers
        return backbone, dim
    if name == "efficientnet_b0":
        net = models.efficientnet_b0(weights="DEFAULT" if pretrained else None)
        return net.features, net.classifier[1].in_features
    raise ValueError(f"unknown model '{name}', choose from {AVAILABLE_MODELS}")


class FoodClassifier(nn.Module):
    def __init__(self, model_name, num_classes, pretrained=True, dropout=0.3):
        super().__init__()
        self.model_name = model_name
        self.backbone, self.feature_dim = build_backbone(model_name, pretrained)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, num_classes),
        )

    def forward_features(self, x):
        """Feature map (B, C, 7, 7) used by stages 2 and 3."""
        return self.backbone(x)

    def forward(self, x):
        feats = self.pool(self.forward_features(x)).flatten(1)
        return self.head(feats)

    def freeze_backbone(self, freeze=True):
        """Freeze the backbone: only the head is trained."""
        for p in self.backbone.parameters():
            p.requires_grad = not freeze

    def param_groups(self, lr, backbone_lr_mult=0.1, weight_decay=1e-4):
        """Smaller learning rate for the pretrained backbone."""
        mult = 1.0 if self.model_name == "simplecnn" else backbone_lr_mult
        return [
            {"params": self.backbone.parameters(), "lr": lr * mult, "weight_decay": weight_decay},
            {"params": self.head.parameters(), "lr": lr, "weight_decay": weight_decay},
        ]


def save_classifier(model, path, class_names, extra=None):
    torch.save({
        "model_name": model.model_name,
        "num_classes": len(class_names),
        "class_names": class_names,
        "state_dict": model.state_dict(),
        **(extra or {}),
    }, path)


def load_classifier(path, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = FoodClassifier(ckpt["model_name"], ckpt["num_classes"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt["class_names"], ckpt
