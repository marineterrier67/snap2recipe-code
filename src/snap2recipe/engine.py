"""Training and evaluation loops."""
import math

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm


def topk_correct(logits, targets, ks=(1, 5)):
    maxk = min(max(ks), logits.size(1))
    _, pred = logits.topk(maxk, dim=1)
    correct = pred.eq(targets.view(-1, 1))
    return [correct[:, :min(k, maxk)].any(dim=1).sum().item() for k in ks]


def train_one_epoch(model, loader, criterion, optimizer, device, scaler=None, scheduler=None):
    """Train for one epoch."""
    model.train()
    total_loss, total_correct, total = 0.0, 0, 0
    use_amp = scaler is not None and scaler.is_enabled()

    for images, labels in tqdm(loader, desc="train", leave=False):
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item() * images.size(0)
        total_correct += (logits.argmax(1) == labels).sum().item()
        total += images.size(0)

    return {"loss": total_loss / total, "acc": total_correct / total}


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, top1, top5, total = 0.0, 0, 0, 0

    for images, labels in tqdm(loader, desc="eval", leave=False):
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        total_loss += criterion(logits, labels).item() * images.size(0)
        c1, c5 = topk_correct(logits, labels, ks=(1, 5))
        top1 += c1
        top5 += c5
        total += images.size(0)

    return {"loss": total_loss / total, "acc": top1 / total, "top5": top5 / total}


@torch.no_grad()
def predict_all(model, loader, device):
    """Return all predictions and labels."""
    model.eval()
    preds, targets = [], []
    for images, labels in tqdm(loader, desc="predict", leave=False):
        preds.append(model(images.to(device)).argmax(1).cpu())
        targets.append(labels)
    return torch.cat(preds), torch.cat(targets)


# ---------------------------------------------------------------- stage 2

def multilabel_metrics(probs, targets, threshold=0.5):
    """Precision, recall and F1 for multi-label prediction."""
    pred = (probs >= threshold).float()
    tp = (pred * targets).sum()
    precision = (tp / pred.sum().clamp(min=1)).item()
    recall = (tp / targets.sum().clamp(min=1)).item()
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    tp_i = (pred * targets).sum(1)
    f1_i = 2 * tp_i / (pred.sum(1) + targets.sum(1)).clamp(min=1)
    return {"precision": precision, "recall": recall, "f1": f1, "sample_f1": f1_i.mean().item()}


def best_threshold(probs, targets):
    """Find the threshold with the best F1 (on the validation set)."""
    grid = [t / 100 for t in range(5, 96, 5)]
    scores = [multilabel_metrics(probs, targets, t)["f1"] for t in grid]
    i = max(range(len(grid)), key=scores.__getitem__)
    return grid[i]


def train_multilabel_epoch(model, loader, criterion, optimizer, device, scaler=None):
    model.train()
    total_loss, total = 0.0, 0
    use_amp = scaler is not None and scaler.is_enabled()

    for images, targets in tqdm(loader, desc="train", leave=False):
        images, targets = images.to(device, non_blocking=True), targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            loss = criterion(model(images), targets)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        total_loss += loss.item() * images.size(0)
        total += images.size(0)
    return {"loss": total_loss / total}


@torch.no_grad()
def evaluate_multilabel(model, loader, criterion, device, threshold=None):
    """If threshold is None, find the best one on this set."""
    model.eval()
    total_loss, probs, targets = 0.0, [], []
    for images, y in tqdm(loader, desc="eval", leave=False):
        images, y = images.to(device), y.to(device)
        logits = model(images)
        total_loss += criterion(logits, y).item() * images.size(0)
        probs.append(torch.sigmoid(logits).cpu())
        targets.append(y.cpu())
    probs, targets = torch.cat(probs), torch.cat(targets)
    if threshold is None:
        threshold = best_threshold(probs, targets)
    return {"loss": total_loss / len(targets), "threshold": threshold,
            **multilabel_metrics(probs, targets, threshold)}


# ---------------------------------------------------------------- stage 3

def train_seq_epoch(model, loader, optimizer, device, scaler=None, label_smoothing=0.1, clip=1.0):
    """Train the recipe model for one epoch (teacher forcing)."""
    model.train()
    total_loss, total_tokens = 0.0, 0
    use_amp = scaler is not None and scaler.is_enabled()

    for images, ingredients, tokens in tqdm(loader, desc="train", leave=False):
        images, ingredients, tokens = images.to(device), ingredients.to(device), tokens.to(device)
        tokens_in, target = tokens[:, :-1], tokens[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images, ingredients, tokens_in)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), target.reshape(-1),
                                   ignore_index=0, label_smoothing=label_smoothing)

        if use_amp:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)  # avoid exploding gradients in LSTMs
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()

        n = (target != 0).sum().item()
        total_loss += loss.item() * n
        total_tokens += n
    return {"loss": total_loss / total_tokens}


@torch.no_grad()
def evaluate_seq(model, loader, device):
    """Return the loss and the perplexity."""
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for images, ingredients, tokens in tqdm(loader, desc="eval", leave=False):
        images, ingredients, tokens = images.to(device), ingredients.to(device), tokens.to(device)
        logits = model(images, ingredients, tokens[:, :-1])
        target = tokens[:, 1:]
        total_loss += F.cross_entropy(logits.reshape(-1, logits.size(-1)), target.reshape(-1),
                                      ignore_index=0, reduction="sum").item()
        total_tokens += (target != 0).sum().item()
    loss = total_loss / total_tokens
    return {"loss": loss, "perplexity": math.exp(min(loss, 20))}
