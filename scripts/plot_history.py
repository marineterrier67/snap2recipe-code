"""Plot the training curves of one or more runs.

  python scripts/plot_history.py checkpoints/scratch checkpoints/resnet50 --out reports/stage1_curves.png
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="run directories containing history.json")
    p.add_argument("--out", default="reports/curves.png")
    args = p.parse_args()

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(12, 4))
    for run in args.runs:
        history = json.loads((Path(run) / "history.json").read_text())
        epochs = [h["epoch"] for h in history]
        name = Path(run).name
        line, = ax_loss.plot(epochs, [h["train_loss"] for h in history], "--", label=f"{name} train")
        ax_loss.plot(epochs, [h["val_loss"] for h in history], color=line.get_color(), label=f"{name} val")
        ax_acc.plot(epochs, [h["train_acc"] for h in history], "--", color=line.get_color(), label=f"{name} train")
        ax_acc.plot(epochs, [h["val_acc"] for h in history], color=line.get_color(), label=f"{name} val")

    ax_loss.set(xlabel="epoch", ylabel="loss", title="Loss")
    ax_acc.set(xlabel="epoch", ylabel="accuracy", title="Top-1 accuracy")
    for ax in (ax_loss, ax_acc):
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
