"""Stage 2: learn word2vec vectors for the ingredients.

  python scripts/train_word2vec.py --corpus ingredients --run-name w2v_ingredients
  python scripts/train_word2vec.py --corpus instructions --run-name w2v_instructions
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snap2recipe.data.recipes import load_prepared  # noqa: E402
from snap2recipe.models.word2vec import SkipGramNS, build_word_vocab, make_pairs, nearest, tokenize  # noqa: E402
from snap2recipe.utils import get_device, save_json, set_seed  # noqa: E402

PROBES = ["garlic", "butter", "lemon", "soy sauce", "cinnamon", "chicken", "basil", "chocolate", "rice", "egg"]


def ingredient_vectors_from_words(vectors, word2idx, vocab):
    """An ingredient with several words gets the mean of the word vectors."""
    out = torch.zeros(len(vocab), vectors.size(1))
    for i, name in enumerate(vocab):
        ids = [word2idx[w] for w in name.split() if w in word2idx]
        if ids:
            out[i] = vectors[ids].mean(0)
    return out


def save_pca_plot(vectors, words, path, n=80):
    import matplotlib.pyplot as plt

    x = vectors[:n] - vectors[:n].mean(0)
    _, _, v = torch.pca_lowrank(x, q=2)
    xy = (x @ v[:, :2]).numpy()
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.scatter(xy[:, 0], xy[:, 1], s=8)
    for (px, py), w in zip(xy, words[:n]):
        ax.annotate(w, (px, py), fontsize=7)
    ax.set_title("Ingredient embeddings (PCA, most frequent first)")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prepared-dir", default="data/recipes")
    p.add_argument("--corpus", choices=["ingredients", "instructions"], default="ingredients")
    p.add_argument("--dim", type=int, default=100)
    p.add_argument("--window", type=int, default=5, help="instructions corpus only")
    p.add_argument("--min-count", type=int, default=5, help="instructions corpus only")
    p.add_argument("--negatives", type=int, default=5)
    p.add_argument("--subsample", type=float, default=None, help="default 1e-2 (ingredients) / 1e-4 (instructions)")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--max-pairs", type=int, default=20_000_000)
    p.add_argument("--run-name", default=None)
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    set_seed(args.seed)
    device = get_device()
    out_dir = Path(args.out_dir) / (args.run_name or f"w2v_{args.corpus}")
    out_dir.mkdir(parents=True, exist_ok=True)

    records, vocab, _ = load_prepared(args.prepared_dir)
    train = [r for r in records if r["split"] == "train"]  # do not use test recipes

    if args.corpus == "ingredients":
        sentences = [r["ingredients"] for r in train]
        words = list(vocab)
        index = {w: i for i, w in enumerate(words)}
        counts = torch.zeros(len(words))
        for s in sentences:
            for name in s:
                counts[index[name]] += 1
        window, subsample = None, args.subsample if args.subsample is not None else 1e-2
    else:
        sentences = [tokenize(r["instructions"]) for r in train]
        words, counts = build_word_vocab(sentences, args.min_count)
        window, subsample = args.window, args.subsample if args.subsample is not None else 1e-4
    word2idx = {w: i for i, w in enumerate(words)}

    noise = counts.clamp(min=1) ** 0.75  # negative sampling distribution
    noise = (noise / noise.sum()).to(device)
    model = SkipGramNS(len(words), args.dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    print(f"device: {device} | corpus: {args.corpus} | sentences: {len(sentences)} | vocab: {len(words)}")

    history = []
    for epoch in range(1, args.epochs + 1):
        # new pairs each epoch
        pairs = make_pairs(sentences, word2idx, window, counts, subsample, args.max_pairs, seed=epoch)
        pairs = pairs[torch.randperm(len(pairs))].long()
        total = 0.0
        for start in range(0, len(pairs), args.batch_size):
            batch = pairs[start:start + args.batch_size].to(device)
            neg = torch.multinomial(noise, batch.size(0) * args.negatives, replacement=True)
            loss = model(batch[:, 0], batch[:, 1], neg.view(batch.size(0), args.negatives))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * batch.size(0)
        avg = total / max(len(pairs), 1)
        history.append({"epoch": epoch, "loss": avg, "pairs": len(pairs)})
        print(f"epoch {epoch}/{args.epochs} | pairs {len(pairs):,} | loss {avg:.4f}")

    vectors = model.vectors.cpu()
    ingredient_vectors = vectors if args.corpus == "ingredients" else \
        ingredient_vectors_from_words(vectors, word2idx, vocab)

    print("\nnearest neighbours (cosine):")
    neighbours = {}
    for q in PROBES:
        if q in vocab:
            neighbours[q] = nearest(ingredient_vectors, vocab, q)
            print(f"  {q:12s} -> {', '.join(w for w, _ in neighbours[q])}")

    torch.save({"corpus": args.corpus, "words": words, "vectors": vectors,
                "ingredient_vocab": vocab, "ingredient_vectors": ingredient_vectors, "args": vars(args)},
               out_dir / "embeddings.pt")
    save_json({"history": history, "neighbours": neighbours}, out_dir / "results.json")
    save_pca_plot(ingredient_vectors, vocab, out_dir / "ingredients_pca.png")
    print(f"saved {out_dir / 'embeddings.pt'} and {out_dir / 'ingredients_pca.png'}")


if __name__ == "__main__":
    main()
