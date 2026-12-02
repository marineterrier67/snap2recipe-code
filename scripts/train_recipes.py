"""Stage 3: generate the recipe from the photo and the ingredients.

  python scripts/train_recipes.py --decoder lstm        --init-from checkpoints/resnet50/best.pt --run-name recipe_lstm
  python scripts/train_recipes.py --decoder lstm_attn   --init-from checkpoints/resnet50/best.pt --run-name recipe_lstm_attn
  python scripts/train_recipes.py --decoder transformer --init-from checkpoints/resnet50/best.pt --run-name recipe_transformer
"""
import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from snap2recipe.data import get_transforms  # noqa: E402
from snap2recipe.data.recipes import RecipeTextDataset, collate_recipes, load_prepared  # noqa: E402
from snap2recipe.data.text import Tokenizer, tokenize_text  # noqa: E402
from snap2recipe.engine import evaluate_seq, train_seq_epoch  # noqa: E402
from snap2recipe.metrics import corpus_bleu  # noqa: E402
from snap2recipe.models import AVAILABLE_MODELS, DECODERS, RecipeModel, save_recipe_model  # noqa: E402
from snap2recipe.retrieval import RecipeRetriever  # noqa: E402
from snap2recipe.utils import EarlyStopping, count_parameters, get_device, save_json, set_seed  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--prepared-dir", default="data/recipes")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--decoder", choices=DECODERS, default="transformer")
    p.add_argument("--model", choices=AVAILABLE_MODELS, default="resnet50", help="ignored with --init-from")
    p.add_argument("--init-from", default=None, help="stage 1 classifier checkpoint")
    p.add_argument("--word2vec", default=None, help="embeddings.pt from train_word2vec.py --corpus ingredients")
    p.add_argument("--finetune-backbone", action="store_true", help="default: CNN frozen (faster, less overfitting)")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--num-layers", type=int, default=3, help="transformer only")
    p.add_argument("--nhead", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--max-len", type=int, default=150, help="max instruction tokens")
    p.add_argument("--min-word-count", type=int, default=5)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--patience", type=int, default=4)
    p.add_argument("--bleu-samples", type=int, default=500, help="test recipes generated for BLEU")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--run-name", default=None)
    p.add_argument("--out-dir", default="checkpoints")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


@torch.no_grad()
def generate_for_eval(model, dataset, tokenizer, device, n, batch_size=32):
    """Generate recipes for the first n examples and return the real and generated words."""
    model.eval()
    subset = torch.utils.data.Subset(dataset, range(min(n, len(dataset))))
    loader = DataLoader(subset, batch_size=batch_size, collate_fn=collate_recipes)
    refs, hyps = [], []
    for images, ingredients, tokens in loader:
        ids, _ = model.generate(images.to(device), ingredients.to(device))
        for ref, hyp in zip(tokens.tolist(), ids.tolist()):
            refs.append(tokenize_text(tokenizer.decode(ref)))
            hyps.append(tokenize_text(tokenizer.decode(hyp)))
    return refs, hyps


def main():
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    out_dir = Path(args.out_dir) / (args.run_name or f"recipe_{args.decoder}")
    out_dir.mkdir(parents=True, exist_ok=True)

    records, vocab, images_dir = load_prepared(args.prepared_dir)
    split = {s: [r for r in records if r["split"] == s] for s in ("train", "val", "test")}
    tokenizer = Tokenizer.build([r["instructions"] for r in split["train"]], args.min_word_count)
    # no augmentation (the CNN is frozen)
    tf = get_transforms(False, args.image_size)
    datasets = {s: RecipeTextDataset(split[s], vocab, tokenizer, images_dir, tf, args.max_len) for s in split}
    pin = torch.cuda.is_available()
    loaders = {s: DataLoader(datasets[s], batch_size=args.batch_size, shuffle=(s == "train"),
                             num_workers=args.num_workers, pin_memory=pin, collate_fn=collate_recipes)
               for s in ("train", "val")}
    print(f"device: {device} | words: {len(tokenizer)} | ingredients: {len(vocab)} | "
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

    config = {"model_name": model_name, "num_ingredients": len(vocab), "vocab_size": len(tokenizer),
              "decoder": args.decoder, "d_model": args.d_model, "num_layers": args.num_layers,
              "nhead": args.nhead, "dropout": args.dropout, "max_len": args.max_len,
              "w2v_dim": None if vectors is None else vectors.size(1)}
    model = RecipeModel(pretrained=not args.init_from and model_name != "simplecnn", ingredient_vectors=vectors,
                        **{k: v for k, v in config.items() if k != "w2v_dim"})
    if args.init_from:
        model.load_backbone_from(args.init_from)
    model.freeze_backbone(not args.finetune_backbone)
    model.to(device)
    print(f"decoder: {args.decoder} | backbone: {model_name} ({'fine-tuned' if args.finetune_backbone else 'frozen'})"
          f" | trainable params: {count_parameters(model):,}")

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=args.amp and device.type == "cuda")
    early_stopping = EarlyStopping(patience=args.patience, mode="min")

    history = []
    for epoch in range(1, args.epochs + 1):
        train_m = train_seq_epoch(model, loaders["train"], optimizer, device, scaler, args.label_smoothing)
        scheduler.step()
        val_m = evaluate_seq(model, loaders["val"], device)
        row = {"epoch": epoch, "train_loss": train_m["loss"], "val_loss": val_m["loss"],
               "val_perplexity": val_m["perplexity"]}
        history.append(row)
        print(f"epoch {epoch:3d}/{args.epochs} | train loss {row['train_loss']:.3f} | val loss {row['val_loss']:.3f} "
              f"ppl {row['val_perplexity']:.1f}")

        if early_stopping.step(val_m["loss"]):
            save_recipe_model(model, out_dir / "recipe.pt", tokenizer.itos[4:], vocab, config,
                              {"epoch": epoch, "val_perplexity": val_m["perplexity"], "args": vars(args)})
        save_json(history, out_dir / "history.json")
        if early_stopping.should_stop:
            print(f"early stopping at epoch {epoch}")
            break

    # test: perplexity and BLEU
    ckpt = torch.load(out_dir / "recipe.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    test_loader = DataLoader(datasets["test"], batch_size=args.batch_size, num_workers=args.num_workers,
                             collate_fn=collate_recipes)
    test_m = evaluate_seq(model, test_loader, device)
    refs, hyps = generate_for_eval(model, datasets["test"], tokenizer, device, args.bleu_samples)
    bleu = corpus_bleu(refs, hyps)
    print(f"test (best epoch {ckpt['epoch']}): perplexity {test_m['perplexity']:.1f} | "
          + " ".join(f"{k} {v * 100:.2f}" for k, v in bleu.items()))

    samples = [{"title": r["title"], "ingredients": r["ingredients"],
                "generated": " ".join(h), "real": " ".join(ref)}
               for r, ref, h in zip(split["test"][:20], refs[:20], hyps[:20])]
    save_json(samples, out_dir / "samples.json")
    save_json({"run": out_dir.name, "decoder": args.decoder, "best_epoch": ckpt["epoch"],
               "test_perplexity": test_m["perplexity"], **{f"test_{k}": v for k, v in bleu.items()},
               "args": vars(args)}, out_dir / "results.json")
    RecipeRetriever.save(records, out_dir / "recipes_index.json.gz")
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
