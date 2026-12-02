"""Word2vec (skip-gram with negative sampling) in PyTorch.

Used to learn one vector per ingredient: ingredients of the same recipe are neighbours.
"""
import random
import re
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F


class SkipGramNS(nn.Module):
    def __init__(self, vocab_size, dim=100):
        super().__init__()
        self.in_embed = nn.Embedding(vocab_size, dim)   # word vectors (kept)
        self.out_embed = nn.Embedding(vocab_size, dim)  # context vectors
        nn.init.uniform_(self.in_embed.weight, -0.5 / dim, 0.5 / dim)
        nn.init.zeros_(self.out_embed.weight)

    def forward(self, center, context, negatives):
        """Skip-gram loss with negative samples."""
        v = self.in_embed(center)                       # (B, D)
        u_pos = self.out_embed(context)                 # (B, D)
        u_neg = self.out_embed(negatives)               # (B, K, D)
        pos = F.logsigmoid((v * u_pos).sum(-1))
        neg = F.logsigmoid(-torch.bmm(u_neg, v.unsqueeze(-1)).squeeze(-1)).sum(-1)
        return -(pos + neg).mean()

    @property
    def vectors(self):
        return self.in_embed.weight.detach()


def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())


def build_word_vocab(sentences, min_count=5):
    counts = Counter(w for s in sentences for w in s)
    words = [w for w, c in counts.most_common() if c >= min_count]
    return words, torch.tensor([counts[w] for w in words], dtype=torch.float)


def make_pairs(sentences, word2idx, window=None, counts=None, subsample=1e-4, max_pairs=None, seed=0):
    """Make (center, context) pairs. window=None: all words of the sentence are context."""
    rng = random.Random(seed)
    keep_prob = None
    if counts is not None and subsample:
        freq = counts / counts.sum()
        keep_prob = torch.clamp((subsample / freq).sqrt(), max=1.0).tolist()

    pairs = []
    for sent in sentences:
        ids = [word2idx[w] for w in sent if w in word2idx]
        if keep_prob is not None:
            ids = [i for i in ids if rng.random() < keep_prob[i]]
        for pos, center in enumerate(ids):
            if window is None:
                lo, hi = 0, len(ids)
            else:
                w = rng.randint(1, window)  # random window size
                lo, hi = max(0, pos - w), min(len(ids), pos + w + 1)
            pairs.extend((center, ids[j]) for j in range(lo, hi) if j != pos)
    if max_pairs and len(pairs) > max_pairs:
        pairs = rng.sample(pairs, max_pairs)
    return torch.tensor(pairs, dtype=torch.int32)


def nearest(vectors, words, query, k=8):
    """Most similar words (cosine)."""
    idx = words.index(query)
    sims = F.normalize(vectors, dim=1) @ F.normalize(vectors[idx], dim=0)
    sims[idx] = -1
    top = sims.topk(min(k, len(words) - 1))
    return [(words[i], round(s, 3)) for s, i in zip(top.values.tolist(), top.indices.tolist())]
