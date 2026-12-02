"""Tokenizer for the recipe text (stage 3)."""
import re
from collections import Counter

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
_TOKEN = re.compile(r"[a-z]+(?:'[a-z]+)?|\d+(?:[./]\d+)?|°|[.,;:!?()%-]")


def tokenize_text(text):
    """'Preheat oven to 350°F.' -> ['preheat', 'oven', 'to', '350', '°', 'f', '.']"""
    return _TOKEN.findall(text.lower())


class Tokenizer:
    def __init__(self, words):
        self.itos = [PAD, BOS, EOS, UNK] + [w for w in words if w not in (PAD, BOS, EOS, UNK)]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @classmethod
    def build(cls, texts, min_count=5, max_size=10000):
        counts = Counter(t for text in texts for t in tokenize_text(text))
        return cls([w for w, c in counts.most_common(max_size) if c >= min_count])

    @property
    def pad_id(self):
        return 0

    @property
    def bos_id(self):
        return 1

    @property
    def eos_id(self):
        return 2

    def __len__(self):
        return len(self.itos)

    def encode(self, text, max_len=None):
        """Text -> <bos> word ids <eos>."""
        ids = [self.stoi.get(t, 3) for t in tokenize_text(text)]
        if max_len:
            ids = ids[:max_len - 2]
        return [self.bos_id] + ids + [self.eos_id]

    def decode(self, ids):
        words = []
        for i in ids:
            if i == self.eos_id:
                break
            if i in (self.pad_id, self.bos_id):
                continue
            words.append(self.itos[i])
        return detokenize(words)


def detokenize(words):
    """Join the words back into normal text."""
    out, glue, capitalize = [], True, True
    for w in words:
        if w in ".,;:!?)%" or w in ("°", "-"):
            out.append(w)
            glue = w in ("°", "-")
        elif glue and out and out[-1] == "°" and w in ("f", "c"):
            out.append(w.upper())
            glue = False
            continue
        else:
            word = w.capitalize() if capitalize else w
            out.append(word if glue or not out else " " + word)
            glue = w == "("
        if w in ".!?":
            capitalize = True
        elif w not in ("(", '"'):
            capitalize = False
    return "".join(out).strip()
