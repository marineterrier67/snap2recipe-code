"""Stage 3: generate the recipe from the photo and the ingredients.

Encoder: 49 image regions (CNN) + ingredient embeddings.
Decoders: LSTM, LSTM with attention, Transformer.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .classifier import build_backbone

DECODERS = ["lstm", "lstm_attn", "transformer"]


class _RecordingMHA(nn.MultiheadAttention):
    """Attention layer that saves its weights (for the attention map)."""
    record = False

    def forward(self, query, key, value, **kwargs):
        if not self.record:
            return super().forward(query, key, value, **kwargs)
        kwargs.update(need_weights=True, average_attn_weights=True)
        out, weights = super().forward(query, key, value, **kwargs)
        self.last_weights = weights
        return out, weights


class BahdanauAttention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.w_mem = nn.Linear(d, d)
        self.w_h = nn.Linear(d, d)
        self.v = nn.Linear(d, 1)

    def forward(self, memory, mem_keys, h, mem_pad):
        """Attention over the memory -> context vector and weights."""
        scores = self.v(torch.tanh(mem_keys + self.w_h(h).unsqueeze(1))).squeeze(-1)
        scores = scores.masked_fill(mem_pad, float("-inf"))
        weights = scores.softmax(-1)
        return torch.bmm(weights.unsqueeze(1), memory).squeeze(1), weights


class RecipeModel(nn.Module):
    def __init__(self, model_name, num_ingredients, vocab_size, decoder="transformer", d_model=256,
                 num_layers=2, nhead=4, dropout=0.3, max_len=150, pretrained=True, ingredient_vectors=None):
        super().__init__()
        if decoder not in DECODERS:
            raise ValueError(f"decoder must be one of {DECODERS}")
        self.model_name, self.decoder_type, self.max_len = model_name, decoder, max_len
        d = d_model

        # ---- encoder
        self.backbone, feat_dim = build_backbone(model_name, pretrained)
        self.img_proj = nn.Sequential(nn.Linear(feat_dim, d), nn.ReLU(), nn.Dropout(dropout))
        if ingredient_vectors is not None:
            vectors = torch.cat([torch.zeros(1, ingredient_vectors.size(1)), ingredient_vectors.float()])
            self.ingr_emb = nn.Embedding.from_pretrained(vectors, freeze=False, padding_idx=0)
            self.ingr_proj = nn.Linear(vectors.size(1), d)
        else:
            self.ingr_emb = nn.Embedding(num_ingredients + 1, d, padding_idx=0)
            self.ingr_proj = nn.Identity()

        # ---- decoder
        self.word_emb = nn.Embedding(vocab_size, d, padding_idx=0)
        self.dropout = nn.Dropout(dropout)
        if decoder == "transformer":
            self.pos_emb = nn.Embedding(max_len, d)
            layer = nn.TransformerDecoderLayer(d, nhead, dim_feedforward=4 * d, dropout=dropout, batch_first=True)
            self.transformer = nn.TransformerDecoder(layer, num_layers)
            for lyr in self.transformer.layers:
                lyr.multihead_attn.__class__ = _RecordingMHA
        else:
            self.init_h = nn.Linear(d, d)
            self.init_c = nn.Linear(d, d)
            in_dim = 2 * d if decoder == "lstm_attn" else d
            self.lstm = nn.LSTM(in_dim, d, batch_first=True)
            if decoder == "lstm_attn":
                self.attention = BahdanauAttention(d)
        self.out = nn.Linear(d, vocab_size)
        self.out.weight = self.word_emb.weight  # share the input and output word embeddings

    # ------------------------------------------------------------------ encoder
    def freeze_backbone(self, freeze=True):
        self.backbone_frozen = freeze
        for p in self.backbone.parameters():
            p.requires_grad = not freeze
        self.train(self.training)

    def train(self, mode=True):
        super().train(mode)
        if getattr(self, "backbone_frozen", False):
            self.backbone.eval()  # keep the stage 1 BatchNorm statistics
        return self

    def load_backbone_from(self, classifier_ckpt_path):
        ckpt = torch.load(classifier_ckpt_path, map_location="cpu", weights_only=False)
        if ckpt["model_name"] != self.model_name:
            raise ValueError(f"checkpoint is {ckpt['model_name']}, model is {self.model_name}")
        self.backbone.load_state_dict(
            {k[len("backbone."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("backbone.")})

    def encode(self, images, ingredients, features=None):
        """Photo + ingredients -> memory, padding mask, number of image regions."""
        if features is None:
            with torch.set_grad_enabled(torch.is_grad_enabled() and not getattr(self, "backbone_frozen", False)):
                features = self.backbone(images)
        regions = features.flatten(2).transpose(1, 2)                      # (B, R, C)
        regions = self.img_proj(regions)
        ingr = self.ingr_proj(self.ingr_emb(ingredients))                   # (B, K, d)
        memory = torch.cat([regions, ingr], dim=1)
        pad = torch.cat([torch.zeros(regions.shape[:2], dtype=torch.bool, device=regions.device),
                         ingredients == 0], dim=1)
        return memory, pad, regions.size(1)

    # ------------------------------------------------------------------ decoder
    def init_state(self, memory, pad):
        state = {"memory": memory, "pad": pad}
        if self.decoder_type != "transformer":
            keep = (~pad).unsqueeze(-1).float()
            mean = (memory * keep).sum(1) / keep.sum(1).clamp(min=1)
            h, c = torch.tanh(self.init_h(mean)), torch.tanh(self.init_c(mean))
            state["hc"] = (h.unsqueeze(0), c.unsqueeze(0))
            if self.decoder_type == "lstm_attn":
                state["keys"] = self.attention.w_mem(memory)
        return state

    def _lstm_attn_step(self, emb, state):
        """One LSTM step with attention."""
        h, c = state["hc"]
        context, weights = self.attention(state["memory"], state["keys"], h[0], state["pad"])
        out, state["hc"] = self.lstm(torch.cat([emb, context], -1).unsqueeze(1), (h, c))
        return out.squeeze(1), weights

    def _transformer(self, tokens, state):
        T = tokens.size(1)
        x = self.word_emb(tokens) + self.pos_emb(torch.arange(T, device=tokens.device))
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tokens.device), diagonal=1)
        return self.transformer(self.dropout(x), state["memory"], tgt_mask=causal, tgt_is_causal=True,
                                tgt_key_padding_mask=tokens == 0, memory_key_padding_mask=state["pad"])

    def forward(self, images, ingredients, tokens_in):
        """Training with teacher forcing: returns the scores of the next words."""
        memory, pad, _ = self.encode(images, ingredients)
        state = self.init_state(memory, pad)
        if self.decoder_type == "transformer":
            hidden = self._transformer(tokens_in, state)
        elif self.decoder_type == "lstm":
            hidden, _ = self.lstm(self.dropout(self.word_emb(tokens_in)), state["hc"])
        else:
            emb = self.dropout(self.word_emb(tokens_in))
            hidden = torch.stack([self._lstm_attn_step(emb[:, t], state)[0] for t in range(emb.size(1))], 1)
        return self.out(self.dropout(hidden))

    @torch.no_grad()
    def generate(self, images, ingredients, bos_id=1, eos_id=2, max_len=None, no_repeat_ngram=3,
                 temperature=0.0, features=None):
        """Generate a recipe (greedy or sampling), without repeating 3-word groups."""
        max_len = max_len or self.max_len
        memory, pad, n_regions = self.encode(images, ingredients, features)
        state = self.init_state(memory, pad)
        B, device = memory.size(0), memory.device
        tokens = torch.full((B, 1), bos_id, dtype=torch.long, device=device)
        done = torch.zeros(B, dtype=torch.bool, device=device)
        attn = []
        if self.decoder_type == "transformer":
            for lyr in self.transformer.layers:
                lyr.multihead_attn.record = True

        for _ in range(max_len - 1):
            if self.decoder_type == "transformer":
                hidden = self._transformer(tokens, state)[:, -1]
                attn.append(self.transformer.layers[-1].multihead_attn.last_weights[:, -1, :n_regions])
            elif self.decoder_type == "lstm":
                out, state["hc"] = self.lstm(self.word_emb(tokens[:, -1:]), state["hc"])
                hidden = out[:, -1]
            else:
                hidden, weights = self._lstm_attn_step(self.word_emb(tokens[:, -1]), state)
                attn.append(weights[:, :n_regions])

            logits = self.out(hidden)
            logits[:, 0] = float("-inf")  # never predict <pad>
            if no_repeat_ngram:
                _block_repeated_ngrams(logits, tokens, no_repeat_ngram)
            if temperature > 0:
                nxt = torch.multinomial((logits / temperature).softmax(-1), 1).squeeze(1)
            else:
                nxt = logits.argmax(-1)
            nxt = nxt.masked_fill(done, 0)
            tokens = torch.cat([tokens, nxt.unsqueeze(1)], 1)
            done |= nxt == eos_id
            if done.all():
                break

        if self.decoder_type == "transformer":
            for lyr in self.transformer.layers:
                lyr.multihead_attn.record = False
        attn = torch.stack(attn, 1) if attn else None
        if attn is not None:
            attn = attn / attn.sum(-1, keepdim=True).clamp(min=1e-8)  # weights sum to 1
        return tokens[:, 1:], attn


def _block_repeated_ngrams(logits, tokens, n):
    """Block words that would repeat a group of n words."""
    if tokens.size(1) < n:
        return
    prev = tokens.tolist()
    for b, seq in enumerate(prev):
        prefix = tuple(seq[-(n - 1):])
        banned = [seq[i + n - 1] for i in range(len(seq) - n + 1) if tuple(seq[i:i + n - 1]) == prefix]
        if banned:
            logits[b, banned] = float("-inf")


def save_recipe_model(model, path, tokenizer_words, ingredient_vocab, config, extra=None):
    torch.save({"task": "recipe", "config": config, "tokenizer": tokenizer_words,
                "ingredient_vocab": ingredient_vocab, "state_dict": model.state_dict(), **(extra or {})}, path)


def load_recipe_model(path, map_location="cpu"):
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    cfg = dict(ckpt["config"])
    vectors = None
    if cfg.pop("w2v_dim", None):
        vectors = torch.zeros(len(ckpt["ingredient_vocab"]), ckpt["state_dict"]["ingr_emb.weight"].size(1))
    model = RecipeModel(pretrained=False, ingredient_vectors=vectors, **cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
