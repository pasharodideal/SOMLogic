"""Option-scoring System One Model on the DeBERTa encoder.

Input, one sequence per (task, text):
  [CLS] question [SEP] text [SEP] context [SEP] [OPT] name: description [OPT] ... [SEP]
Every option's [OPT] state is scored by a small head, so all options are
scored in one forward pass. Single-choice tasks use a softmax over the
options, multi-label tasks a sigmoid per option.
"""
from __future__ import annotations

import random

import torch
from torch import nn

from .backbone import OPTION_TOKEN
from .tasks import TASKS


class OptionScorer(nn.Module):
    def __init__(self, encoder, hidden_size: int, dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(3 * hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, input_ids, attention_mask, opt_pos, opt_mask):
        h = self.encoder(input_ids, attention_mask=attention_mask)["hidden_states"][-1]
        cls = h[:, 0:1, :].expand(-1, opt_pos.size(1), -1)
        idx = opt_pos.clamp(min=0).unsqueeze(-1).expand(-1, -1, h.size(-1))
        opt = torch.gather(h, 1, idx)
        logits = self.head(torch.cat([opt, cls, opt * cls], -1)).squeeze(-1).float()
        return logits.masked_fill(~opt_mask, -1e4)


class Encoder:
    """Tokenise examples for OptionScorer, with caching and truncation that
    never cuts options: context is cut first, then the text."""

    def __init__(self, tokenizer, max_len: int = 512, max_context_frac: float = 0.3):
        self.tok, self.max_len, self.max_context_frac = tokenizer, max_len, max_context_frac
        v = tokenizer.vocab
        self.cls, self.sep, self.pad, self.opt = v["[CLS]"], v["[SEP]"], v["[PAD]"], v[OPTION_TOKEN]
        self._cache = {}

    def ids(self, s):
        if s not in self._cache:
            self._cache[s] = self.tok.convert_tokens_to_ids(self.tok.tokenize(s))
        return self._cache[s]

    def option_ids(self, task, name):
        return self.ids(f"{name}: {TASKS[task]['options'][name]}")

    def encode(self, e, order=None):
        """Return (ids, option_positions) or several such pairs if the options
        do not fit in one sequence (multi-label tasks only)."""
        order = order if order is not None else list(range(len(e["options"])))
        q = self.ids(TASKS[e["task"]]["question"])
        opt_chunks, cur, cur_len = [], [], 0
        budget = self.max_len - len(q) - 6 - 32  # keep >= 32 tokens of text
        for i in order:
            o = self.option_ids(e["task"], e["options"][i])
            if cur and cur_len + len(o) + 1 > budget:
                if TASKS[e["task"]]["kind"] == "single":
                    raise ValueError(f"options of single-choice task {e['task']} do not fit in max_len")
                opt_chunks.append(cur)
                cur, cur_len = [], 0
            cur.append((i, o))
            cur_len += len(o) + 1
        opt_chunks.append(cur)
        text = self.ids(e["text"])
        ctx = self.ids(e["context"]) if e.get("context") else []
        out = []
        for chunk in opt_chunks:
            opt_len = sum(len(o) + 1 for _, o in chunk)
            room = self.max_len - len(q) - opt_len - 4 - (1 if ctx else 0)
            c = ctx[: min(len(ctx), int(room * self.max_context_frac))] if ctx else []
            t = text[: max(0, room - len(c))]
            ids = [self.cls] + q + [self.sep] + t + [self.sep] + (c + [self.sep] if c else [])
            pos = {}
            for i, o in chunk:
                pos[i] = len(ids)
                ids += [self.opt] + o
            ids.append(self.sep)
            out.append((ids[: self.max_len], pos))
        return out

    def batch(self, examples, shuffle_options=False, rng=None, device="cpu"):
        """Collate. Returns tensors plus `rows`: (example index, {option index: column})."""
        rng = rng or random
        seqs, rows = [], []
        for ei, e in enumerate(examples):
            order = list(range(len(e["options"])))
            if shuffle_options:
                rng.shuffle(order)
            for ids, pos in self.encode(e, order):
                seqs.append((ids, pos))
                rows.append(ei)
        L = max(len(s) for s, _ in seqs)
        K = max(len(p) for _, p in seqs)
        input_ids = torch.full((len(seqs), L), self.pad, dtype=torch.long)
        attn = torch.zeros((len(seqs), L), dtype=torch.long)
        opt_pos = torch.full((len(seqs), K), -1, dtype=torch.long)
        col = []
        for b, (ids, pos) in enumerate(seqs):
            input_ids[b, : len(ids)] = torch.tensor(ids)
            attn[b, : len(ids)] = 1
            cmap = {}
            for k, (oi, p) in enumerate(sorted(pos.items(), key=lambda kv: kv[1])):
                opt_pos[b, k] = p
                cmap[oi] = k
            col.append(cmap)
        return dict(input_ids=input_ids.to(device), attention_mask=attn.to(device),
                    opt_pos=opt_pos.to(device), opt_mask=(opt_pos >= 0).to(device)), rows, col


def gather_logits(logits, examples, rows, cols):
    """Per example, logits in canonical option order (list of 1-D tensors)."""
    out = [[None] * len(e["options"]) for e in examples]
    for b, ei in enumerate(rows):
        for oi, k in cols[b].items():
            out[ei][oi] = logits[b, k]
    return [torch.stack(v) for v in out]


def loss_fn(per_example_logits, examples, temperature=None):
    losses = []
    for lg, e in zip(per_example_logits, examples):
        t = torch.tensor(e["targets"], dtype=torch.float, device=lg.device)
        if temperature is not None:
            lg = lg / temperature[e["task"]]
        if TASKS[e["task"]]["kind"] == "single":
            losses.append(nn.functional.cross_entropy(lg.unsqueeze(0), t.argmax().unsqueeze(0)))
        else:
            losses.append(nn.functional.binary_cross_entropy_with_logits(lg, t))
    return torch.stack(losses).mean()


def probabilities(lg, task, temperature=1.0):
    lg = lg / temperature
    return torch.softmax(lg, -1) if TASKS[task]["kind"] == "single" else torch.sigmoid(lg)
