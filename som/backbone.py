"""DeBERTa encoder and tokenizer from Microsoft's DeBERTa repository
(vendored, MIT, in third_party/DeBERTa), with two fixes applied here
rather than in the vendored code:

1. `DeBERTa(pre_trained=...)` crashes on current PyTorch
   (`_load_from_state_dict` is given local_metadata=None) and, even when it
   runs, loads only the top-level module's own parameters, not the layers'.
   `load_encoder` builds the model without `pre_trained` and loads the
   weights with `load_state_dict`, then reports missing / unexpected keys.
2. Hugging Face `config.json` files may store `pos_att_type` and
   `norm_rel_ebd` as lists; the repo calls `.lower()` on them. They are
   normalised to the repo's "a|b" string form.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1] / "third_party" / "DeBERTa"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from DeBERTa.deberta import DeBERTa  # noqa: E402
from DeBERTa.deberta.cache_utils import download_asset, pretrained_models  # noqa: E402
from DeBERTa.deberta.config import ModelConfig  # noqa: E402
from DeBERTa.deberta.spm_tokenizer import SPMTokenizer  # noqa: E402

OPTION_TOKEN = "[OPT]"


def normalise_config(d: dict) -> dict:
    d = dict(d)
    for k in ("pos_att_type", "norm_rel_ebd"):
        if isinstance(d.get(k), (list, tuple)):
            d[k] = "|".join(d[k])
    return d


def fetch_pretrained(name: str, cache_dir: str | None = None) -> Path:
    """Download weights, config and spm.model of a repo-registered model
    (e.g. 'deberta-v3-base') from huggingface.co. Needs network access."""
    p = pretrained_models[name.lower()]
    cache = Path(cache_dir or Path.home() / ".cache" / "somlogic" / p.name)
    cache.mkdir(parents=True, exist_ok=True)
    for url, out in ((p.model_url, "pytorch_model.bin"), (p.config_url, "config.json"),
                     (p.vocab_url, os.path.basename(p.vocab_url))):
        download_asset(url, out, cache_dir=str(cache))
    return cache


def load_tokenizer(spm_path: str | Path) -> SPMTokenizer:
    tok = SPMTokenizer(str(spm_path), special_tokens=[OPTION_TOKEN])
    return tok


def load_encoder(model_dir: str | Path | None = None, config: dict | None = None,
                 strict: bool = True) -> tuple[DeBERTa, dict, dict]:
    """Return (encoder, config_dict, load_report).

    model_dir: folder with pytorch_model.bin and config.json (or
    model_config.json). If None, an untrained encoder is built from `config`.
    """
    report = dict(missing=[], unexpected=[])
    state = None
    if model_dir is not None:
        model_dir = Path(model_dir)
        cfg_file = next(f for f in (model_dir / "config.json", model_dir / "model_config.json") if f.exists())
        config = json.loads(cfg_file.read_text())
        state = torch.load(model_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
    config = normalise_config(config)
    enc = DeBERTa(ModelConfig.from_dict(config))  # no pre_trained: see fix 1
    if state is not None:
        prefix = next((k[: k.index("embeddings.")] for k in state if "embeddings." in k), "")
        own = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        res = enc.load_state_dict(own, strict=False)
        report = dict(missing=list(res.missing_keys), unexpected=list(res.unexpected_keys))
        if strict and report["missing"]:
            raise RuntimeError(f"encoder weights missing from checkpoint: {report['missing'][:10]}")
    return enc, config, report


def ensure_option_embedding(enc: DeBERTa, tok: SPMTokenizer, init: bool = True) -> int:
    """Make sure the [OPT] marker has an embedding row. With init=True (new
    training run only) the row is copied from [MASK], so it starts as a
    neutral 'slot' token. Returns its id."""
    opt_id = tok.vocab[OPTION_TOKEN]
    emb = enc.embeddings.word_embeddings
    if opt_id >= emb.num_embeddings:
        new = torch.nn.Embedding(opt_id + 1, emb.embedding_dim, padding_idx=emb.padding_idx)
        new.weight.data[: emb.num_embeddings] = emb.weight.data
        enc.embeddings.word_embeddings = new
        emb = new
        enc.config.vocab_size = opt_id + 1
    if init:
        with torch.no_grad():
            emb.weight[opt_id] = emb.weight[tok.vocab["[MASK]"]]
    return opt_id
