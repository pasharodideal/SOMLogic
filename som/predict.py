"""Typed, calibrated predictions from a trained System One Model.

  python -m som.predict --run runs/som-base --text "Everyone I know uses it, so it must be safe."

Decision order (design doc 5.5): request filter -> argument? -> fallacy? ->
family and type. A decision below --threshold is returned as "abstain",
so the next stage (decision tree / LLM fallback) can take over.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .backbone import ensure_option_embedding, load_encoder, load_tokenizer
from .model import Encoder, OptionScorer, gather_logits, probabilities
from .request_filter import is_plain_request
from .tasks import TASKS


class SOM:
    def __init__(self, run_dir, device=None):
        run = Path(run_dir)
        self.meta = json.loads((run / "som_meta.json").read_text())
        cfg = json.loads((run / "config.json").read_text())
        self.tok = load_tokenizer(run / "spm.model")
        encoder, _, _ = load_encoder(config=cfg)
        ensure_option_embedding(encoder, self.tok, init=False)
        from .train import pick_device
        self.device = pick_device(device or "auto")
        self.model = OptionScorer(encoder, cfg["hidden_size"])
        self.model.load_state_dict(torch.load(run / "model.pt", map_location="cpu", weights_only=True))
        self.model.to(self.device).eval()
        self.enc = Encoder(self.tok, max_len=self.meta["max_len"])
        self.temps = self.meta["temperatures"]

    @torch.no_grad()
    def ask(self, task, text, context=None, options=None):
        """Score `options` (default: all options of the task) -> {option: probability}."""
        options = options or list(TASKS[task]["options"])
        e = dict(task=task, text=text, context=context, options=options, targets=[0] * len(options))
        b, rows, cols = self.enc.batch([e], device=self.device)
        lg = gather_logits(self.model(**b).float().cpu(), [e], rows, cols)[0]
        p = probabilities(lg, task, self.temps.get(task, 1.0))
        return dict(sorted(zip(options, p.tolist()), key=lambda kv: -kv[1]))

    def analyse(self, text, context=None, threshold=0.95, type_threshold=0.5):
        out = dict(text=text)
        if is_plain_request(text):
            out.update(decision="no argument", by="request_filter")
            return out
        arg = self.ask("argument", text, context)
        out["argument"] = arg
        if max(arg.values()) < threshold:
            out.update(decision="abstain", stage="argument")
            return out
        if arg["argument"] < arg["no argument"]:
            out["decision"] = "no argument"
            return out
        fal = self.ask("fallacy", text, context)
        out["fallacy"] = fal
        if max(fal.values()) < threshold:
            out.update(decision="abstain", stage="fallacy")
        elif fal["fallacy"] < fal["no fallacy"]:
            out["decision"] = "argument, no fallacy"
            return out
        else:
            out["decision"] = "argument with fallacy"
        out["family"] = self.ask("family", text, context)
        types = self.ask("fallacy_type", text, context)
        out["fallacy_type"] = {k: v for k, v in types.items() if v >= type_threshold} or dict(list(types.items())[:3])
        out["scheme"] = self.ask("scheme", text, context)
        return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--context")
    ap.add_argument("--threshold", type=float, default=0.95, help="below this, abstain (doc 5.5.1: 95%%, provisional)")
    a = ap.parse_args(argv)
    print(json.dumps(SOM(a.run).analyse(a.text, a.context, a.threshold), indent=1))


if __name__ == "__main__":
    main()
