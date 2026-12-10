"""Train the option-scoring System One Model.

Apple Silicon Mac (MPS, real weights; start small):
  python -m som.train --clean OUT/clean.jsonl --pretrained deberta-v3-xsmall --batch-size 8 --grad-accum 4 --max-len 384 --out runs/som-xsmall

Colab / Kaggle (GPU, real weights):
  python -m som.train --clean OUT/clean.jsonl --pretrained deberta-v3-base --out runs/som-base

CPU check without downloads (tiny untrained encoder, tokenizer trained on the data):
  python -m som.train --clean OUT/clean.jsonl --tiny --max-steps 60 --out runs/tiny
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import shutil
import time
from collections import defaultdict
from pathlib import Path

import torch

from . import data as D
from .backbone import ensure_option_embedding, fetch_pretrained, load_encoder, load_tokenizer
from .metrics import order_consistency, task_metrics
from .model import Encoder, OptionScorer, gather_logits, loss_fn, probabilities
from .tasks import TASKS

TINY_CONFIG = dict(
    hidden_size=64, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128,
    max_position_embeddings=512, relative_attention=True, position_buckets=64,
    pos_att_type="p2c|c2p", norm_rel_ebd="layer_norm", share_att_key=True, hidden_act="gelu",
    hidden_dropout_prob=0.1, attention_probs_dropout_prob=0.1, type_vocab_size=0,
    layer_norm_eps=1e-7, initializer_range=0.02, max_relative_positions=-1,
    position_biased_input=False, padding_idx=0,
)


def train_tiny_spm(examples, out_dir: Path, vocab_size=2000) -> Path:
    import sentencepiece as spm
    out_dir.mkdir(parents=True, exist_ok=True)
    txt = out_dir / "spm_train.txt"
    seen = set()
    with open(txt, "w", encoding="utf-8") as f:
        for e in examples:
            for s in (e["text"], e.get("context") or ""):
                if s and s not in seen:
                    seen.add(s)
                    f.write(s.replace("\n", " ") + "\n")
        for t in TASKS.values():  # questions and options must tokenise well too
            f.write(t["question"] + "\n")
            for n, d in t["options"].items():
                f.write(f"{n}: {d}\n")
    spm.SentencePieceTrainer.train(input=str(txt), model_prefix=str(out_dir / "spm"), vocab_size=vocab_size,
                                   character_coverage=1.0, model_type="unigram", bos_id=-1, eos_id=-1,
                                   unk_id=0, pad_id=-1, minloglevel=2)
    return out_dir / "spm.model"


def pick_device(name="auto"):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"  # Apple Silicon GPU
    return "cpu"


def autocast(device, amp):
    """Mixed precision only when asked for; a plain context otherwise, so
    devices without autocast support (older PyTorch on MPS) still work."""
    if amp is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.split(":")[0], dtype=amp)


def sync(device):
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def weights_for(examples, power=0.5):
    """Sampling weights: each task's share grows as n**power, so big tasks
    don't drown small ones; within a task, sources are balanced the same way."""
    nt = defaultdict(int)
    nts = defaultdict(int)
    for e in examples:
        nt[e["task"]] += 1
        nts[(e["task"], e["source"])] += 1
    n_src = defaultdict(set)
    for t, s in nts:
        n_src[t].add(s)
    w = []
    for e in examples:
        task_share = nt[e["task"]] ** power
        src_share = nts[(e["task"], e["source"])] ** power / sum(nts[(e["task"], s)] ** power for s in n_src[e["task"]])
        w.append(task_share * src_share / nts[(e["task"], e["source"])])
    return w


@torch.no_grad()
def predict_logits(model, enc, examples, bs, device, shuffle=False, seed=0, amp=None):
    model.eval()
    rng = random.Random(seed)
    out = []
    t0 = time.perf_counter()
    for i in range(0, len(examples), bs):
        chunk = examples[i:i + bs]
        b, rows, cols = enc.batch(chunk, shuffle_options=shuffle, rng=rng, device=device)
        with autocast(device, amp):
            lg = model(**b)
        out.extend(gather_logits(lg.float().cpu(), chunk, rows, cols))
    sync(device)
    ms = 1000 * (time.perf_counter() - t0) / max(1, len(examples))
    return out, ms


def fit_temperatures(logits, examples):
    by_task = defaultdict(list)
    for lg, e in zip(logits, examples):
        by_task[e["task"]].append((lg, e))
    temps = {}
    for task, items in by_task.items():
        log_t = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

        def closure():
            opt.zero_grad()
            loss = loss_fn([lg for lg, _ in items], [e for _, e in items], {task: log_t.exp()})
            loss.backward()
            return loss
        opt.step(closure)
        temps[task] = float(log_t.detach().exp().clamp(0.05, 20))
    return temps


def evaluate(examples, logits, temps, logits_shuffled=None):
    res = {}
    groups = defaultdict(list)
    for i, e in enumerate(examples):
        groups[(e["task"], "all")].append(i)
        groups[(e["task"], e["source"])].append(i)
    for (task, src), idx in sorted(groups.items()):
        ex = [examples[i] for i in idx]
        pr = [probabilities(logits[i], task, temps.get(task, 1.0)) for i in idx]
        m = task_metrics(task, ex, pr)
        if logits_shuffled is not None:
            ps = [probabilities(logits_shuffled[i], task, temps.get(task, 1.0)) for i in idx]
            m["order_consistency_mean_abs_diff"] = order_consistency(pr, ps)
        res[f"{task}/{src}"] = m
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean", required=True, help="clean.jsonl from data_prep/combine.py")
    ap.add_argument("--out", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pretrained", help="repo model id, e.g. deberta-v3-base (downloads from huggingface.co)")
    g.add_argument("--model-dir", help="folder with pytorch_model.bin, config.json, spm.model")
    g.add_argument("--tiny", action="store_true", help="tiny untrained encoder for pipeline checks")
    ap.add_argument("--tasks", nargs="*", default=None, choices=list(TASKS))
    ap.add_argument("--no-argument-file", nargs="*", default=[])
    ap.add_argument("--argument-file", nargs="*", default=[])
    ap.add_argument("--dolly", help="databricks-dolly-15k jsonl: instructions as 'no argument' examples")
    ap.add_argument("--max-per-source-task", type=int)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head-lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=0, help="steps; 0 = once per epoch")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--amp", choices=["auto", "fp16", "bf16", "off"], default="auto",
                    help="auto: fp16/bf16 on CUDA, off on MPS and CPU")
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    a = ap.parse_args(argv)

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(a.device)
    amp = None
    if a.amp == "auto" and device == "cuda":
        amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16  # T4: fp16
    elif a.amp in ("fp16", "bf16"):
        amp = torch.float16 if a.amp == "fp16" else torch.bfloat16

    exs = D.build(a.clean, a.no_argument_file, a.argument_file, a.dolly, a.tasks, a.max_per_source_task, a.seed)
    summ = D.summary(exs)
    print(json.dumps(summ, indent=1))
    split = defaultdict(list)
    for e in exs:
        split[e["split"]].append(e)

    if a.tiny:
        spm_path = train_tiny_spm(split["train"], out / "tiny_spm")
        tok = load_tokenizer(spm_path)
        cfg = dict(TINY_CONFIG, vocab_size=len(tok.vocab) + 1)
        encoder, cfg, report = load_encoder(config=cfg)
    else:
        mdir = Path(a.model_dir) if a.model_dir else fetch_pretrained(a.pretrained)
        spm_path = mdir / "spm.model"
        tok = load_tokenizer(spm_path)
        encoder, cfg, report = load_encoder(mdir)
        print("weights loaded; unexpected keys (pretraining heads, ignored):", len(report["unexpected"]))
    ensure_option_embedding(encoder, tok, init=True)
    cfg["vocab_size"] = encoder.embeddings.word_embeddings.num_embeddings
    model = OptionScorer(encoder, cfg["hidden_size"]).to(device)
    enc = Encoder(tok, max_len=a.max_len)

    train = split["train"]
    w = weights_for(train)
    steps_per_epoch = math.ceil(len(train) / (a.batch_size * a.grad_accum))
    total = a.max_steps or int(steps_per_epoch * a.epochs)
    params = [
        {"params": model.encoder.parameters(), "lr": a.lr},
        {"params": model.head.parameters(), "lr": a.head_lr},
    ]
    optim = torch.optim.AdamW(params, weight_decay=0.01)
    warm = max(1, int(total * a.warmup))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: min((s + 1) / warm, max(0.0, (total - s) / max(1, total - warm))))
    scaler = torch.amp.GradScaler(enabled=amp == torch.float16)
    rng = random.Random(a.seed)
    eval_every = a.eval_every or steps_per_epoch
    dev = split["dev"]
    best, history = -1.0, []

    def dev_score():
        lg, _ = predict_logits(model, enc, dev, a.batch_size * 2, device, amp=amp)
        by = defaultdict(list)
        for x, e in zip(lg, dev):
            by[e["task"]].append((x, e))
        scores = []
        for task, items in by.items():
            m = task_metrics(task, [e for _, e in items], [probabilities(x, task) for x, _ in items])
            scores.append(m.get("macro_f1") or 0.0)
        return sum(scores) / len(scores), lg

    print(f"train {len(train)} examples, {total} optimizer steps on {device} (amp={amp})")
    step, t0 = 0, time.time()
    model.train()
    while step < total:
        idx = rng.choices(range(len(train)), weights=w, k=a.batch_size * a.grad_accum)
        optim.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for j in range(a.grad_accum):
            chunk = [train[i] for i in idx[j * a.batch_size:(j + 1) * a.batch_size]]
            b, rows, cols = enc.batch(chunk, shuffle_options=True, rng=rng, device=device)
            with autocast(device, amp):
                lg = model(**b)
            loss = loss_fn(gather_logits(lg.float(), chunk, rows, cols), chunk) / a.grad_accum
            scaler.scale(loss).backward()
            tot_loss += loss.item()
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optim)
        scaler.update()
        sched.step()
        step += 1
        if step % 10 == 0 or step == 1:
            print(f"step {step}/{total} loss {tot_loss:.4f} ({time.time() - t0:.0f}s)", flush=True)
        if dev and (step % eval_every == 0 or step == total):
            score, _ = dev_score()
            history.append(dict(step=step, dev_mean_macro_f1=score, train_loss=tot_loss))
            print(f"  dev mean macro-F1 {score:.4f}", flush=True)
            if score > best:
                best = score
                torch.save(model.state_dict(), out / "model.pt")
            model.train()

    # reload best, calibrate on dev, evaluate on dev and test
    model.load_state_dict(torch.load(out / "model.pt", map_location=device, weights_only=True))
    dev_lg, _ = predict_logits(model, enc, dev, a.batch_size * 2, device, amp=amp)
    temps = fit_temperatures(dev_lg, dev)
    print("temperatures:", temps)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    test = split["test"]
    test_lg, ms = predict_logits(model, enc, test, a.batch_size * 2, device, amp=amp)
    test_shuf, _ = predict_logits(model, enc, test, a.batch_size * 2, device, shuffle=True, seed=1, amp=amp)
    report = dict(
        data=summ, history=history, temperatures=temps,
        dev_uncalibrated=evaluate(dev, dev_lg, {}), dev=evaluate(dev, dev_lg, temps),
        test=evaluate(test, test_lg, temps, test_shuf),
        latency_ms_per_example=ms,
        peak_gpu_memory_mb=(torch.cuda.max_memory_allocated() / 2**20) if device == "cuda"
        else (torch.mps.driver_allocated_memory() / 2**20) if device == "mps" else None,
        params_millions=sum(p.numel() for p in model.parameters()) / 1e6,
    )
    json.dump(report, open(out / "report.json", "w"), indent=1)
    shutil.copy(spm_path, out / "spm.model")
    json.dump(cfg, open(out / "config.json", "w"), indent=1)
    json.dump(dict(tasks=TASKS, temperatures=temps, max_len=a.max_len), open(out / "som_meta.json", "w"), indent=1)
    print(f"saved to {out}")
    for k, v in report["test"].items():
        if k.endswith("/all"):
            print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})


if __name__ == "__main__":
    main()
