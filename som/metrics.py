"""Metrics for the System One Model (design doc 5.8.2): accuracy, F1,
false alarms, calibration (ECE), option-order consistency, latency, memory."""
from __future__ import annotations

from collections import defaultdict

import torch

from .tasks import TASKS

POSITIVE = {"argument": "argument", "fallacy": "fallacy"}


def ece(conf, correct, bins=10):
    if not conf:
        return None
    conf, correct = torch.tensor(conf), torch.tensor(correct, dtype=torch.float)
    edges = torch.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.float().mean().item() * abs(conf[m].mean().item() - correct[m].mean().item())
    return total


def f1(tp, fp, fn):
    return 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None


def task_metrics(task, examples, probs, threshold=0.5):
    """probs: list of 1-D tensors (canonical option order), already calibrated."""
    kind = TASKS[task]["kind"]
    out = dict(n=len(examples))
    if kind == "single":
        correct, conf = [], []
        per_opt = defaultdict(lambda: [0, 0, 0])
        for e, p in zip(examples, probs):
            g, pr = e["targets"].index(1), int(p.argmax())
            correct.append(int(g == pr))
            conf.append(float(p.max()))
            for i, name in enumerate(e["options"]):
                s = per_opt[name]
                s[0] += int(pr == i and g == i)
                s[1] += int(pr == i and g != i)
                s[2] += int(pr != i and g == i)
        out["accuracy"] = sum(correct) / len(correct)
        f1s = [f1(*v) for v in per_opt.values() if f1(*v) is not None]
        out["macro_f1"] = sum(f1s) / len(f1s) if f1s else None
        out["ece"] = ece(conf, correct)
        if task in POSITIVE:
            pos = POSITIVE[task]
            neg_groups = defaultdict(lambda: [0, 0])
            for e, p in zip(examples, probs):
                if e["options"][e["targets"].index(1)] != pos:
                    key = e.get("negative_kind") or e["source"]
                    neg_groups[key][0] += 1
                    neg_groups[key][1] += int(e["options"][int(p.argmax())] == pos)
            out["false_alarm_rate"] = {k: v[1] / v[0] for k, v in neg_groups.items()}
    else:
        tp = fp = fn = exact = 0
        per_opt = defaultdict(lambda: [0, 0, 0])
        conf, correct = [], []
        for e, p in zip(examples, probs):
            pred = (p >= threshold).int().tolist()
            exact += int(pred == e["targets"])
            for name, g, pr, q in zip(e["options"], e["targets"], pred, p.tolist()):
                s = per_opt[name]
                s[0] += g and pr
                s[1] += (not g) and pr
                s[2] += g and not pr
                conf.append(max(q, 1 - q))
                correct.append(int(pr == g))
            tp += sum(g and pr for g, pr in zip(e["targets"], pred))
            fp += sum((not g) and pr for g, pr in zip(e["targets"], pred))
            fn += sum(g and not pr for g, pr in zip(e["targets"], pred))
        out["micro_f1"] = f1(tp, fp, fn)
        f1s = [f1(*v) for v in per_opt.values() if v[0] + v[2] > 0]
        out["macro_f1"] = sum(x for x in f1s if x is not None) / len(f1s) if f1s else None
        out["exact_match"] = exact / len(examples)
        out["ece_per_option"] = ece(conf, correct)
        out["no_fallacy_false_alarm"] = (
            sum(1 for e, p in zip(examples, probs) if sum(e["targets"]) == 0 and bool((p >= threshold).any()))
            / max(1, sum(1 for e in examples if sum(e["targets"]) == 0))
        )
    return out


def order_consistency(probs_a, probs_b):
    """Mean |p(order A) - p(order B)| per option; 0 means order-invariant."""
    d = [float((a - b).abs().mean()) for a, b in zip(probs_a, probs_b)]
    return sum(d) / len(d) if d else None
