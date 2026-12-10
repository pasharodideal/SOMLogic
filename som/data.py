"""Turn data_prep/combine.py output (clean.jsonl) into option-scoring examples.

One record can yield several examples, one per task it has labels for.
Each example: task, text, context, options (names, in canonical order),
targets (0/1 per option), source, split, uid, weak (label inferred, not
annotated).

Argument / no-argument
  positives (weak): texts from argument and fallacy datasets
  negatives: SmartyPat's web sentences (weak) and any request / non-argument
  files you add (--no-argument-file, --dolly). With positives only, a
  classifier has nothing to contrast with and learns to answer "argument"
  for everything, so negatives are required.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data_prep"))
from label_map import SOURCE_MAPS, Label  # noqa: E402

from .tasks import TASKS  # noqa: E402

SOURCE_FAMILY = {  # record source -> label_map vocabulary
    "mafalda_gold": "mafalda", "cocolofa": "cocolofa", "logic_edu": "logic",
    "logic_climate": "logic", "smartypat": "smartypat", "smartypat_aug": "smartypat",
}
ARGUMENT_POSITIVE_SOURCES = {"mafalda_gold", "cocolofa", "logic_edu", "smartypat", "smartypat_aug", "ethix", "argdeb",
                             "folio", "proofwriter", "ar_lsat", "prontoqa", "logical_deduction"}
UNLABELLED_ARGUMENT_SOURCES = {"ethix", "argdeb", "folio", "proofwriter", "ar_lsat", "prontoqa", "logical_deduction"}  # arguments, no fallacy labels
# Requests that ask *for* an argument still contain none, but they are close
# to the boundary, so they are left out of the negatives rather than guessed.
ASKS_FOR_ARGUMENT = re.compile(r"\b(argu|persuad|convinc|debat|pros and cons|for and against|justif|opinion)", re.I)
# Requests that are themselves reasoning tasks ("If A is older than B ..., who
# is youngest?") count as reasoning, so they must not become negatives either.
IS_REASONING_TASK = re.compile(
    r"\b(because|therefore|thus|hence|since|implies|premise|conclusion|valid|syllogism|deduce|infer|"
    r"puzzle|riddle|logic(al)?|solve|if .{1,80} then|if .{1,80}, (who|what|which|how|is|are|can|does))\b",
    re.I,
)


def vocab(family: str, level: str):
    out = []
    for m in SOURCE_MAPS[family].values():
        if isinstance(m, Label):
            name = m.level2 if level == "type" else m.level1
            if name and name not in out:
                out.append(name)
    canon = list(TASKS["fallacy_type" if level == "type" else "family"]["options"])
    return [n for n in canon if n in out]


def hashed_split(key: str, seed: str = "somlogic") -> str:
    h = int(hashlib.sha256(f"{seed}:{key}".encode()).hexdigest(), 16) % 100
    return "train" if h < 80 else "dev" if h < 90 else "test"


def ex(task, r, options, positives, weak=False, text=None, context=None):
    pos = set(positives)
    return dict(task=task, text=text if text is not None else r["text"],
                context=context if context is not None else r.get("context"),
                options=list(options), targets=[1 if o in pos else 0 for o in options],
                source=r["source"], split=r["split"], uid=r["uid"], weak=weak,
                ambiguous=bool(r.get("ambiguous")), negative_kind=r.get("negative_kind"))


def examples_from_record(r):
    out = []
    src, hf = r["source"], r["has_fallacy"]
    fam = SOURCE_FAMILY.get(src)
    labels = r.get("labels") or []

    if hf is not None and r.get("negative_kind") != "non_argument" and fam:
        out.append(ex("fallacy", r, ["fallacy", "no fallacy"], ["fallacy" if hf else "no fallacy"]))
        usable_neg = hf is False and r.get("negative_kind") in ("checked", "written_none")
        if (hf and labels) or usable_neg:
            out.append(ex("family", r, vocab(fam, "family"), {l["level1"] for l in labels}))
        if (hf and labels and all(l["level2"] for l in labels)) or usable_neg:
            out.append(ex("fallacy_type", r, vocab(fam, "type"), {l["level2"] for l in labels}))

    if r.get("scheme"):
        out.append(ex("scheme", r, list(TASKS["scheme"]["options"]), [r["scheme"]]))

    # argument / no argument
    if src in ARGUMENT_POSITIVE_SOURCES and (hf is True or src in UNLABELLED_ARGUMENT_SOURCES
                                             or r.get("negative_kind") == "written_none"):
        out.append(ex("argument", r, ["argument", "no argument"], ["argument"], weak=True))
    elif src == "smartypat_sound":
        out.append(ex("argument", r, ["argument", "no argument"], ["no argument"], weak=True))
    return out


def load_clean(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("keep", True):
                yield r


def load_text_file(path, label, source):
    """.txt (one text per line) or .jsonl with a 'text' field."""
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            t = json.loads(line)["text"] if path.suffix == ".jsonl" else line
            r = dict(source=source, uid=f"{source}:{i}", split=hashed_split(t), text=t)
            yield ex("argument", r, ["argument", "no argument"], [label], text=t, context=None)


def load_dolly(path):
    """databricks-dolly-15k style jsonl: instruction / context / category.
    Instructions become 'no argument' examples, except those asking for an
    argument (ASKS_FOR_ARGUMENT) or posing a reasoning task (IS_REASONING_TASK)."""
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            x = json.loads(line)
            t = " ".join(x.get("instruction", "").split())
            if not t or ASKS_FOR_ARGUMENT.search(t) or IS_REASONING_TASK.search(t):
                continue
            r = dict(source="requests", uid=f"dolly:{i}", split=hashed_split(t), text=t)
            yield ex("argument", r, ["argument", "no argument"], ["no argument"], text=t, context=None)


def build(clean_path, no_argument_files=(), argument_files=(), dolly=None, tasks=None, max_per_source_task=None, seed=0):
    exs = [e for r in load_clean(clean_path) for e in examples_from_record(r)]
    for p in no_argument_files:
        exs.extend(load_text_file(p, "no argument", "no_argument_file"))
    for p in argument_files:
        exs.extend(load_text_file(p, "argument", "argument_file"))
    if dolly:
        exs.extend(load_dolly(dolly))
    if tasks:
        exs = [e for e in exs if e["task"] in tasks]
    if max_per_source_task:
        rng = random.Random(seed)
        rng.shuffle(exs)
        seen = Counter()
        kept = []
        for e in exs:
            k = (e["task"], e["source"], e["split"])
            if seen[k] < max_per_source_task:
                seen[k] += 1
                kept.append(e)
        exs = kept
    return exs


def summary(exs):
    c = Counter((e["task"], e["split"]) for e in exs)
    arg = Counter((e["split"], e["options"][e["targets"].index(1)]) for e in exs if e["task"] == "argument")
    return dict(examples={f"{t}/{s}": n for (t, s), n in sorted(c.items())},
                argument_balance={f"{s}/{o}": n for (s, o), n in sorted(arg.items())})
