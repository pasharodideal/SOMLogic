"""Combine the fallacy / argument datasets into one de-duplicated JSONL.

Usage (point each flag at the extracted dataset folder; all are optional):

  python data_prep/combine.py \
      --mafalda   path/to/MAFALDA-main \
      --cocolofa  path/to/cocolofa-main \
      --logic     path/to/logical-fallacy-main \
      --smartypat path/to/Smarty-main \
      --ethix     path/to/EthiX-main \
      --argdeb    path/to/arguments-and-debates \
      --out       out_dir

Writes to out_dir:
  all.jsonl     every input record, with de-duplication and split fields added
  clean.jsonl   one record per duplicate cluster (keep == true)
  report.json   counts: sources, duplicates, label conflicts, split moves

Standard library only, except --argdeb, which needs pyarrow.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from label_map import DROP, NONE, UNMAPPED, map_label  # noqa: E402

csv.field_size_limit(10**9)

# Higher number = trusted more when duplicates carry different labels.
PRIORITY = {
    "mafalda_gold": 90,
    "cocolofa": 80,
    "logic_edu": 70,
    "logic_climate": 65,
    "smartypat": 60,
    "smartypat_aug": 50,
    "ethix": 40,
    "argdeb": 30,
    "smartypat_sound": 20,
    "mafalda_unlabeled": 10,
}
SPLIT_RANK = {"train": 0, "dev": 1, "test": 2}  # most held-out wins


def clean_ws(t: str) -> str:
    return " ".join((t or "").split())


def norm_for_dedup(t: str) -> str:
    t = unicodedata.normalize("NFKC", t).lower()
    t = re.sub(r"\b(title|post):", " ", t)
    t = re.sub(r"[^\w\s]", " ", t)
    return " ".join(t.split())


def rec(source, source_id, text, **kw):
    r = dict(
        uid=f"{source}:{source_id}",
        source=source,
        source_id=str(source_id),
        orig_split=None,
        text=clean_ws(text),
        context=None,
        structured_text=None,
        has_fallacy=None,  # True / False / None (unlabelled)
        negative_kind=None,  # checked | written_none | non_argument
        labels=[],
        raw_labels=[],
        dropped_labels=[],
        unmapped_labels=[],  # fallacy present, type not mappable
        spans=None,
        ambiguous=False,
        scheme=None,
        group=None,
        worker_id=None,
        synthetic=False,
    )
    r.update(kw)
    return r


def apply_labels(r, family, raws):
    """Map raw labels; set labels / dropped / has_fallacy (if not set)."""
    seen = set()
    saw_none = False
    for raw in raws:
        raw = raw.strip()
        if not raw:
            continue
        r["raw_labels"].append(raw)
        m = map_label(family, raw)
        if m is DROP:
            r["dropped_labels"].append(raw)
        elif m is UNMAPPED:
            r["unmapped_labels"].append(raw)
        elif m is NONE:
            saw_none = True
        elif m.fine not in seen:
            seen.add(m.fine)
            r["labels"].append(m._asdict())
    if r["has_fallacy"] is None:
        if r["labels"] or r["unmapped_labels"]:
            r["has_fallacy"] = True
        elif saw_none:
            r["has_fallacy"] = False
    return r


# ---------------------------------------------------------------- loaders

def load_mafalda(root: Path):
    d = root / "datasets"
    for i, line in enumerate(open(d / "gold_standard_dataset.jsonl", encoding="utf-8")):
        x = json.loads(line)
        by_span = defaultdict(set)
        for s, e, lab in x["labels"]:
            by_span[(s, e)].add(lab.strip().lower())
        r = rec("mafalda_gold", i, x["text"], orig_split="test")
        r["text"] = x["text"]  # keep raw text so span offsets stay valid
        r["spans"] = [dict(start=s, end=e, alternatives=sorted(v)) for (s, e), v in sorted(by_span.items())]
        r["ambiguous"] = any("nothing" in v and len(v) > 1 for v in by_span.values())
        apply_labels(r, "mafalda", [lab for v in by_span.values() for lab in v])
        if r["has_fallacy"] is None or (not r["labels"] and not by_span):
            r["has_fallacy"] = bool(r["labels"])
        if r["has_fallacy"] is False:
            r["negative_kind"] = "checked"
        r["explanations"] = x.get("comments")
        yield r
    for i, line in enumerate(open(d / "non_annotated_dataset.jsonl", encoding="utf-8")):
        x = json.loads(line)
        yield rec("mafalda_unlabeled", i, x["text"])  # empty labels = not annotated


def load_cocolofa(root: Path):
    for split in ("train", "dev", "test"):
        for art in json.load(open(root / f"{split}.json", encoding="utf-8")):
            by_id = {c["id"]: c for c in art["comments"]}
            for c in art["comments"]:
                parent = by_id.get(c["respond_to"])
                r = rec(
                    "cocolofa", c["id"], c["comment"], orig_split=split,
                    group=f"cocolofa_article:{art['id']}", worker_id=c["worker_id"],
                    context=clean_ws(parent["comment"]) if parent else clean_ws(art["title"]),
                )
                apply_labels(r, "cocolofa", [c["fallacy"]])
                if r["has_fallacy"] is False:
                    r["negative_kind"] = "written_none"
                yield r


def load_logic(root: Path):
    d = root / "data"
    for split in ("train", "dev", "test"):
        for i, x in enumerate(csv.DictReader(open(d / f"edu_{split}.csv", encoding="utf-8"))):
            r = rec("logic_edu", f"{split}-{i}", x["source_article"], orig_split=split)
            yield apply_labels(r, "logic", [x["updated_label"]])
        for i, x in enumerate(csv.DictReader(open(d / f"climate_{split}.csv", encoding="utf-8"))):
            try:
                labs = ast.literal_eval(x["logical_fallacies"])
            except (ValueError, SyntaxError):
                labs = [x["logical_fallacies"]]
            r = rec("logic_climate", f"{split}-{i}", x["source_article"], orig_split=split,
                    group=f"url:{x.get('original_url') or ''}" if x.get("original_url") else None)
            yield apply_labels(r, "logic", labs)


def load_smartypat(root: Path):
    st = root / "statistics"
    for row in csv.reader(open(st / "SmartyPat_label.csv", encoding="utf-8")):
        sid, post, labs, normed = row
        r = rec("smartypat", sid, post, structured_text=clean_ws(normed))
        yield apply_labels(r, "smartypat", labs.split(","))
    for i, (text, lab) in enumerate(csv.reader(open(st / "SmartyPat_augmented_label.csv", encoding="utf-8"))):
        r = rec("smartypat_aug", i, text, synthetic=True, structured_text=clean_ws(text))
        yield apply_labels(r, "smartypat", [lab])
    for i, (text,) in enumerate(csv.reader(open(root / "fallacy" / "SmartyPat_logic_sound.csv", encoding="utf-8"))):
        # web sentences, mostly not arguments at all: see report caveats
        yield rec("smartypat_sound", i, text, has_fallacy=False, negative_kind="non_argument")


ETHIX_SCHEMES = ["example", "values", "positive consequences", "cause to effect",
                 "expert opinion", "negative consequences", "alternatives", "analogy"]


def load_ethix(root: Path):
    for i, x in enumerate(csv.DictReader(open(root / "Dataset.csv", encoding="utf-8"))):
        yield rec("ethix", i, x["Argument"], group=f"ethix_debate:{x['Debate'].strip()}",
                  scheme="argument from " + ETHIX_SCHEMES[int(x["Scheme"])],
                  context=x["Debate"].strip())


def load_argdeb(root: Path):
    files = sorted(root.glob("*/*.parquet"))
    stubs = [f for f in files if f.stat().st_size < 1024 and f.read_bytes().startswith(b"version https://git-lfs")]
    if stubs:
        print(f"[argdeb] {len(stubs)}/{len(files)} parquet files are Git LFS pointers, not data; "
              "skipping them. Download the real files (git lfs pull).", file=sys.stderr)
    real = [f for f in files if f not in stubs]
    if not real:
        return
    import pyarrow.parquet as pq
    for f in real:
        subset, split = f.parent.name, f.name.split("-")[0]
        for i, t in enumerate(pq.read_table(f).column("text").to_pylist()):
            yield rec("argdeb", f"{subset}/{split}-{i}", t, orig_split=split if split in SPLIT_RANK else None,
                      group=f"argdeb:{subset}")


LOADERS = dict(mafalda=load_mafalda, cocolofa=load_cocolofa, logic=load_logic,
               smartypat=load_smartypat, ethix=load_ethix, argdeb=load_argdeb)

# ---------------------------------------------------------------- dedup


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


def shingles(norm: str, k: int = 5):
    w = norm.split()
    return {hash(" ".join(w[i:i + k])) for i in range(len(w) - k + 1)}


def find_pairs(norms, dup_jaccard, contain_thr, link_jaccard, max_df=50):
    """Return (near-duplicate pairs, split-link pairs).

    near-duplicate (Jaccard >= dup_jaccard): one copy is removed.
    split-link (containment >= contain_thr, or Jaccard >= link_jaccard): both
    are kept but forced into one split, e.g. a LOGIC sentence quoted inside a
    MAFALDA post, or two items built from one template.
    """
    sh = [shingles(n) for n in norms]
    index = defaultdict(list)
    for i, s in enumerate(sh):
        for h in s:
            index[h].append(i)
    dup, contained = [], []
    for i, s in enumerate(sh):
        if len(s) < 3:
            continue
        cnt = Counter()
        for h in s:
            post = index[h]
            if len(post) <= max_df:
                cnt.update(j for j in post if j > i)
        for j, c in cnt.items():
            if len(sh[j]) < 3:
                continue
            inter = len(s & sh[j])
            jac = inter / len(s | sh[j])
            cont = inter / min(len(s), len(sh[j]))
            if jac >= dup_jaccard:
                dup.append((i, j))
            elif cont >= contain_thr or jac >= link_jaccard:
                contained.append((i, j))
    return dup, contained


def merged_view(rs):
    """Union the labels of duplicate rows from ONE source.

    LOGIC stores a multi-label sentence as one row per label, so same-source
    duplicates are merged into a multi-label item, not treated as conflicts.
    """
    labels, seen = [], set()
    for r in rs:
        for l in r["labels"]:
            if l["fine"] not in seen:
                seen.add(l["fine"])
                labels.append(l)
    hf = [r["has_fallacy"] for r in rs]
    has = True if True in hf else False if False in hf else None
    return dict(has_fallacy=has, labels=labels,
                unmapped=sorted({u for r in rs for u in r["unmapped_labels"]}),
                internal_disagreement=True in hf and False in hf)


def covered(a, b):
    """Every label in b is matched in a (level 2, or level 1 for a family label)."""
    for l in b:
        if l["level2"]:
            if not any(k["level2"] == l["level2"] for k in a):
                return False
        elif not any(k["level1"] == l["level1"] for k in a):
            return False
    return True


def agree(v, w):
    if v["has_fallacy"] != w["has_fallacy"]:
        return False
    if not v["labels"] or not w["labels"]:  # e.g. one side only "unmapped"
        return True
    return covered(v["labels"], w["labels"]) or covered(w["labels"], v["labels"])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in LOADERS:
        ap.add_argument(f"--{k}", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dup-jaccard", type=float, default=0.9, help="remove one copy at or above this")
    ap.add_argument("--contain", type=float, default=0.8, help="same split if one text contains the other")
    ap.add_argument("--link-jaccard", type=float, default=0.5, help="same split at or above this")
    ap.add_argument("--seed", default="somlogic")
    a = ap.parse_args(argv)

    recs = []
    for k, fn in LOADERS.items():
        root = getattr(a, k)
        if root:
            got = list(fn(root))
            print(f"loaded {k}: {len(got)}", file=sys.stderr)
            recs.extend(got)
    if not recs:
        ap.error("no dataset paths given")

    norms = [norm_for_dedup(r["text"]) for r in recs]
    dsu = DSU(len(recs))
    exact = defaultdict(list)
    for i, n in enumerate(norms):
        exact[n].append(i)
    exact_pairs = [(v[0], j) for v in exact.values() for j in v[1:] if norms[v[0]]]
    near, contained = find_pairs(norms, a.dup_jaccard, a.contain, a.link_jaccard)
    for i, j in exact_pairs + near:
        dsu.union(i, j)

    # --- resolve each duplicate cluster
    clusters = defaultdict(list)
    for i in range(len(recs)):
        clusters[dsu.find(i)].append(i)
    conflicts = Counter()
    for cid, members in clusters.items():
        members.sort(key=lambda i: (-PRIORITY[recs[i]["source"]], recs[i]["uid"]))
        keep = members[0]
        for i in members:
            r = recs[i]
            r["dup_cluster"] = f"c{cid}"
            r["keep"] = i == keep
            r["dup_of"] = None if i == keep else recs[keep]["uid"]
        k = recs[keep]
        k["also_in"] = sorted({recs[i]["uid"] for i in members[1:]})
        k["label_conflict"] = False
        k["alt_labels"] = []
        by_src = defaultdict(list)
        for i in members:
            by_src[recs[i]["source"]].append(recs[i])
        # 1) same source: merge into a multi-label item
        own = merged_view(by_src.pop(k["source"]))
        k["labels"], k["has_fallacy"] = own["labels"], own["has_fallacy"]
        k["unmapped_labels"] = own["unmapped"]
        if own["internal_disagreement"]:
            k["label_conflict"] = True
            conflicts[(k["source"] + " (internal fallacy/none)",)] += 1
        # 2) other sources: highest priority wins; disagreement is recorded
        for src in sorted(by_src, key=lambda s: -PRIORITY[s]):
            v = merged_view(by_src[src])
            if v["has_fallacy"] is None:
                continue
            if k["has_fallacy"] is None:  # kept text unlabelled: adopt labels
                k["labels"], k["has_fallacy"] = v["labels"], v["has_fallacy"]
                k["unmapped_labels"] = v["unmapped"]
                k["negative_kind"] = by_src[src][0]["negative_kind"]
                k["labels_from"] = src
                continue
            if not agree(dict(has_fallacy=k["has_fallacy"], labels=k["labels"]), v):
                k["label_conflict"] = True
                k["alt_labels"].append(dict(source=src, has_fallacy=v["has_fallacy"],
                                            labels=[l["fine"] for l in v["labels"]] + v["unmapped"]))
                conflicts[tuple(sorted({k["source"], src}))] += 1

    # --- splits: duplicates, contained texts and same-group items share a split
    sdsu = DSU(len(recs))
    for i, j in exact_pairs + near + contained:
        sdsu.union(i, j)
    first_in_group = {}
    for i, r in enumerate(recs):
        if r["group"]:
            sdsu.union(i, first_in_group.setdefault(r["group"], i))
    units = defaultdict(list)
    for i in range(len(recs)):
        units[sdsu.find(i)].append(i)
    moved = Counter()
    for uid, members in units.items():
        given = [recs[i]["orig_split"] for i in members if recs[i]["orig_split"]]
        if given:
            split = max(given, key=SPLIT_RANK.get)
        else:
            key = min(recs[i]["uid"] for i in members)
            h = int(hashlib.sha256(f"{a.seed}:{key}".encode()).hexdigest(), 16) % 100
            split = "train" if h < 80 else "dev" if h < 90 else "test"
        for i in members:
            r = recs[i]
            r["split"] = split
            r["split_unit"] = f"u{uid}"
            if r["orig_split"] and r["orig_split"] != split:
                moved[(r["source"], r["orig_split"], split)] += 1

    # --- write
    a.out.mkdir(parents=True, exist_ok=True)
    with open(a.out / "all.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    kept = [r for r in recs if r["keep"]]
    with open(a.out / "clean.jsonl", "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    dup_by_src = Counter()
    for r in recs:
        if not r["keep"]:
            dup_by_src[(r["source"], r["dup_of"].split(":")[0])] += 1
    unit_sizes = Counter(len(m) for m in units.values())
    report = dict(
        input_records=len(recs),
        kept_records=len(kept),
        input_by_source=Counter(r["source"] for r in recs),
        kept_by_source=Counter(r["source"] for r in kept),
        exact_dup_pairs=len(exact_pairs),
        near_dup_pairs=len(near),
        split_link_pairs=len(contained),
        removed_as_duplicate_of={f"{s} -> {t}": n for (s, t), n in dup_by_src.most_common()},
        label_conflicts={" vs ".join(k): v for k, v in conflicts.most_common()},
        split_moves={f"{s}: {o} -> {n}": v for (s, o, n), v in moved.most_common()},
        kept_split_by_source={s: dict(Counter(r["split"] for r in kept if r["source"] == s))
                              for s in sorted({r["source"] for r in kept})},
        largest_split_units=sorted(unit_sizes.items(), key=lambda kv: -kv[0])[:5],
        kept_has_fallacy=Counter(str(r["has_fallacy"]) for r in kept),
        kept_level2=Counter(l["level2"] or f"({l['level1']} family)" for r in kept for l in r["labels"]),
        dropped_raw_labels=Counter(d for r in recs for d in r["dropped_labels"]),
    )
    json.dump(report, open(a.out / "report.json", "w"), indent=2, default=dict)
    print(json.dumps(report, indent=2, default=dict))


if __name__ == "__main__":
    main()
