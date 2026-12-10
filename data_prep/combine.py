"""Combine the fallacy / argument datasets into one de-duplicated JSONL.

Usage (point each flag at the extracted dataset folder; all are optional):

  python data_prep/combine.py \
      --mafalda   path/to/MAFALDA-main \
      --cocolofa  path/to/cocolofa-main \
      --logic     path/to/logical-fallacy-main \
      --smartypat path/to/Smarty-main \
      --ethix     path/to/EthiX-main \
      --argdeb    path/to/arguments-and-debates \
      --logiclm   path/to/Logic-LLM-main \
      --out       out_dir

or let it find everything (zipped or not) under one folder:

  python data_prep/combine.py --datasets-dir datasets --out out_dir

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
import os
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
    "folio": 36,
    "proofwriter": 34,
    "ar_lsat": 32,
    "prontoqa": 33,
    "logical_deduction": 31,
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


# Logic-LM (Pan et al., 2023) bundles these; Logic-LM itself only evaluates on
# them (dev / test) and never reads the train files.
LOGICLM_DATASETS = {"FOLIO": ("folio", "deductive"), "ProofWriter": ("proofwriter", "deductive"),
                    "ProntoQA": ("prontoqa", "deductive"),
                    "LogicalDeduction": ("logical_deduction", "constraint"),
                    "AR-LSAT": ("ar_lsat", "constraint")}
# ProntoQA ships only dev (Logic-LM's test set), so it is test-only here.
# LogicalDeduction: 294 of its 300 dev puzzles reappear in train (same
# paragraph, another question), so train items whose puzzle is in dev are dropped.
LOGICLM_CALIBRATION_FRACTION = 15  # % of train stories held out (design doc 5.2.1)
LOGICLM_DROPPED = Counter()


def load_logiclm(root: Path):
    """Logic-LM's data/ folder. Train items: train, with 15% of stories held
    out as dev (for calibration). Logic-LM's dev/test items: test, so the SOM
    never trains on what Logic-LM is evaluated on. Items sharing a story are
    grouped, so they always land in one split."""
    def story_of(x):
        return hashlib.sha256(norm_for_dedup(x["context"]).encode()).hexdigest()[:16]

    for ds, (source, kind) in LOGICLM_DATASETS.items():
        files = {s: root / "data" / ds / f"{s}.json" for s in ("train", "dev", "test")}
        data = {s: json.load(open(p, encoding="utf-8")) for s, p in files.items() if p.exists()}
        eval_stories = {story_of(x) for s in ("dev", "test") for x in data.get(s, [])}
        for split_file, items in data.items():
            for x in items:
                story = story_of(x)
                if split_file == "train":
                    if story in eval_stories:  # would leak an evaluation puzzle into training
                        LOGICLM_DROPPED[ds] += 1
                        continue
                    h = int(hashlib.sha256(f"calib:{ds}:{story}".encode()).hexdigest(), 16) % 100
                    split = "dev" if h < LOGICLM_CALIBRATION_FRACTION else "train"
                else:
                    split = "test"
                text = x["context"].strip() + "\n" + x["question"].strip()
                yield rec(source, x["id"], text, orig_split=split, group=f"{source}_story:{story}",
                          premises=clean_ws(x["context"]), question=clean_ws(x["question"]),
                          options=x.get("options"), answer=x.get("answer"),
                          reasoning_kind=kind, logiclm_split=split_file)
    if LOGICLM_DROPPED:
        print(f"[logiclm] train items dropped because their story is in dev/test: {dict(LOGICLM_DROPPED)}",
              file=sys.stderr)


LOADERS = dict(mafalda=load_mafalda, cocolofa=load_cocolofa, logic=load_logic,
               smartypat=load_smartypat, ethix=load_ethix, argdeb=load_argdeb, logiclm=load_logiclm)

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


# A file only that dataset has, and how many folders up its root is.
MARKERS = {
    "mafalda": ("datasets/gold_standard_dataset.jsonl", 2),
    "logic": ("data/edu_train.csv", 2),
    "smartypat": ("statistics/SmartyPat_label.csv", 2),
    "ethix": ("label_descriptions.txt", 1),
    "cocolofa": ("dev.json", 1),
    "logiclm": ("models/logic_program.py", 2),
}  # arguments-and-debates is found by its parquet folders, see find_datasets


def unzip_all(folder: Path, depth: int = 2):
    """Extract every .zip in `folder`, or up to `depth` subfolders below it,
    into <zip's folder>/<zip name>/ (once). Zips inside folders that came out
    of another zip are left alone."""
    import zipfile
    zips = [z for d in range(depth + 1) for z in sorted(folder.glob("/".join(["*"] * d + ["*.zip"])))]
    extracted = set()
    for z in zips:
        if "__MACOSX" in z.parts or any(p in extracted for p in z.parents):
            continue
        dest = z.parent / z.stem
        extracted.add(dest)
        if dest.exists():
            continue
        with zipfile.ZipFile(z) as zf:
            names = [n for n in zf.namelist() if not n.startswith("__MACOSX/") and "/._" not in n]
            zf.extractall(dest, members=names)  # zipfile strips absolute paths and ".."
        print(f"unzipped {z} -> {dest}", file=sys.stderr)


def find_datasets(folder: Path):
    """Return {loader name: [root folders]} found anywhere under `folder`."""
    found = defaultdict(list)
    for key, (marker, up) in MARKERS.items():
        name = Path(marker).name
        for p in folder.rglob(name):
            if "__MACOSX" in p.parts or not str(p).endswith(marker):
                continue
            root = p
            for _ in range(up):
                root = root.parent
            if key == "ethix" and not (root / "Dataset.csv").exists():
                continue
            if key == "cocolofa" and not _is_cocolofa(root):
                continue  # other datasets (e.g. ProofWriter) also ship train/dev/test.json
            if root not in found[key]:
                found[key].append(root)
    # arguments-and-debates: any folder whose subfolders are arguments-* / debates-* with parquet files
    for p in folder.rglob("*.parquet"):
        if "__MACOSX" not in p.parts and p.parent.name.startswith(("arguments-", "debates-")):
            if p.parent.parent not in found["argdeb"]:
                found["argdeb"].append(p.parent.parent)
    return found


def _is_cocolofa(root: Path) -> bool:
    if not all((root / f).exists() for f in ("train.json", "dev.json", "test.json")):
        return False
    readme = root / "README.md"
    if readme.exists() and "cocolofa" in readme.read_text(errors="ignore").lower():
        return True
    with open(root / "dev.json", encoding="utf-8", errors="ignore") as f:
        return '"comments"' in f.read(20000) and '"respond_to"' in f.read(200000)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets-dir", type=Path,
                    help="folder holding the datasets (zipped or not); each is found automatically")
    for k in LOADERS:
        ap.add_argument(f"--{k}", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dup-jaccard", type=float, default=0.9, help="remove one copy at or above this")
    ap.add_argument("--contain", type=float, default=0.8, help="same split if one text contains the other")
    ap.add_argument("--link-jaccard", type=float, default=0.5, help="same split at or above this")
    ap.add_argument("--seed", default="somlogic")
    a = ap.parse_args(argv)

    roots = {k: [getattr(a, k)] for k in LOADERS if getattr(a, k)}
    if a.datasets_dir:
        if not a.datasets_dir.is_dir():
            ap.error(f"--datasets-dir {a.datasets_dir} is not a folder")
        try:
            os.listdir(a.datasets_dir)
        except PermissionError:
            ap.error(f"cannot read {a.datasets_dir}: permission denied. On macOS, allow your terminal "
                     "in System Settings > Privacy & Security > Files and Folders (Desktop / Documents / "
                     "Downloads), or Full Disk Access, then restart the terminal; or move the folder "
                     "out of Desktop / Documents / Downloads.")
        unzip_all(a.datasets_dir)
        for k, found in find_datasets(a.datasets_dir).items():
            if k in roots:
                continue  # an explicit --<name> path wins
            if k != "argdeb" and len(found) > 1:
                print(f"[{k}] found {len(found)} copies; using {found[0]} "
                      f"(others: {', '.join(map(str, found[1:]))})", file=sys.stderr)
                found = found[:1]
            roots[k] = found
        missing = [k for k in LOADERS if k not in roots]
        print("found: " + ", ".join(f"{k}={[str(r) for r in v]}" for k, v in roots.items())
              + (f"; not found: {', '.join(missing)}" if missing else ""), file=sys.stderr)

    recs = []
    for k, fn in LOADERS.items():
        for root in roots.get(k, []):
            got = list(fn(root))
            print(f"loaded {k} from {root}: {len(got)}", file=sys.stderr)
            recs.extend(got)
    if not recs:
        ap.error("no datasets found or given")

    norms = [norm_for_dedup(r["text"]) for r in recs]
    dsu = DSU(len(recs))
    exact = defaultdict(list)
    for i, n in enumerate(norms):
        exact[n].append(i)
    exact_pairs = [(v[0], j) for v in exact.values() for j in v[1:] if norms[v[0]]]
    near, contained = find_pairs(norms, a.dup_jaccard, a.contain, a.link_jaccard)
    # Several questions about one story (FOLIO, ProofWriter, AR-LSAT) look
    # near-identical but ask different things: never duplicates, only linked.
    def asked(r):  # AR-LSAT repeats question wording with different options
        if r.get("question") is None:
            return None
        return norm_for_dedup(r["question"] + " " + " ".join(r.get("options") or []))

    def different_question(i, j):
        qi, qj = asked(recs[i]), asked(recs[j])
        return qi is not None and qj is not None and qi != qj
    contained += [p for p in near + exact_pairs if different_question(*p)]
    near = [p for p in near if not different_question(*p)]
    exact_pairs = [p for p in exact_pairs if not different_question(*p)]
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
