# data_prep: combine fallacy datasets

`combine.py` merges MAFALDA, CoCoLoFa, LOGIC/LogicClimate, SmartyPat, EthiX,
the FOLIO / ProofWriter / AR-LSAT data bundled with Logic-LM, and (once its
real parquet files are downloaded) DebateLabKIT arguments-and-debates into one JSONL with one shared label set,
duplicates removed and leak-free splits. Standard library only (pyarrow for
arguments-and-debates).

```bash
python data_prep/combine.py --mafalda DIR --cocolofa DIR --logic DIR \
    --smartypat DIR --ethix DIR --argdeb DIR --out OUT_DIR
```

Dataset files are not stored in this repository (several have no stated
licence); pass the folders you extracted.

## What it does

1. **One schema.** Every record has `text`, optional `context` (CoCoLoFa
   parent comment, EthiX debate question), `structured_text` (SmartyPat
   premise -> conclusion form), `has_fallacy` (true / false / null =
   unlabelled), `negative_kind`, `labels`, `raw_labels`, `spans` (MAFALDA),
   `ambiguous`, `scheme` (EthiX), `group`, `worker_id`, `synthetic`.
2. **One taxonomy** (`label_map.py`): MAFALDA's levels (level 1:
   emotion / logic / credibility; level 2: 23 fallacies), plus marked
   extensions (formal fallacies, false premise, contextomy, ...). Each label
   keeps `fine` (the source's own name), `level2`, `level1` and
   `inference_error` (false for "false premise": the inference can be valid).
   Coarse labels such as LOGIC "fallacy of credibility" get level 1 only.
   An unknown raw label stops the run, so it can't slip through unmapped.
3. **"No fallacy" is not one thing.** `negative_kind` says which:
   `checked` (MAFALDA: annotated, none found), `written_none` (CoCoLoFa:
   worker told to write without a fallacy), `non_argument` (SmartyPat
   "sound" set: web sentences, mostly not arguments). Unannotated text gets
   `has_fallacy: null`, never `false`.
4. **Duplicates.** Text is normalised (Unicode, case, punctuation); exact
   matches and near matches (word 5-gram Jaccard >= 0.9) form a cluster.
   - Same source: rows are merged into one multi-label item (LOGIC stores a
     sentence with 3 fallacies as 3 rows).
   - Different sources: the higher-priority source's labels are kept
     (MAFALDA gold > CoCoLoFa > LOGIC-edu > LogicClimate > SmartyPat > ...),
     and any disagreement is kept in `alt_labels` with `label_conflict: true`.
   - `clean.jsonl` holds one record per cluster; `all.jsonl` keeps every
     input row with `dup_of`, so nothing is lost.
5. **Splits without leakage.** Duplicates, texts contained in another text,
   texts from one template (Jaccard >= 0.5), and items in the same group
   (CoCoLoFa article, EthiX debate, LogicClimate URL) share a split. Where
   sources disagree the most held-out split wins (test > dev > train);
   sources without splits are assigned 80/10/10 by a seeded hash. MAFALDA
   gold is always test.

## Decisions you may want to revisit

- Label mappings in `label_map.py` are editorial judgments.
- Source priority (`PRIORITY` in `combine.py`).
- Thresholds: `--dup-jaccard`, `--contain`, `--link-jaccard`.
- CoCoLoFa workers appear in several splits; split by `worker_id` if you
  want to test generalisation to new writers.

## Logic-LM datasets (`--logiclm path/to/Logic-LLM-main`)

Logic-LM never trains: it only evaluates on these, and its scripts never
read the train files. Here:

- FOLIO, ProofWriter, AR-LSAT train items: train, with 15% of each dataset's
  stories held out as dev for calibration (design doc 5.2.1).
- Their dev / test items (what Logic-LM reports on): always test, so the SOM
  never trains on them and results stay comparable with Logic-LM.
- Items about one story share a split. Different questions about one story
  are never treated as duplicates (AR-LSAT also repeats question wording
  with different options).
- LogicalDeduction: 294 of its 300 dev puzzles reappear in its train file,
  so train items whose puzzle is in dev/test are dropped (708 of 1,200).
- ProntoQA ships a dev set only (Logic-LM's test set), so it is test-only.
- `logiclm_split` keeps Logic-LM's own split, so results on exactly
  Logic-LM's test items can be reported separately.
- Text = premises + question. `premises`, `question`, `options`, `answer`
  and `reasoning_kind` (deductive / constraint) are kept for later stages.
  This copy of FOLIO has no gold formulas.

## Label inventory

`inventory.py` lists every fallacy label per dataset with a real example,
which labels the mapping merges, and the non-fallacy argument types:

```bash
python data_prep/inventory.py --all OUT/all.jsonl --md docs/fallacy_inventory.md
```
