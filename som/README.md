# som: the System One Model (option-scoring DeBERTa)

Encoder: the DeBERTa model code from Microsoft's repository, vendored in
`third_party/DeBERTa` (MIT). Training loop, option scoring, calibration and
metrics are in this folder.

## How it answers

Each task is a question plus candidate options, given as input:

```
[CLS] question [SEP] text [SEP] context [SEP] [OPT] name: description [OPT] ... [SEP]
```

All options are scored in one forward pass (one `[OPT]` state per option).
Single-choice tasks get a softmax and multi-label tasks a sigmoid per
option. Options are shuffled every training step, and evaluation reports how
much scores change when the order changes (`order_consistency`).

| task | kind | options |
|---|---|---|
| `argument` | single | argument (an argument or a reasoning task) / no argument (everything else) |
| `fallacy` | single | fallacy / no fallacy |
| `family` | multi | emotion, logic, credibility, soundness |
| `fallacy_type` | multi | 33 types (MAFALDA's 23 + extensions); each example only sees its source's own label set |
| `scheme` | single | 8 Walton schemes (EthiX) |

Edit questions and option descriptions in `tasks.py`. They are model input,
so retrain after changing them.

`predict.py` follows the decision order in design doc 5.5: request filter,
then argument?, then fallacy?, then family and type. Below `--threshold`
(default 0.95, provisional per 5.5.1) it returns `abstain` for the next stage.

## Run on Colab / Kaggle (T4 or better)

Clone your repository (private repositories need a token or an upload):

```bash
git clone https://github.com/pasharodideal/SOMLogic.git
```

```bash
cd SOMLogic && pip install -r som/requirements.txt
```

Upload the dataset folders (or put them on Drive), then combine them:

```bash
python data_prep/combine.py --mafalda MAFALDA-main --cocolofa cocolofa-main --logic logical-fallacy-main --smartypat Smarty-main --ethix EthiX-main --out combined
```

Optional "no argument" requests. Dolly 15k is CC BY-SA 3.0; check the URL
before relying on it:

```bash
wget https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl
```

First a short timing run, then the full run:

```bash
python -m som.train --clean combined/clean.jsonl --pretrained deberta-v3-base --dolly databricks-dolly-15k.jsonl --max-steps 200 --out runs/timing
```

```bash
python -m som.train --clean combined/clean.jsonl --pretrained deberta-v3-base --dolly databricks-dolly-15k.jsonl --epochs 3 --out /content/drive/MyDrive/som-base
```

Try it:

```bash
python -m som.predict --run /content/drive/MyDrive/som-base --text "Everyone I know uses it, so it must be safe."
```

Outputs in the run folder: `model.pt`, `config.json`, `spm.model`,
`som_meta.json` (tasks and calibration temperatures) and `report.json`
(dev/test metrics per task and per source: accuracy, macro-F1, false-alarm
rate by kind of negative, ECE before and after calibration, option-order
consistency, latency per example, peak GPU memory).

## Run on an Apple Silicon Mac

Uses the Mac's GPU through PyTorch's MPS backend, in full precision
(mixed precision is off by default on MPS). Start with the small model and
a timing run; unified memory is shared with the rest of the system.

```bash
python -m som.train --clean combined/clean.jsonl --pretrained deberta-v3-xsmall --dolly databricks-dolly-15k.jsonl --batch-size 8 --grad-accum 4 --max-len 384 --max-steps 50 --out runs/mac-timing
```

If an operation is not supported on MPS, PyTorch stops with an error naming
it. Setting `PYTORCH_ENABLE_MPS_FALLBACK=1` runs such operations on the CPU
instead (slower). `--device cpu` forces the CPU.

## Verified here (CPU, no GPU, no downloads)

- The vendored model code runs forward and backward on PyTorch 2.15.
- A full `--tiny` run (tiny untrained encoder, tokenizer trained on the
  data) goes through data, training, calibration, evaluation, saving and
  `predict`.
- On 32 examples, with options reshuffled every step, the loss falls from
  0.69 to 0.07, so the scoring head and losses do learn.

## Not verified (needs your GPU run)

- Loading the real `deberta-v3-base` checkpoint. huggingface.co is blocked
  here. The loader fails loudly if encoder weights are missing.
- MPS on Apple Silicon (not available here).
- fp16 on a T4. If the loss becomes NaN, rerun with `--amp off` or a lower `--lr`.
- Memory and speed of the defaults (batch 8 x accumulation 4, 512 tokens).
  The timing run shows seconds per step.
- Accuracy of any kind. Nothing has been trained on real weights yet.

## Fixes to the DeBERTa repository (applied in `backbone.py`)

1. `DeBERTa(pre_trained=...)` crashes on current PyTorch. Even when it runs,
   it loads only the top-level module's parameters and none of the layers'.
   Weights are loaded with `load_state_dict` instead, and missing keys are
   reported.
2. `pos_att_type` / `norm_rel_ebd` given as lists (as in Hugging Face
   `config.json`) crash the repo's `.lower()` call, so they are converted to
   `"a|b"` strings.

## Compromises and open points

- **Argument / no argument labels are inferred**, not annotated. Texts from
  argument and fallacy datasets count as "argument". Negatives are
  SmartyPat's 502 web sentences plus whatever you add (`--dolly`,
  `--no-argument-file`). A classifier needs both sides to learn the
  boundary, so without added negatives the model will tend to say
  "argument" for everything. Your idea of using requests such as "write a
  poem" covers the easy negatives. Non-argumentative statements (stories,
  descriptions, plain claims) are still thin; the arguments-and-debates
  texts would add more positives once downloaded.
- **Request filter** (`request_filter.py`): a rule-based first gate that only
  fires when fairly sure (request wording and no reasoning words). It is
  conservative, because a real argument filtered out is never checked.
- **Not built yet** (doc 5.4.2): patterns on the abstract form, and the
  translation add-on (form, slots, same concept).
- **FlashDeBERTa** is not used. Its weights are interchangeable with
  standard DeBERTa-v2/v3, but in version 0.0.9 its attention always calls
  the GPU kernel, even when set to "eager".
- Option descriptions in `tasks.py` and the label mappings in
  `data_prep/label_map.py` are editorial choices.
