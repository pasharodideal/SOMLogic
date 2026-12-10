"""Map each source dataset's fallacy labels onto one shared taxonomy.

The base is MAFALDA's taxonomy (Helwe et al., NAACL 2024):
  level 0: fallacy / no fallacy
  level 1: emotion (pathos), logic (logos), credibility (ethos)
  level 2: 23 named fallacies

Labels that MAFALDA lacks are kept as extensions, and the *_EXT names are
marked so they can be filtered out. Every mapping here is an editorial
decision, not a fact from the sources; change it here and rerun.

Each mapped label is a Label(fine, level2, level1, inference_error):
  fine            most specific name kept (e.g. "reverse causation")
  level2          canonical MAFALDA-style name, or None if the source label
                  is only a coarse family (e.g. LOGIC "fallacy of credibility")
  level1          emotion | logic | credibility | soundness
  inference_error False for labels about false premises rather than bad
                  inference (Prover9/Z3 would call these arguments valid)
"""
from __future__ import annotations

from typing import NamedTuple, Optional


class Label(NamedTuple):
    fine: str
    level2: Optional[str]
    level1: str
    inference_error: bool = True


# MAFALDA level 2 -> level 1, copied from MAFALDA src/evaluate.py.
MAFALDA_L2_TO_L1 = {
    "appeal to positive emotion": "emotion",
    "appeal to anger": "emotion",
    "appeal to fear": "emotion",
    "appeal to pity": "emotion",
    "appeal to ridicule": "emotion",
    "appeal to worse problems": "emotion",
    "causal oversimplification": "logic",
    "circular reasoning": "logic",
    "equivocation": "logic",
    "false analogy": "logic",
    "false causality": "logic",
    "false dilemma": "logic",
    "hasty generalization": "logic",
    "slippery slope": "logic",
    "straw man": "logic",
    "fallacy of division": "logic",
    "ad hominem": "credibility",
    "ad populum": "credibility",
    "appeal to (false) authority": "credibility",
    "appeal to nature": "credibility",
    "appeal to tradition": "credibility",
    "guilt by association": "credibility",
    "tu quoque": "credibility",
}

# Extensions: fallacies some sources use that MAFALDA does not have.
EXT = {
    "fallacy of composition": "logic",
    "irrelevant argument": "logic",  # red herring
    "formal fallacy": "logic",  # affirming the consequent etc.
    "denying the antecedent": "logic",
    "improper transposition": "logic",
    "accident": "logic",
    "nominal fallacy": "logic",  # taking a figurative term literally
    "contextomy": "logic",  # quoting out of context
    "improper distribution or addition": "logic",
    "false premise": "soundness",
}


def _m(name: str, fine: Optional[str] = None) -> Label:
    if name in MAFALDA_L2_TO_L1:
        return Label(fine or name, name, MAFALDA_L2_TO_L1[name])
    if name in EXT:
        return Label(fine or name, name, EXT[name], EXT[name] != "soundness")
    raise KeyError(name)


NONE = "nothing"  # canonical "no fallacy"
DROP = "drop"  # annotation artefact: carries no information
UNMAPPED = "unmapped"  # a fallacy is present, but its type cannot be mapped

# Per source: raw label (lower-cased, whitespace-collapsed) -> Label | NONE | DROP
SOURCE_MAPS: dict[str, dict[str, object]] = {
    "mafalda": {
        **{k: _m(k) for k in MAFALDA_L2_TO_L1},
        "nothing": NONE,
        "to clean": DROP,  # annotator note left in the gold file
    },
    "cocolofa": {
        "appeal to authority": _m("appeal to (false) authority"),
        "appeal to majority": _m("ad populum"),
        "appeal to nature": _m("appeal to nature"),
        "appeal to tradition": _m("appeal to tradition"),
        "appeal to worse problems": _m("appeal to worse problems"),
        "false dilemma": _m("false dilemma"),
        "hasty generalization": _m("hasty generalization"),
        "slippery slope": _m("slippery slope"),
        "none": NONE,
    },
    "logic": {  # LOGIC-edu and LogicClimate (Jin et al. 2022); see their mappings.csv
        "faulty generalization": _m("hasty generalization", "faulty generalization"),
        "false causality": _m("false causality"),
        "circular reasoning": _m("circular reasoning"),
        "ad populum": _m("ad populum"),
        "ad hominem": _m("ad hominem"),
        "false dilemma": _m("false dilemma"),
        "equivocation": _m("equivocation"),
        "fallacy of extension": _m("straw man", "fallacy of extension"),
        "fallacy of relevance": _m("irrelevant argument", "fallacy of relevance"),
        "fallacy of logic": _m("formal fallacy", "fallacy of logic"),
        # coarse families only: keep level 1, no level 2
        "appeal to emotion": Label("appeal to emotion", None, "emotion"),
        "fallacy of credibility": Label("fallacy of credibility", None, "credibility"),
        # "intentionally wrong argument": no stable meaning, cannot be mapped
        "intentional": UNMAPPED,
        "miscellaneous": UNMAPPED,
    },
    "smartypat": {
        "false premise": _m("false premise"),
        "equivocation": _m("equivocation"),
        "false analogy": _m("false analogy"),
        "nominal fallacy": _m("nominal fallacy"),
        "contextomy": _m("contextomy"),
        "false cause": _m("false causality", "false cause"),
        "wrong direction": _m("false causality", "reverse causation"),
        "improper distribution or addition": _m("improper distribution or addition"),
        "begging the question": _m("circular reasoning", "begging the question"),
        "accident fallacy": _m("accident"),
        "inverse error": _m("denying the antecedent", "inverse error"),
        "improper transposition": _m("improper transposition"),
        "fallacy of composition": _m("fallacy of composition"),
        "false dilemma": _m("false dilemma"),
    },
}


def norm_raw(label: str) -> str:
    return " ".join(label.strip().lower().split())


def map_label(source: str, raw: str):
    """Return Label, NONE, DROP or UNMAPPED. Raises KeyError for an unknown label, so
    a new spelling in a source shows up as an error, not silently."""
    return SOURCE_MAPS[source][norm_raw(raw)]
