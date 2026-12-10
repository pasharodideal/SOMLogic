"""Tasks the System One Model answers, as questions with candidate options.

The model reads the question, the text and the options, and scores every
option in one forward pass (one [OPT] marker per option). Options are input,
not fixed output units, so new options can be offered at inference time,
and option order is shuffled during training and checked at evaluation.

Descriptions are short on purpose: every option costs input tokens.
Edit freely; they are part of the model's input, so retrain after changes.
"""
from __future__ import annotations

TASKS = {
    # Positive = an argument OR a reasoning task (e.g. a logic puzzle with
    # given facts); everything else is non-reasoning / non-argument.
    "argument": dict(
        question="Does the text contain an argument or a reasoning task?",
        kind="single",
        options={
            "argument": "a conclusion backed by reasons, or a problem to reason out from given facts",
            "no argument": "request, story, description or claim with nothing to reason from",
        },
    ),
    "fallacy": dict(
        question="Does the reasoning in the text commit a fallacy?",
        kind="single",
        options={
            "fallacy": "a flaw that undermines support for the conclusion",
            "no fallacy": "no identifiable flaw in the reasoning",
        },
    ),
    "family": dict(
        question="Which kinds of fallacy does the text commit?",
        kind="multi",
        options={
            "emotion": "persuades through feelings instead of reasons",
            "logic": "the reasons do not support the conclusion",
            "credibility": "relies on or attacks a source, not the claim",
            "soundness": "a premise is false, though the inference may hold",
        },
    ),
    "fallacy_type": dict(
        question="Which fallacies does the text commit?",
        kind="multi",
        options={
            # MAFALDA level 2
            "appeal to positive emotion": "uses pleasant feelings as evidence",
            "appeal to anger": "uses outrage as evidence",
            "appeal to fear": "uses threat or fear as evidence",
            "appeal to pity": "uses sympathy as evidence",
            "appeal to ridicule": "mocks a claim instead of rebutting it",
            "appeal to worse problems": "dismisses an issue because worse ones exist",
            "causal oversimplification": "one cause given for a many-caused outcome",
            "circular reasoning": "the conclusion is assumed in a premise",
            "equivocation": "a word shifts meaning within the argument",
            "false analogy": "compares things alike only superficially",
            "false causality": "assumes causation from sequence or correlation",
            "false dilemma": "presents two options when more exist",
            "hasty generalization": "general conclusion from too few cases",
            "slippery slope": "assumes a chain of unlikely consequences",
            "straw man": "attacks a distorted version of a claim",
            "fallacy of division": "assumes parts share the whole's property",
            "ad hominem": "attacks the person instead of the claim",
            "ad populum": "true because many believe it",
            "appeal to (false) authority": "true because an unqualified authority says so",
            "appeal to nature": "good or true because it is natural",
            "appeal to tradition": "right because it has always been done",
            "guilt by association": "rejected because of whom it is linked to",
            "tu quoque": "dismissed because the critic is inconsistent",
            # extensions (see data_prep/label_map.py)
            "fallacy of composition": "assumes the whole shares the parts' property",
            "irrelevant argument": "reasons unrelated to the conclusion",
            "formal fallacy": "invalid logical form, e.g. affirming the consequent",
            "denying the antecedent": "if A then B; not A; so not B",
            "improper transposition": "reverses a conditional incorrectly",
            "accident": "applies a general rule to an exceptional case",
            "nominal fallacy": "takes a figurative expression literally",
            "contextomy": "quotes out of context to change meaning",
            "improper distribution or addition": "combines quantities or properties invalidly",
            "false premise": "rests on a premise that is false",
        },
    ),
    "scheme": dict(
        question="Which argument scheme does the text use?",
        kind="single",
        options={
            "argument from example": "supports a claim with a specific case",
            "argument from values": "appeals to a value or principle",
            "argument from positive consequences": "good outcomes would follow",
            "argument from cause to effect": "a cause will produce an effect",
            "argument from expert opinion": "an expert or source supports it",
            "argument from negative consequences": "bad outcomes would follow",
            "argument from alternatives": "another option is better or possible",
            "argument from analogy": "a similar case has a similar answer",
        },
    ),
}


def options_for(task: str, names=None):
    """(name, description) pairs; restrict to `names` if given (keeps order)."""
    opts = TASKS[task]["options"]
    names = list(opts) if names is None else [n for n in names if n in opts]
    return [(n, opts[n]) for n in names]
