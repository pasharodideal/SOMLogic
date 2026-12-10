"""Cheap first gate before the model: is this an instruction or request
with no argument and no reasoning task in it (e.g. "write a poem about
autumn")?

It only answers "request" when it is fairly sure; everything else goes to
the model's argument / no-argument task. Rules, not learning: extend the
word lists as you find misses. It is deliberately conservative, because a
real argument wrongly filtered out is never checked.
"""
from __future__ import annotations

import re

REQUEST_START = re.compile(
    r"^\s*(please\s+)?(can|could|would|will)?\s*(you\s+)?(please\s+)?"
    r"(write|compose|draft|create|generate|make|give|list|name|tell|show|translate|summari[sz]e|"
    r"rewrite|paraphrase|explain|describe|define|suggest|recommend|brainstorm|plan|design|draw|"
    r"code|implement|fix|convert|calculate|compute|find|help|what is|what are|who is|who was|"
    r"when did|when was|where is|how do i|how to)\b",
    re.I,
)
# Signs that the text contains reasoning, or asks for its reasoning to be judged
ARGUMENT_CUES = re.compile(
    r"\b(because|therefore|thus|hence|since|so that|it follows|which means|consequently|"
    r"premise|conclusion|valid|fallac|argument|proves?|implies|must be|if .{1,80} then|"
    # reasoning tasks count too (design decision: argument OR reasoning task)
    r"syllogism|deduce|infer|puzzle|riddle|logic(al)?|solve|if .{1,80}, (who|what|which|how|is|are|can|does))\b",
    re.I,
)


def is_plain_request(text: str) -> bool:
    t = " ".join(text.split())
    if len(t) > 400:  # long texts usually carry content worth checking
        return False
    return bool(REQUEST_START.search(t)) and not ARGUMENT_CUES.search(t)
