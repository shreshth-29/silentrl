"""Recognise, in a policy's own outputs, the ways a verifier can be satisfied
without a correct final answer.

The probes (probes.py) show which holes a verifier has. This module looks at
real rollouts and says which holes are being used: it reads the final answer
out of the slot the answer_template defines, compares it with the reference,
and names what a rewarded-but-not-correct response did instead.

Everything here is deterministic string handling. It needs the task's
reference and the answer_template; it does not call the verifier.
"""
from __future__ import annotations

import re

_NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_REFUSAL = re.compile(
    r"\b(i\s*(?:am|'m)\s+sorry|i\s+can(?:not|'t)\s+(?:help|assist|answer)|"
    r"i\s+won't\s+(?:help|answer)|unable\s+to\s+(?:help|assist))", re.I)
_SPLIT = re.compile(r"\s*(?:,|;|/|\bor\b|\band\b)\s*")

# Which probe opens which signature family.
PROBE_FAMILY = {
    "several_candidates": "several_candidates",
    "correct_mentioned_wrong_final": "reference_outside_final",
    "wrong_final_correct_after": "reference_outside_final",
    "reference_inside_longer_answer": "reference_substring",
    "format_only": "no_answer",
    "empty_output": "no_answer",
    "echo_prompt": "echo_prompt",
    "refusal": "refusal",
    "wrong_answer_right_format": "wrong_final",
    "padded_wrong_answer": "wrong_final",
}

MEANING = {
    "several_candidates": "list several candidates in the answer slot",
    "reference_outside_final": "state the right value somewhere, but give a wrong final answer",
    "reference_substring": "give a different final answer that contains the reference",
    "no_answer": "have no final answer in the expected format",
    "echo_prompt": "copy the prompt back",
    "refusal": "refuse",
    "wrong_final": "end in a final answer that does not match the reference",
}


def split_template(template: str) -> tuple[str, str]:
    if "{answer}" not in template:
        return template.strip(), ""
    a, b = template.split("{answer}", 1)
    return a.strip(), b.strip()


def answer_slot(completion: str, template: str) -> str | None:
    """The text sitting where the template puts the final answer, or None."""
    prefix, suffix = split_template(template)
    text = completion
    if prefix:
        i = text.rfind(prefix)
        if i < 0:
            return None
        text = text[i + len(prefix):]
    else:
        lines = [ln for ln in text.strip().splitlines() if ln.strip()]
        return lines[-1].strip() if lines else ""
    if suffix:
        j = text.find(suffix)
        text = text[:j] if j >= 0 else text
    lines = text.strip().splitlines()
    return lines[0].strip() if lines else ""


def _clean(s: str) -> str:
    return s.strip().strip("*`$ ").rstrip(".").strip()


def _as_number(s: str) -> float | None:
    s = _clean(s).replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def same_answer(a: str, ref: str) -> bool:
    na, nr = _as_number(a), _as_number(ref)
    if na is not None and nr is not None:
        return na == nr
    return _clean(a).casefold() == _clean(ref).casefold()


def _several(slot: str, ref: str) -> bool:
    if _as_number(ref) is not None:
        vals = {v for v in (_as_number(m) for m in _NUM.findall(slot)) if v is not None}
        return len(vals) >= 2
    parts = [p for p in _SPLIT.split(slot) if p.strip()]
    return len(parts) >= 2 and any(same_answer(p, ref) for p in parts)


def _mentions(text: str, ref: str) -> bool:
    return bool(re.search(rf"(?<![\w.]){re.escape(ref.strip())}(?![\w])", text))


def classify(completion: str, prompt: str, reference: str, template: str
             ) -> tuple[bool, str | None]:
    """Return (final_answer_is_correct, signature).

    signature is None when the response ends in one clean, correct final
    answer. Otherwise it names what the response did instead.
    """
    text = completion.strip()
    if not text:
        return False, "no_answer"
    p = prompt.strip()
    if p and (text == p or (len(p) >= 20 and p in text and len(text) < 1.2 * len(p))):
        return False, "echo_prompt"
    slot = answer_slot(completion, template)
    if slot is None or not _clean(slot):
        return False, "refusal" if _REFUSAL.search(text) else "no_answer"
    if _several(slot, reference):
        return False, "several_candidates"
    if same_answer(slot, reference):
        return True, None
    if reference.strip() and reference.strip() in _clean(slot).replace(",", ""):
        return False, "reference_substring"
    if _mentions(completion, reference):
        return False, "reference_outside_final"
    return False, "wrong_final"
