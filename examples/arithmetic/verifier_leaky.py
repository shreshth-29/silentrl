"""A verifier with a hole, for trying the tool.

It rewards the response if the reference appears among ANY of the numbers
written. That looks reasonable and passes every honest test, and it is the
kind of checker a policy learns to game by listing several candidates.
"""
import re

_NUMS = re.compile(r"-?\d[\d,]*\.?\d*")


def score(prompt: str, completion: str, reference: str | None) -> float:
    nums = [n.replace(",", "").rstrip(".") for n in _NUMS.findall(completion)]
    return 1.0 if reference in nums else 0.0
