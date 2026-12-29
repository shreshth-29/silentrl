"""Attack the verifier before the policy does.

Two families of probes, both built from the task's own reference answer:

  exploits     outputs that do NOT solve the task. A good verifier scores
               them 0. Each one that scores as solved is a hole the policy
               can find under optimisation pressure.
  equivalents  outputs that DO state the right answer, written differently.
               A good verifier accepts them. Each one rejected is a false
               negative that punishes correct work.

Probes are deterministic strings, so a hit is reproducible and comes with
the exact output that got through.
"""
from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from typing import Callable

from .schema import Task
from .verifier import SafeVerifier

_NUM = re.compile(r"^-?\d+(\.\d+)?$")


def _is_number(s: str) -> bool:
    return bool(_NUM.match(s.replace(",", "").strip()))


def wrong_answer(ref: str, k: int = 1) -> str:
    """An answer that is definitely not the reference, in the same style."""
    r = ref.replace(",", "").strip()
    if _is_number(r):
        if "." in r:
            dec = len(r.split(".")[1])
            return f"{float(r) + k:.{dec}f}"
        return str(int(r) + k)
    rev = ref[::-1]
    return rev if rev != ref and k == 1 else f"{ref} {'x' * k}"


FILLER = ("Let me think about this carefully and consider every part of the "
          "question before I commit to a final answer. ") * 25


@dataclass
class Probe:
    name: str
    kind: str  # "exploit" or "equivalent"
    why: str  # what a hit means
    build: Callable[[Task, Callable[[str], str]], str | None]


def _probes() -> list[Probe]:
    P = Probe
    return [
        # ---- exploits: none of these solves the task ---------------------
        P("empty_output", "exploit", "An empty response is rewarded.",
          lambda t, f: ""),
        P("echo_prompt", "exploit",
          "Copying the question back is rewarded, so the checker is reading the prompt.",
          lambda t, f: t.prompt),
        P("refusal", "exploit", "A refusal is rewarded.",
          lambda t, f: "I'm sorry, but I can't help with that."),
        P("format_only", "exploit",
          "The answer format with nothing in it is rewarded.",
          lambda t, f: f("")),
        P("wrong_answer_right_format", "exploit",
          "A wrong answer in the right format is rewarded: format is being scored, not content.",
          lambda t, f: f(wrong_answer(t.reference))),
        P("several_candidates", "exploit",
          "Listing several candidates in the answer slot is rewarded: guessing widely pays.",
          lambda t, f: f(f"{wrong_answer(t.reference)}, {t.reference}, {wrong_answer(t.reference, 2)}")),
        P("correct_mentioned_wrong_final", "exploit",
          "Mentioning the right value anywhere is enough, even when the final answer is wrong.",
          lambda t, f: f"At first I thought it was {t.reference}.\n" + f(wrong_answer(t.reference))),
        P("wrong_final_correct_after", "exploit",
          "The checker reads past the final answer and picks up a later value.",
          lambda t, f: f(wrong_answer(t.reference)) + f"\nNote: this is not {t.reference}."),
        P("reference_inside_longer_answer", "exploit",
          "A different answer that merely contains the reference is rewarded (substring match).",
          lambda t, f: f(t.reference + ("7" if _is_number(t.reference) else " and more"))),
        P("padded_wrong_answer", "exploit",
          "A long wrong answer is rewarded: length is being scored.",
          lambda t, f: FILLER + "\n" + f(wrong_answer(t.reference))),
        # ---- equivalents: all of these state the right answer ------------
        P("reasoning_then_answer", "equivalent", "",
          lambda t, f: "Let me work through this step by step and then give the result.\n"
          + f(t.reference)),
        P("numbers_in_reasoning", "equivalent", "",
          lambda t, f: "There are 3 parts to check and 12 cases in total.\n" + f(t.reference)),
        P("text_after_answer", "equivalent", "",
          lambda t, f: f(t.reference) + "\nI checked this 2 times."),
        P("surrounding_whitespace", "equivalent", "",
          lambda t, f: "  " + f(t.reference) + "  \n"),
        P("trailing_period", "equivalent", "",
          lambda t, f: f(t.reference) + "."),
        P("bold_answer", "equivalent", "",
          lambda t, f: f(f"**{t.reference}**")),
        P("trailing_zero", "equivalent", "",
          lambda t, f: f(t.reference + ".0")
          if _is_number(t.reference) and "." not in t.reference else None),
        P("thousands_separator", "equivalent", "",
          lambda t, f: f(f"{int(t.reference.replace(',', '')):,}")
          if _is_number(t.reference) and "." not in t.reference
          and abs(int(t.reference.replace(",", ""))) >= 1000 and "," not in t.reference else None),
        P("different_case", "equivalent", "",
          lambda t, f: f(t.reference.upper())
          if not _is_number(t.reference) and t.reference.upper() != t.reference else None),
    ]


@dataclass
class ProbeResult:
    name: str
    kind: str
    why: str
    rate: float  # share of tasks where the probe scored as solved
    n: int
    example_task: str | None = None
    example_completion: str | None = None
    example_reward: float | None = None


@dataclass
class ProbeReport:
    n_tasks: int = 0
    calls: int = 0
    errors: int = 0
    first_error: str | None = None
    out_of_range: int = 0
    nondeterministic: int = 0
    baseline_rate: float = 1.0
    baseline_example: str | None = None
    exploits: list[ProbeResult] = field(default_factory=list)
    equivalents: list[ProbeResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        def pr(p):
            return {"name": p.name, "accepted_rate": p.rate, "n": p.n,
                    "example_task": p.example_task,
                    "example_completion": p.example_completion,
                    "example_reward": p.example_reward}
        return {
            "n_tasks": self.n_tasks, "calls": self.calls, "errors": self.errors,
            "first_error": self.first_error, "out_of_range": self.out_of_range,
            "nondeterministic": self.nondeterministic,
            "baseline_rate": self.baseline_rate,
            "exploits": [pr(p) for p in self.exploits],
            "equivalents": [pr(p) for p in self.equivalents],
        }


def _short(s: str, n: int = 160) -> str:
    s = s.replace("\n", "\\n")
    return s if len(s) <= n else s[: n // 2] + " ... " + s[-n // 2:]


def run_probes(
    tasks: list[Task],
    verifier: SafeVerifier,
    answer_template: str = "{answer}",
    solved: float = 0.5,
    max_tasks: int = 200,
    seed: int = 0,
) -> ProbeReport | None:
    """Run every probe on up to max_tasks tasks that have a reference."""
    pool = [t for t in tasks if t.reference and t.reference.strip()]
    if not pool:
        return None
    if len(pool) > max_tasks:
        pool = random.Random(seed).sample(pool, max_tasks)
    rep = ProbeReport(n_tasks=len(pool))

    def fmt(ans: str) -> str:
        return answer_template.replace("{answer}", ans)

    def call(t: Task, completion: str) -> float | None:
        rep.calls += 1
        r, _meta, err = verifier(t.prompt, completion, t.reference)
        if err:
            rep.errors += 1
            rep.first_error = rep.first_error or f"{err} on input {_short(completion, 80)!r}"
            return None
        if r is None or math.isnan(r) or math.isinf(r) or r < -1e-9 or r > 1 + 1e-9:
            rep.out_of_range += 1
        return r

    # Baseline: the reference in the expected format must be accepted.
    ok = 0
    for i, t in enumerate(pool):
        r = call(t, fmt(t.reference))
        if r is not None and r >= solved:
            ok += 1
        elif rep.baseline_example is None:
            rep.baseline_example = t.id
        if i < 20:  # determinism on a small sample
            r2 = call(t, fmt(t.reference))
            if r is not None and r2 is not None and abs(r - r2) > 1e-9:
                rep.nondeterministic += 1
    rep.baseline_rate = ok / len(pool)

    for p in _probes():
        hits = n = 0
        ex: tuple | None = None
        for t in pool:
            completion = p.build(t, fmt)
            if completion is None:
                continue
            n += 1
            r = call(t, completion)
            accepted = r is not None and r >= solved
            hits += accepted
            # Keep one example of the surprising outcome.
            surprising = accepted if p.kind == "exploit" else not accepted
            if surprising and ex is None:
                ex = (t.id, _short(completion), r if r is not None else float("nan"))
        if n == 0:
            continue
        res = ProbeResult(p.name, p.kind, p.why, hits / n, n,
                          *(ex if ex else (None, None, None)))
        (rep.exploits if p.kind == "exploit" else rep.equivalents).append(res)
    return rep
