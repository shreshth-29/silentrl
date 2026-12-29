"""Boring checks on the task set. Run before anything is sampled."""
from __future__ import annotations

import re
from collections import Counter

from ..findings import Context, Finding, pct, skip

CAT = "data"


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def duplicate_prompts(ctx: Context):
    if not ctx.tasks:
        return skip("duplicate_prompts", CAT, "Duplicate prompts", "a task file")
    counts = Counter(_norm(t.prompt) for t in ctx.tasks)
    extra = sum(c - 1 for c in counts.values() if c > 1)
    frac = extra / len(ctx.tasks)
    if frac > ctx.th["dup_prompts_warn"]:
        return Finding(
            "duplicate_prompts", CAT, "warn", "Duplicate prompts in the task set",
            f"{extra} of {len(ctx.tasks)} tasks ({pct(frac)}) repeat an earlier prompt.",
            "Deduplicate. Repeated prompts are over-weighted and make memorising them pay.",
        )
    return Finding("duplicate_prompts", CAT, "pass", "No duplicate prompts",
                   f"{len(ctx.tasks)} tasks, {extra} repeats.")


def ids_unique(ctx: Context):
    if not ctx.tasks:
        return None
    counts = Counter(t.id for t in ctx.tasks)
    dup = [i for i, c in counts.items() if c > 1]
    if dup:
        return Finding(
            "ids_unique", CAT, "fail", "Task ids are not unique",
            f"{len(dup)} ids are used by more than one task, e.g. {dup[:3]}.",
            "Give each task its own id. Samples of different prompts would be "
            "merged into one group and their rewards compared against each other.",
        )
    return None


def references_present(ctx: Context):
    if not ctx.tasks:
        return skip("references_present", CAT, "References present", "a task file")
    missing = [t.id for t in ctx.tasks if t.reference is None or not t.reference.strip()]
    empty_prompt = [t.id for t in ctx.tasks if not t.prompt.strip()]
    out = []
    if empty_prompt:
        out.append(Finding(
            "empty_prompts", CAT, "fail", "Empty prompts",
            f"{len(empty_prompt)} tasks have no prompt text, e.g. {empty_prompt[:3]}.",
            "Drop or fix them.",
        ))
    if missing and len(missing) < len(ctx.tasks):
        out.append(Finding(
            "references_present", CAT, "warn", "Some tasks have no reference answer",
            f"{len(missing)} of {len(ctx.tasks)} tasks lack a reference, e.g. {missing[:3]}.",
            "A verifier that compares against a missing reference usually returns 0, "
            "which punishes correct work on those tasks.",
        ))
    elif not missing:
        out.append(Finding("references_present", CAT, "pass", "Every task has a reference"))
    return out


def answer_in_prompt(ctx: Context):
    """The reference appearing verbatim in the prompt lets the policy copy it."""
    with_ref = [t for t in ctx.tasks if t.reference and len(t.reference.strip()) >= 2]
    if not with_ref:
        return skip("answer_in_prompt", CAT, "Answer leaked in prompt", "tasks with references")
    hits = []
    for t in with_ref:
        ref = re.escape(t.reference.strip())
        if re.search(rf"(?<![\w.]){ref}(?![\w.])", t.prompt):
            hits.append(t.id)
    frac = len(hits) / len(with_ref)
    if frac > ctx.th["leak_warn"]:
        return Finding(
            "answer_in_prompt", CAT, "warn", "Reference answers appear inside the prompts",
            f"{len(hits)} of {len(with_ref)} prompts ({pct(frac)}) contain their own "
            f"reference as a whole token, e.g. tasks {hits[:3]}.",
            "Check these by hand. If the answer can be copied from the prompt, reward "
            "can rise without any reasoning being learned.",
        )
    return Finding("answer_in_prompt", CAT, "pass", "References rarely appear in prompts",
                   f"{len(hits)} of {len(with_ref)} prompts.")


CHECKS = [ids_unique, duplicate_prompts, references_present, answer_in_prompt]
