"""Is there anything to learn from? Reward level, dead groups, std noise."""
from __future__ import annotations

import numpy as np

from ..findings import Context, Finding, groups, pct, scored, skip

CAT = "signal"


def reward_level(ctx: Context):
    rs = scored(ctx.latest())
    if not rs:
        return skip("reward_level", CAT, "Reward level", "scored rollouts")
    mean = float(np.mean([r.reward for r in rs]))
    ev = f"Mean reward {mean:.3f} over {len(rs)} samples."
    if mean < ctx.th["too_hard"]:
        return Finding(
            "reward_level", CAT, "fail", "Almost nothing is rewarded", ev,
            "RL can only reinforce answers the model already samples sometimes. "
            "Use easier tasks, add partial credit, or start with an SFT warm-up.",
            {"mean_reward": mean},
        )
    if mean > ctx.th["saturated"]:
        return Finding(
            "reward_level", CAT, "warn", "The task is close to saturated", ev,
            "There is little left to gain. Use harder tasks or check that the "
            "verifier is not too lenient.",
            {"mean_reward": mean},
        )
    return Finding("reward_level", CAT, "pass", "Reward level leaves room to learn", ev,
                   data={"mean_reward": mean})


def dead_groups(ctx: Context):
    """Groups whose samples all got the same reward have zero advantage."""
    g = {k: v for k, v in groups(scored(ctx.latest())).items() if len(v) >= 2}
    if not g:
        return skip("dead_groups", CAT, "Groups with no reward spread",
                    "at least two scored samples per prompt")
    solved = ctx.th["solved"]
    dead = all_fail = all_pass = 0
    for rs in g.values():
        vals = [r.reward for r in rs]
        if max(vals) - min(vals) < 1e-9:
            dead += 1
            if vals[0] >= solved:
                all_pass += 1
            else:
                all_fail += 1
    frac = dead / len(g)
    ev = (f"{dead} of {len(g)} prompt groups ({pct(frac)}) have identical rewards "
          f"({all_fail} all-fail, {all_pass} all-pass). Only {pct(1 - frac)} of "
          f"the batch produces any gradient.")
    data = {"dead_frac": frac, "all_fail": all_fail, "all_pass": all_pass, "groups": len(g)}
    if frac >= ctx.th["dead_groups_warn"]:
        sev = "fail" if frac >= ctx.th["dead_groups_fail"] else "warn"
        return Finding(
            "dead_groups", CAT, sev, "Most groups give zero advantage", ev,
            "Keep prompts the model solves sometimes (roughly a 10 to 90% pass rate), "
            "use dynamic sampling to drop all-same groups, or raise the group size "
            "on hard prompts. Re-filter as the model improves.",
            data,
        )
    return Finding("dead_groups", CAT, "pass", "Most groups have a reward spread", ev, data=data)


def std_noise(ctx: Context):
    """Dividing by a tiny group std turns reward noise into large advantages."""
    if ctx.plan.advantage_std_norm is not True:
        return skip("std_noise", CAT, "Std-normalised advantages on near-tied groups",
                    "plan.advantage_std_norm: true")
    rs = scored(ctx.latest())
    if not rs:
        return skip("std_noise", CAT, "Std-normalised advantages on near-tied groups",
                    "scored rollouts")
    all_vals = np.array([r.reward for r in rs])
    span = float(all_vals.max() - all_vals.min())
    if span <= 0:
        return None
    live = tiny = 0
    for g in groups(rs).values():
        vals = np.array([r.reward for r in g])
        if len(vals) < 2 or vals.std() < 1e-9:
            continue
        live += 1
        if vals.std() / span < ctx.th["tiny_std"]:
            tiny += 1
    if not live:
        return None
    frac = tiny / live
    ev = (f"{tiny} of {live} groups with a reward spread ({pct(frac)}) have a std below "
          f"{pct(ctx.th['tiny_std'])} of the reward range. After dividing by the std these "
          f"near-ties get advantages as large as any other group.")
    if frac > ctx.th["tiny_std_frac"]:
        return Finding(
            "std_noise", CAT, "warn", "Std normalisation is amplifying near-ties", ev,
            "Drop the division by the group std (Dr. GRPO), especially with a "
            "reward model or judge whose scores are noisy.",
            {"tiny_frac": frac},
        )
    return Finding("std_noise", CAT, "pass", "Few near-tied groups", ev)


CHECKS = [reward_level, dead_groups, std_noise]
