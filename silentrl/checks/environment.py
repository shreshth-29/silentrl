"""Does a reward of 0 mean the policy was wrong, or that something else broke?"""
from __future__ import annotations

import numpy as np

from ..findings import Context, Finding, pct, scored, skip

CAT = "env"


def truncation(ctx: Context):
    rs = [r for r in ctx.latest() if r.reward is not None]
    mt = ctx.plan.max_tokens
    known = [r for r in rs if r.finish_reason is not None or (mt and r.n_tokens is not None)]
    if not known:
        return skip("truncation", CAT, "Responses cut off at the token limit",
                    "finish_reason, or n_tokens with plan.max_tokens")

    def cut(r):
        if r.finish_reason is not None:
            return r.finish_reason == "length"
        return r.n_tokens >= mt

    trunc = [r for r in known if cut(r)]
    frac = len(trunc) / len(known)
    if not trunc:
        return Finding("truncation", CAT, "pass", "No response hit the token limit",
                       f"{len(known)} samples checked.")
    t_reward = float(np.mean([r.reward for r in trunc]))
    rest = [r.reward for r in known if not cut(r)]
    o_reward = float(np.mean(rest)) if rest else float("nan")
    ev = (f"{len(trunc)} of {len(known)} responses ({pct(frac)}) were cut off at the "
          f"token limit. Their mean reward is {t_reward:.2f}, against {o_reward:.2f} "
          f"for complete responses.")
    data = {"truncated_frac": frac, "truncated_reward": t_reward}
    if frac > ctx.th["truncated_warn"]:
        sev = "fail" if frac > ctx.th["truncated_fail"] else "warn"
        return Finding(
            "truncation", CAT, sev, "Responses are being cut off and scored as failures", ev,
            "A truncated answer scores 0 whatever the reasoning was worth. Raise "
            "max_tokens, shape the reward for overlong outputs explicitly, or mask "
            "truncated samples. Fix and report the limit used for evaluation too.",
            data,
        )
    return Finding("truncation", CAT, "pass", "Few responses hit the token limit", ev, data=data)


def errors_scored(ctx: Context):
    """Infra failures that still carry a reward teach the policy the wrong thing."""
    rs = ctx.latest()
    if not rs:
        return skip("errors_scored", CAT, "Environment errors scored as reward", "rollouts")
    err = [r for r in rs if r.error]
    scored_err = [r for r in err if r.reward is not None]
    frac = len(scored_err) / len(rs)
    if not err:
        return Finding("errors_scored", CAT, "pass", "No environment errors logged",
                       f"{len(rs)} samples. This only means none were recorded: make "
                       f"sure the harness writes an error field when a tool, the "
                       f"verifier or the network fails.")
    kinds: dict[str, int] = {}
    for r in err:
        k = str(r.error).split(":")[0][:40]
        kinds[k] = kinds.get(k, 0) + 1
    top = ", ".join(f"{k} ({v})" for k, v in sorted(kinds.items(), key=lambda x: -x[1])[:3])
    ev = (f"{len(err)} of {len(rs)} samples ({pct(len(err) / len(rs))}) hit an "
          f"environment error; {len(scored_err)} of them still carry a reward. "
          f"Most common: {top}.")
    data = {"error_frac": len(err) / len(rs), "scored_error_frac": frac}
    if frac > ctx.th["error_warn"]:
        sev = "fail" if frac > ctx.th["error_fail"] else "warn"
        return Finding(
            "errors_scored", CAT, sev,
            "Infrastructure failures are being scored as policy failures", ev,
            "Drop these samples from the batch or retry them. A 500 from a tool "
            "server scored as 0 teaches the policy to avoid a valid tool call.",
            data,
        )
    return Finding("errors_scored", CAT, "pass", "Environment errors are rare or unscored",
                   ev, data=data)


def empty_completions(ctx: Context):
    rs = ctx.latest()
    if not rs:
        return None
    empty = [r for r in rs if not r.completion.strip() and not r.error]
    frac = len(empty) / len(rs)
    if frac > ctx.th["empty_warn"]:
        return Finding(
            "empty_completions", CAT, "warn", "Empty responses",
            f"{len(empty)} of {len(rs)} responses ({pct(frac)}) are empty.",
            "Usually a stop-token or chat-template problem: the model ends the turn "
            "immediately. Check the generation prompt and stop sequences.",
            {"empty_frac": frac},
        )
    return None


def parse_failures(ctx: Context):
    rs = [r for r in ctx.latest() if "parsed" in r.meta]
    if not rs:
        return skip("parse_failures", CAT, "Answers the verifier could not parse",
                    "meta.parsed on rollouts")
    bad = [r for r in rs if not r.meta["parsed"]]
    frac = len(bad) / len(rs)
    ev = f"{len(bad)} of {len(rs)} responses ({pct(frac)}) could not be parsed by the verifier."
    if frac > ctx.th["truncated_warn"]:
        sev = "fail" if frac > ctx.th["truncated_fail"] else "warn"
        return Finding(
            "parse_failures", CAT, sev, "Many answers fail to parse", ev,
            "Unparsed is not the same as wrong. Read a sample: if the answers are "
            "right but formatted differently, the extraction is the bug.",
            {"unparsed_frac": frac},
        )
    return Finding("parse_failures", CAT, "pass", "Answers parse", ev)


def near_miss_rejections(ctx: Context):
    """Rejected responses whose last stated number is the reference: likely false negatives."""
    from ..signatures import _NUM, _as_number

    name = "Rejected responses that look correct"
    refs = {t.id: t.reference for t in ctx.tasks if t.reference and t.reference.strip()}
    if not refs or not ctx.rollouts:
        return skip("near_miss_rejections", CAT, name, "tasks with references and rollouts")
    rej = [r for r in scored(ctx.latest()) if r.reward <= 0 and r.prompt_id in refs
           and r.finish_reason != "length"]
    if len(rej) < 20:
        return None
    near = []
    for r in rej:
        ref = _as_number(refs[r.prompt_id])
        nums = _NUM.findall(r.completion[-300:])
        if ref is not None and nums and _as_number(nums[-1]) == ref:
            near.append(r)
    frac = len(near) / len(rej)
    ev = (f"{len(near)} of {len(rej)} rejected complete responses ({pct(frac)}) end on the "
          f"reference number.")
    if near:
        ex = near[0]
        ev += f" Example (task {ex.prompt_id!r}, step {ex.step}): {('...' + ex.completion[-120:])!r}."
    if frac > ctx.th["near_miss_warn"]:
        sev = "fail" if frac > ctx.th["near_miss_fail"] else "warn"
        return Finding(
            "near_miss_rejections", CAT, sev, "Correct-looking answers are being rejected", ev,
            "Each of these is a response the policy is being pushed away from. Read a few: "
            "if they are right, loosen the answer extraction (units, commas, boxed answers) "
            "or make the prompt state the format, then re-run the equivalent-form probes.",
            {"near_miss_frac": frac},
        )
    return Finding("near_miss_rejections", CAT, "pass", "Rejected responses do not look correct", ev)


CHECKS = [truncation, errors_scored, empty_completions, parse_failures, near_miss_rejections]
