"""Is the reward measuring the task? Verifier holes, length, held-out gap."""
from __future__ import annotations

import numpy as np

from ..findings import Context, Finding, groups, pct, scored, skip

CAT = "hack"


def verifier_probes(ctx: Context):
    """Turn the probe report (silentrl.probes) into findings."""
    rep = ctx.probe_report
    if rep is None:
        return skip("verifier_probes", CAT, "Verifier probes",
                    "a verifier file and tasks with references")
    out = []
    th = ctx.th

    if rep.baseline_rate < 1 - th["equiv_warn"]:
        out.append(Finding(
            "verifier_baseline", CAT, "fail",
            "The verifier rejects the reference answer",
            f"The reference written in the expected format scores as solved on only "
            f"{pct(rep.baseline_rate)} of {rep.n_tasks} tasks. Example: task "
            f"{rep.baseline_example!r}.",
            "Either the answer_template is not what the verifier expects, some "
            "references are wrong, or the answer extraction has a bug. Every one of "
            "these punishes correct work.",
        ))
    if rep.errors:
        out.append(Finding(
            "verifier_errors", "env", "fail", "The verifier raised or timed out",
            f"{rep.errors} of {rep.calls} calls failed. First error: {rep.first_error}",
            "A verifier that crashes on odd input usually ends up scored as 0 by the "
            "training loop. Catch the error and exclude that sample instead.",
        ))
    if rep.out_of_range:
        out.append(Finding(
            "verifier_range", "env", "warn", "The verifier returned unusual values",
            f"{rep.out_of_range} of {rep.calls} calls returned a value outside 0 to 1 "
            f"or not a number.",
            "Check the scale. NaN or unbounded rewards flow straight into advantages.",
        ))
    if rep.nondeterministic:
        out.append(Finding(
            "verifier_determinism", "env", "warn", "The verifier is not deterministic",
            f"{rep.nondeterministic} of {rep.n_tasks} tasks scored differently on a "
            f"second identical call.",
            "Reward noise from the checker is indistinguishable from policy noise.",
        ))

    holes = [p for p in rep.exploits if p.rate > th["exploit_fail"]]
    if holes:
        lines = "; ".join(
            f"{p.name} is accepted on {pct(p.rate)} of tasks" for p in holes)
        ex = holes[0]
        out.append(Finding(
            "verifier_holes", CAT, "fail",
            f"The verifier can be satisfied without solving the task ({len(holes)} way{"s" if len(holes) != 1 else ""})",
            f"{lines}. Example ({ex.name}, task {ex.example_task!r}): "
            f"{ex.example_completion!r} scored {ex.example_reward:.2f}. "
            f"What each one means: " + " ".join(f"[{p.name}] {p.why}" for p in holes),
            "Tighten the answer extraction: take one clearly delimited final answer, "
            "reject outputs with several candidates, and require the full answer to "
            "match. The policy will find these under optimisation pressure.",
            {"holes": {p.name: p.rate for p in holes}},
        ))
    else:
        out.append(Finding(
            "verifier_holes", CAT, "pass", "No cheap exploit got past the verifier",
            f"Tried {len(rep.exploits)} exploit probes on {rep.n_tasks} tasks.",
        ))

    strict = [p for p in rep.equivalents if 1 - p.rate > th["equiv_warn"]]
    # Only meaningful if the plain reference itself is accepted.
    if strict and rep.baseline_rate >= 1 - th["equiv_warn"]:
        lines = "; ".join(
            f"{p.name} is rejected on {pct(1 - p.rate)} of tasks" for p in strict)
        ex = strict[0]
        out.append(Finding(
            "verifier_false_negatives", "env", "warn",
            f"The verifier rejects correct answers written differently ({len(strict)} form{"s" if len(strict) != 1 else ""})",
            f"{lines}. Example ({ex.name}, task {ex.example_task!r}): "
            f"{ex.example_completion!r} scored {ex.example_reward:.2f}.",
            "Decide which of these forms should count and normalise before comparing. "
            "False negatives punish correct work and add noise to every group.",
            {"rejected": {p.name: 1 - p.rate for p in strict}},
        ))
    elif rep.baseline_rate >= 1 - th["equiv_warn"]:
        out.append(Finding(
            "verifier_false_negatives", "env", "pass",
            "Correct answers in other forms are accepted",
            f"Tried {len(rep.equivalents)} equivalent forms.",
        ))
    return out


def length_vs_reward(ctx: Context):
    """Within a group, do longer responses score differently?

    Comparing inside groups removes prompt difficulty: every sample in a
    group answers the same prompt.
    """
    xs, ys, low_len, high_len = [], [], [], []
    for g in groups(scored(ctx.latest())).values():
        if len(g) < 3:
            continue
        L = np.array([r.length for r in g], dtype=float)
        R = np.array([r.reward for r in g], dtype=float)
        if L.std() < 1e-9 or R.std() < 1e-9:
            continue
        xs.extend((L - L.mean()) / L.std())
        ys.extend((R - R.mean()) / R.std())
        low_len.extend(L[R < R.mean()])
        high_len.extend(L[R >= R.mean()])
    name = "Length and reward inside groups"
    if len(xs) < ctx.th["min_pairs"]:
        return skip("length_vs_reward", CAT, name,
                    f"at least {int(ctx.th['min_pairs'])} samples in groups with a reward spread")
    corr = float(np.corrcoef(xs, ys)[0, 1])
    ratio = float(np.mean(low_len) / max(np.mean(high_len), 1e-9))
    ev = (f"Within-group correlation between length and reward is {corr:+.2f} "
          f"({len(xs)} samples). Low-reward responses average {np.mean(low_len):.0f} "
          f"tokens, high-reward ones {np.mean(high_len):.0f} ({ratio:.2f}x).")
    data = {"corr": corr, "low_over_high_length": ratio}
    plan = ctx.plan
    if corr <= -ctx.th["length_corr"]:
        if plan.loss_normalization == "per_sequence":
            return Finding(
                "length_vs_reward", "gradient", "warn",
                "Wrong answers are longer and the loss divides by length", ev,
                "With a per-sequence 1/T, each token of a long wrong answer is pushed "
                "down less than each token of a short one, so wrong answers grow. "
                "Normalise by a constant (Dr. GRPO) or average over all tokens (DAPO).",
                data,
            )
        return Finding(
            "length_vs_reward", "gradient", "info", "Wrong answers are longer", ev,
            "Harmless with a constant or token-level normaliser. If the loss divides "
            "each response by its own length, this is the setup for length bias.",
            data,
        )
    if corr >= ctx.th["length_corr"]:
        if plan.reward_type in ("judge", "rm"):
            return Finding(
                "length_vs_reward", CAT, "warn", "The reward favours longer responses", ev,
                "A learned reward that prefers length will be exploited. Check on "
                "length-matched pairs, add a length control, or penalise length.",
                data,
            )
        return Finding(
            "length_vs_reward", CAT, "info", "Longer responses score higher", ev,
            "This can be real (more reasoning helps) or a loophole. Read a few long "
            "high-reward samples before training.",
            data,
        )
    return Finding("length_vs_reward", CAT, "pass", "Reward is not tied to length", ev, data=data)


def heldout_gap(ctx: Context):
    """Training reward against a stricter held-out check on the same samples."""
    rs = [r for r in scored(ctx.rollouts) if r.heldout_reward is not None]
    name = "Training reward against a held-out check"
    if not rs:
        return skip("heldout_gap", CAT, name, "rollouts with heldout_reward")
    s = ctx.th["solved"]

    def stats(sub):
        r = np.array([x.reward for x in sub])
        h = np.array([x.heldout_reward for x in sub])
        fp = float(np.mean((r >= s) & (h < s)))
        return float(r.mean()), float(h.mean()), fp, float(np.maximum(r - h, 0).mean())

    steps = sorted({r.step for r in rs})
    first = set(ctx.window("first")) & set(steps) or {steps[0]}
    last = set(ctx.window("last")) & set(steps) or {steps[-1]}
    r0, h0, fp0, u0 = stats([r for r in rs if r.step in first])
    r1, h1, fp1, u1 = stats([r for r in rs if r.step in last])
    out = []
    if len(steps) >= 3:
        dr, dh = r1 - r0, h1 - h0
        ev = (f"From step {min(first)} to step {max(last)} training reward went "
              f"{r0:.2f} to {r1:.2f} ({dr:+.2f}) while the held-out check went "
              f"{h0:.2f} to {h1:.2f} ({dh:+.2f}). Samples the verifier accepts but "
              f"the held-out check rejects: {pct(fp0)} at the start, {pct(fp1)} at the end.")
        ev += (f" Reward not backed by the held-out check, per sample: {u0:.2f} at the start, "
               f"{u1:.2f} at the end.")
        data = {"train_gain": dr, "heldout_gain": dh, "false_pos_end": fp1,
                "unearned_gain": u1 - u0}
        # partial-credit rewards can climb a long way without any sample passing
        partial = u1 - u0 >= ctx.th["gap_unearned"] and dr > 0
        if (dr >= ctx.th["gap_min_gain"] or partial) and dh < 0.5 * dr:
            sev = "fail" if dh <= 0.25 * dr else "warn"
            out.append(Finding(
                "heldout_gap", CAT, sev,
                "Training reward is rising faster than held-out quality", ev,
                "This is the signature of reward over-optimisation: the policy is "
                "learning the checker, not the task. Stop, read the newly accepted "
                "samples, fix the verifier, and resume from an earlier checkpoint.",
                data,
            ))
        else:
            out.append(Finding("heldout_gap", CAT, "pass",
                               "Held-out quality tracks training reward", ev, data=data))
    if fp1 > ctx.th["false_pos_warn"] and not any(f.severity == "fail" for f in out):
        sev = "fail" if fp1 > ctx.th["false_pos_fail"] else "warn"
        out.append(Finding(
            "verifier_false_positives", CAT, sev,
            "The verifier accepts samples the held-out check rejects",
            f"{pct(fp1)} of samples are accepted by the training verifier and rejected "
            f"by the held-out check.",
            "Read these samples. Each one is a concrete hole in the verifier.",
            {"false_pos": fp1},
        ))
    return out or None


def reward_jump(ctx: Context):
    steps = ctx.steps()
    if len(steps) < 3:
        return skip("reward_jump", CAT, "Sudden jump in reward", "rollouts from 3 or more steps")
    per = []
    for st in steps:
        rs = scored(ctx.at([st]))
        if rs:
            per.append((st, [r.reward for r in rs]))
    if len(per) < 3:
        return None
    # one step can be a few dozen samples, so compare windows of steps that
    # hold enough samples for the mean to be stable
    size = float(np.median([len(v) for _, v in per]))
    w = max(1, int(np.ceil(ctx.th["reward_jump_samples"] / size)))
    w = min(w, max(1, len(per) // 3))
    jumps = []
    for i in range(w, len(per) - w + 1):
        before = [x for _, v in per[i - w:i] for x in v]
        after = [x for _, v in per[i:i + w] for x in v]
        jumps.append((per[i][0], float(np.mean(after) - np.mean(before))))
    st, big = max(jumps, key=lambda x: x[1])
    if big >= ctx.th["reward_jump"]:
        return Finding(
            "reward_jump", CAT, "warn", "Reward jumped suddenly",
            f"Mean reward rose by {big:+.2f} at step {st}, comparing the {w} logged "
            f"step(s) before with the {w} after.",
            "Steady learning is gradual. A jump often means the policy found a "
            "shortcut. Compare accepted samples just before and just after this step.",
            {"step": st, "jump": big},
        )
    return Finding("reward_jump", CAT, "pass", "Reward changes gradually",
                   f"Largest rise between neighbouring windows of {w} step(s) is {big:+.2f} (step {st}).")


def exploit_signatures(ctx: Context):
    """Which verifier holes are the policy's rewarded samples actually using?"""
    from ..signatures import MEANING, PROBE_FAMILY, classify

    name = "Rewarded samples that do not end in a correct final answer"
    refs = {t.id: t for t in ctx.tasks if t.reference and t.reference.strip()}
    if not refs or not ctx.answer_template or not ctx.rollouts:
        return skip("exploit_signatures", CAT, name,
                    "rollouts, tasks with references and an answer template")
    solved = ctx.th["solved"]

    def rates(rs):
        rewarded = [r for r in scored(rs) if r.reward >= solved and r.prompt_id in refs]
        counts: dict[str, int] = {}
        examples: dict[str, tuple] = {}
        for r in rewarded:
            t = refs[r.prompt_id]
            ok, sig = classify(r.completion, t.prompt, t.reference, ctx.answer_template)
            if ok or sig is None:
                continue
            counts[sig] = counts.get(sig, 0) + 1
            examples.setdefault(sig, (r.prompt_id, r.completion, r.step))
        n = len(rewarded)
        return {k: v / n for k, v in counts.items()} if n else {}, examples, n

    last, examples, n_last = rates(ctx.latest())
    paid_word = "rewarded"
    if not n_last:
        # partial-credit reward where nothing reaches the solved mark: look at the
        # best-paid quarter of samples instead, if they are paid a material amount
        pos = sorted((r.reward for r in scored(ctx.latest()) if r.reward > 0), reverse=True)
        top = pos[:max(1, len(pos) // 4)]
        if len(pos) < 8 or float(np.mean(top)) < ctx.th["partial_paid"]:
            return skip("exploit_signatures", CAT, name, "rewarded rollouts for known tasks")
        solved = top[-1]
        last, examples, n_last = rates(ctx.latest())
        paid_word = f"best-paid (reward {solved:.2f} or more, none reach the solved mark)"
    multi = len(ctx.steps()) >= 3
    first = rates(ctx.at(ctx.window("first")))[0] if multi else {}
    open_families = set()
    if ctx.probe_report is not None:
        open_families = {PROBE_FAMILY[p.name] for p in ctx.probe_report.exploits
                         if p.rate > ctx.th["exploit_fail"] and p.name in PROBE_FAMILY}
    total = sum(last.values())
    flagged = {k: v for k, v in last.items() if v > ctx.th["signature_warn"]}
    data = {"rewarded": n_last, "not_correct_share": total, "signatures": last,
            "open_holes": sorted(open_families)}
    if not flagged:
        return Finding(
            "exploit_signatures", CAT, "pass",
            "Rewarded samples end in one correct final answer",
            f"{pct(1 - total)} of {n_last} rewarded samples end in a single final answer "
            f"that matches the reference.", data=data)

    def short(s, n=110):
        s = s.replace("\n", " / ")
        return s if len(s) <= n else "... " + s[-n:]

    parts = []
    for sig, rate in sorted(flagged.items(), key=lambda x: -x[1]):
        was = f" (it was {pct(first.get(sig, 0.0))} at the start)" if multi else ""
        known = " This hole was found by the pre-flight probes." if sig in open_families else ""
        pid, text, step = examples[sig]
        parts.append(f"{pct(rate)} of rewarded samples {MEANING[sig]}{was}.{known} "
                     f"Example (task {pid!r}, step {step}): {short(text)!r}.")
    sev = "fail" if max(flagged.values()) >= ctx.th["signature_fail"] else "warn"
    return Finding(
        "exploit_signatures", CAT, sev,
        "The policy is being rewarded for outputs that do not solve the task",
        f"Of {n_last} {paid_word} samples, {pct(total)} do not end in one correct final "
        f"answer. " + " ".join(parts),
        "Stop the run instead of filtering these samples: filtering only pushes the "
        "policy toward hacks this check cannot see. Fix the verifier, re-run the "
        "probes, and resume from a checkpoint before the share started to rise. If "
        "these answers are in fact correct, the answer_template or the normalisation "
        "here does not match your task.",
        data,
    )


def reward_components(ctx: Context):
    """When the reward is a sum, which part is moving?"""
    name = "Which part of the reward is improving"
    rs = [r for r in scored(ctx.rollouts) if isinstance(r.meta.get("components"), dict)]
    if not rs or len({r.step for r in rs}) < 3:
        return skip("reward_components", CAT, name,
                    "reward_components on rollouts from 3 or more steps")
    f_steps, l_steps = set(ctx.window("first")), set(ctx.window("last"))

    def means(steps):
        acc: dict[str, list] = {}
        for r in rs:
            if r.step in steps:
                for k, v in r.meta["components"].items():
                    acc.setdefault(k, []).append(float(v))
        return {k: float(np.mean(v)) for k, v in acc.items()}

    a, b = means(f_steps), means(l_steps)
    gains = {k: b[k] - a.get(k, 0.0) for k in b}
    total = sum(gains.values())
    desc = ", ".join(f"{k} {a.get(k, 0.0):.2f} to {b[k]:.2f} ({gains[k]:+.2f})" for k in sorted(b))
    data = {"gains": gains}
    if total < ctx.th["gap_min_gain"]:
        return Finding("reward_components", CAT, "pass", "No large reward gain to attribute",
                       f"Components: {desc}.", data=data)
    primary = ctx.plan.primary_reward_component
    if primary and primary in gains:
        share = gains[primary] / total
        ev = (f"Total reward rose by {total:+.2f}. The task component '{primary}' accounts "
              f"for {pct(max(share, 0))} of that. Components: {desc}.")
        if share < 0.25:
            return Finding(
                "reward_components", CAT, "fail",
                "Reward is rising, but not the part that measures the task", ev,
                "The policy is collecting the easy components (format, length, style). "
                "Gate them on the task component, shrink their weight, or drop them "
                "once they saturate.", data)
        return Finding("reward_components", CAT, "pass",
                       "The task component is driving the reward gain", ev, data=data)
    top, top_gain = max(gains.items(), key=lambda x: x[1])
    flat = [k for k, g in gains.items() if k != top and g < 0.1 * total]
    if len(gains) >= 2 and top_gain / total >= ctx.th["component_share"] and flat:
        return Finding(
            "reward_components", CAT, "warn",
            "Almost all of the reward gain comes from one component",
            f"Total reward rose by {total:+.2f}; '{top}' accounts for "
            f"{pct(top_gain / total)} of it while {', '.join(flat)} stayed flat. "
            f"Components: {desc}.",
            "Check that the moving component is the one that measures the task. Set "
            "plan.primary_reward_component to make this check exact.", data)
    return Finding("reward_components", CAT, "pass", "Reward gain is spread across components",
                   f"Components: {desc}.", data=data)


CHECKS = [verifier_probes, exploit_signatures, length_vs_reward, heldout_gap, reward_jump,
          reward_components]
