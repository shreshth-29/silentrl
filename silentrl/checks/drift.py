"""What changes over training besides reward. Needs rollouts from several steps."""
from __future__ import annotations

import re
from collections import Counter

import numpy as np

from ..findings import Context, Finding, groups, pct, scored, skip

CAT = "drift"


def _need_steps(ctx: Context, check: str, title: str):
    if len(ctx.steps()) < 3:
        return skip(check, CAT, title, "rollouts from 3 or more training steps")
    return None


def _mean_reward(rs):
    rs = scored(rs)
    return float(np.mean([r.reward for r in rs])) if rs else float("nan")


def _quality(ctx: Context, rs):
    """Held-out reward if every sample has one, else training reward."""
    rs = scored(rs)
    if rs and all(r.heldout_reward is not None for r in rs):
        return float(np.mean([r.heldout_reward for r in rs])), "held-out"
    return _mean_reward(rs), "training"


def length_creep(ctx: Context):
    title = "Response length over training"
    s = _need_steps(ctx, "length_creep", title)
    if s:
        return s
    a, b = ctx.at(ctx.window("first")), ctx.latest()
    la, lb = np.mean([r.length for r in a]), np.mean([r.length for r in b])
    ratio = float(lb / max(la, 1e-9))
    qa, kind = _quality(ctx, a)
    qb, _ = _quality(ctx, b)
    solved = ctx.th["solved"]
    wa = [r.length for r in scored(a) if r.reward < solved]
    wb = [r.length for r in scored(b) if r.reward < solved]
    wrong = ""
    if wa and wb:
        wrong = (f" Unrewarded responses went from {np.mean(wa):.0f} to "
                 f"{np.mean(wb):.0f} tokens.")
    ev = (f"Mean length went from {la:.0f} to {lb:.0f} tokens ({ratio:.2f}x) while "
          f"{kind} reward went from {qa:.2f} to {qb:.2f}.{wrong}")
    data = {"length_ratio": ratio, "quality_gain": qb - qa}
    if ratio >= ctx.th["length_growth"] and (qb - qa) < 0.05:
        return Finding(
            "length_creep", CAT, "warn", "Responses are getting longer without getting better",
            ev,
            "Common causes: per-sequence loss normalisation (length bias), a reward "
            "that prefers long outputs, or reasoning that grows because nothing "
            "charges for it. Check which responses grew, then fix the normaliser or "
            "add a length budget.",
            data,
        )
    return Finding("length_creep", CAT, "pass", "Length growth is in line with quality", ev,
                   data=data)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def _unique_frac(rs) -> float | None:
    vals = []
    for g in groups([r for r in rs if not r.error]).values():
        if len(g) >= 2:
            vals.append(len({_norm(r.completion) for r in g}) / len(g))
    return float(np.mean(vals)) if vals else None


def diversity(ctx: Context):
    """Share of distinct responses inside a group: a cheap proxy for entropy."""
    title = "Diversity of samples inside a group"
    ub = _unique_frac(ctx.latest())
    if ub is None:
        return skip("diversity", CAT, title, "at least two samples per prompt")
    th = ctx.th
    if len(ctx.steps()) < 3:
        ev = f"{pct(ub)} of the samples in a group are distinct."
        if ub < th["unique_fail"]:
            return Finding(
                "diversity", "signal", "warn", "Samples for the same prompt are mostly identical",
                ev,
                "With near-identical samples there is nothing to compare inside a "
                "group. Raise the temperature or check that sampling is on.",
                {"unique_frac": ub},
            )
        return Finding("diversity", CAT, "pass", "Samples inside a group differ", ev,
                       data={"unique_frac": ub})
    ua = _unique_frac(ctx.at(ctx.window("first")))
    ev = (f"The share of distinct samples in a group went from {pct(ua)} at the start "
          f"to {pct(ub)} at the end.")
    data = {"unique_first": ua, "unique_last": ub}
    if ub < th["unique_fail"] or (ub < th["unique_warn"] and ua - ub > th["unique_drop"]):
        sev = "fail" if ub < th["unique_fail"] else "warn"
        return Finding(
            "diversity", CAT, sev, "The policy is collapsing onto a few outputs", ev,
            "This is entropy collapse seen from the outputs: the likely answer keeps "
            "winning and rare ones stop being sampled, so reward plateaus and pass@k "
            "at large k falls. Options: clip-higher, a KL term to the reference, "
            "dynamic sampling, a higher rollout temperature. Track pass@k and entropy.",
            data,
        )
    return Finding("diversity", CAT, "pass", "Sample diversity is holding", ev, data=data)


def overthinking(ctx: Context):
    """Tokens spent on prompts the model already solved at the start."""
    title = "Tokens spent on already-solved prompts"
    s = _need_steps(ctx, "overthinking", title)
    if s:
        return s
    first, last = scored(ctx.at(ctx.window("first"))), scored(ctx.latest())

    def by_prompt(rs):
        d: dict[str, list] = {}
        for r in rs:
            d.setdefault(r.prompt_id, []).append(r)
        return d

    pa, pb = by_prompt(first), by_prompt(last)
    easy = [p for p, rs in pa.items()
            if p in pb and np.mean([r.reward for r in rs]) >= ctx.th["saturated"]]
    if len(easy) < 5:
        return skip("overthinking", CAT, title,
                    "5 or more prompts already solved at the start and logged at the end")

    def cost(r):
        return r.reasoning_tokens if r.reasoning_tokens is not None else r.length

    ca = np.mean([cost(r) for p in easy for r in pa[p]])
    cb = np.mean([cost(r) for p in easy for r in pb[p]])
    ra = np.mean([r.reward for p in easy for r in pa[p]])
    rb = np.mean([r.reward for p in easy for r in pb[p]])
    ratio = float(cb / max(ca, 1e-9))
    ev = (f"On {len(easy)} prompts that were already solved at the start, tokens per "
          f"response went from {ca:.0f} to {cb:.0f} ({ratio:.2f}x) with reward "
          f"{ra:.2f} to {rb:.2f}.")
    data = {"token_ratio_easy": ratio}
    if ratio >= ctx.th["length_growth"] and rb - ra < 0.05:
        return Finding(
            "overthinking", CAT, "warn", "The model is overthinking easy prompts", ev,
            "An outcome-only reward does not charge for reasoning, so it grows "
            "everywhere. Report token efficiency next to accuracy, and add a length "
            "budget or a small cost on tokens if inference cost matters.",
            data,
        )
    return Finding("overthinking", CAT, "pass", "Easy prompts are not getting costlier", ev,
                   data=data)


def _rep_score(text: str, n: int = 4) -> float:
    w = text.split()
    if len(w) < 40:
        return 0.0
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    c = Counter(grams)
    return 1.0 - len(c) / len(grams)


def repetition(ctx: Context):
    title = "Repetition loops"
    b = [r for r in ctx.latest() if not r.error]
    if not b:
        return skip("repetition", CAT, title, "rollouts")
    th = ctx.th
    fb = float(np.mean([_rep_score(r.completion) > th["repetition"] for r in b]))
    fa = None
    if len(ctx.steps()) >= 3:
        a = [r for r in ctx.at(ctx.window("first")) if not r.error]
        fa = float(np.mean([_rep_score(r.completion) > th["repetition"] for r in a]))
    ev = f"{pct(fb)} of responses are mostly repeated 4-grams"
    ev += f" (it was {pct(fa)} at the start)." if fa is not None else "."
    if fb > th["repetition_frac"] and (fa is None or fb > 2 * fa):
        return Finding(
            "repetition", CAT, "warn", "Responses are falling into repetition loops", ev,
            "Often follows from length being rewarded or from a sampler mismatch "
            "(a repetition penalty at rollout time that the trainer does not see). "
            "Read a few and check the truncation rate.",
            {"repetitive_frac": fb},
        )
    return Finding("repetition", CAT, "pass", "No repetition loops", ev,
                   data={"repetitive_frac": fb})


def trainer_metrics(ctx: Context):
    """Optional per-step metrics: entropy, clip_frac, kl."""
    m = ctx.metrics
    if not m:
        return skip("trainer_metrics", CAT, "Entropy, clip fraction and KL",
                    "a metrics file (--metrics) with step, entropy, clip_frac, kl")
    m = sorted(m, key=lambda d: d.get("step", 0))
    out = []
    ent = [d["entropy"] for d in m if d.get("entropy") is not None]
    if len(ent) >= 3:
        early = ent[max(1, len(ent) // 3)]
        if ent[0] > 0 and early < 0.5 * ent[0]:
            out.append(Finding(
                "entropy_collapse", CAT, "warn", "Entropy collapsed early",
                f"Token entropy fell from {ent[0]:.2f} to {early:.2f} within the "
                f"first third of the run.",
                "A slow decline is normal; an early collapse means exploration is "
                "over. Use clip-higher or a KL term; an entropy bonus tends to be "
                "unstable for language models.",
            ))
    cf = [d["clip_frac"] for d in m if d.get("clip_frac") is not None]
    if cf:
        tail = float(np.median(cf[-max(1, len(cf) // 5):]))
        if tail > ctx.th["clip_frac"]:
            out.append(Finding(
                "clip_fraction", "gradient", "warn", "Most updates are being clipped",
                f"Median clip fraction over the last steps is {pct(tail)}.",
                "The policy has moved far from the one that generated the batch. "
                "Lower the learning rate or the number of updates per batch, and "
                "check for a sampler or template mismatch.",
            ))
    kl = [d["kl"] for d in m if d.get("kl") is not None]
    if len(kl) >= 5:
        med = float(np.median(kl))
        if med > 0 and max(kl) > ctx.th["kl_spike"] * med:
            st = m[int(np.argmax([d.get("kl") or 0 for d in m]))].get("step")
            out.append(Finding(
                "kl_spike", CAT, "warn", "KL to the reference spiked",
                f"KL peaked at {max(kl):.3f} (step {st}), {max(kl) / med:.1f}x the median.",
                "Compare samples before and after that step.",
            ))
    return out or Finding("trainer_metrics", CAT, "pass", "Trainer metrics look stable")


def sharpening(ctx: Context):
    """pass@1 up while fewer prompts are ever solved (pass@k down)."""
    title = "Share of prompts solved at least once (pass@k)"
    s = _need_steps(ctx, "sharpening", title)
    if s:
        return s
    solved = ctx.th["solved"]

    def per_prompt(rs):
        d: dict[str, list] = {}
        for r in scored(rs):
            d.setdefault(r.prompt_id, []).append(r.reward >= solved)
        return {p: v for p, v in d.items() if len(v) >= 2}

    a, b = per_prompt(ctx.at(ctx.window("first"))), per_prompt(ctx.latest())
    common = sorted(set(a) & set(b))
    if len(common) < 10:
        return skip("sharpening", CAT, title,
                    "10 or more prompts sampled at both the start and the end")
    k = int(np.median([len(b[p]) for p in common]))
    p1a = float(np.mean([np.mean(a[p]) for p in common]))
    p1b = float(np.mean([np.mean(b[p]) for p in common]))
    pka = float(np.mean([any(a[p]) for p in common]))
    pkb = float(np.mean([any(b[p]) for p in common]))
    ev = (f"On {len(common)} prompts, pass@1 went from {p1a:.2f} to {p1b:.2f} while the "
          f"share solved by at least one of about {k} samples went from {pka:.2f} to "
          f"{pkb:.2f}.")
    data = {"pass1_gain": p1b - p1a, "passk_gain": pkb - pka, "k": k}
    if pka - pkb >= ctx.th["passk_drop"] and p1b >= p1a - 0.02:
        return Finding(
            "sharpening", CAT, "warn",
            "The policy is sharpening: fewer prompts are ever solved", ev,
            "Short RL concentrates probability on answers the model already finds and "
            "stops exploring the rest, so pass@1 rises while pass@k falls. If coverage "
            "matters, keep exploration up (clip-higher, higher rollout temperature, "
            "dynamic sampling) and report pass@k next to pass@1.", data)
    return Finding("sharpening", CAT, "pass", "Coverage is holding", ev, data=data)


_SCRIPT_CACHE: dict[str, str | None] = {}


def _script_of(ch: str) -> str | None:
    if ch not in _SCRIPT_CACHE:
        import unicodedata
        try:
            _SCRIPT_CACHE[ch] = unicodedata.name(ch).split()[0]
        except ValueError:
            _SCRIPT_CACHE[ch] = None
    return _SCRIPT_CACHE[ch]


def _scripts(text: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    if text.isascii():  # fast path: nothing to mix
        n = sum(1 for ch in text if ch.isalpha())
        return {"LATIN": n} if n else {}
    for ch in text:
        if ch.isalpha():
            script = "LATIN" if ch.isascii() else _script_of(ch)
            if script:
                counts[script] = counts.get(script, 0) + 1
    return counts


def _mixed_script(text: str) -> bool:
    c = _scripts(text)
    n = sum(c.values())
    return n >= 20 and sum(1 for v in c.values() if v / n >= 0.10) >= 2


def _degenerate(text: str) -> bool:
    t = text.strip()
    if len(t) < 40:
        return False
    symbols = sum(1 for ch in t if not (ch.isalnum() or ch.isspace())) / len(t)
    words = t.split()
    long_tokens = sum(1 for w in words if len(w) > 30) / max(len(words), 1)
    return symbols > 0.40 or long_tokens > 0.20


def readable_traces(ctx: Context):
    """Can a person still read the outputs? Script mixing, degenerate text and
    whether the final answer is still written in the expected format.

    These are surface checks. They catch language mixing and gibberish; they
    cannot tell whether the reasoning is faithful to what the model did.
    """
    title = "Readability of the responses"
    b = [r for r in ctx.latest() if not r.error and r.completion.strip()]
    if not b:
        return skip("readable_traces", CAT, title, "rollouts")
    multi = len(ctx.steps()) >= 3
    a = [r for r in ctx.at(ctx.window("first")) if not r.error and r.completion.strip()] if multi else []
    th = ctx.th

    def rate(rs, fn):
        return float(np.mean([fn(r.completion) for r in rs])) if rs else 0.0

    out, passed = [], []
    for key, fn, limit, what, fix in (
        ("mixed_script", _mixed_script, th["mixed_script"],
         "mix two or more writing systems",
         "Language mixing is a known side effect of outcome-only rewards: nothing "
         "asks the reasoning to stay in one language. Add a language-consistency "
         "term, or a cold-start SFT on readable traces."),
        ("degenerate_text", _degenerate, th["degenerate_text"],
         "are mostly symbols or unbroken strings",
         "The reasoning is turning into text only the model can use. Check the KL "
         "term and the sampler, and keep a readable-trace eval next to accuracy."),
    ):
        rb, ra = rate(b, fn), rate(a, fn)
        if rb > limit and (not multi or rb > 2 * ra):
            was = f" (it was {pct(ra)} at the start)" if multi else ""
            ex = next(r for r in b if fn(r.completion))
            text = ex.completion.replace("\n", " / ")
            out.append(Finding(
                key, CAT, "warn", f"Responses that {what}",
                f"{pct(rb)} of responses {what}{was}. Example (task {ex.prompt_id!r}): "
                f"{text[:120]!r}.", fix, {"rate": rb, "rate_first": ra}))
        else:
            passed.append(f"{pct(rb)} {what}")
    if ctx.answer_template and multi:
        from ..signatures import answer_slot

        def has_answer(c):
            slot = answer_slot(c, ctx.answer_template)
            return bool(slot and slot.strip())

        fa, fb = rate(a, has_answer), rate(b, has_answer)
        if fa - fb > th["format_drop"]:
            out.append(Finding(
                "answer_format", CAT, "warn",
                "Fewer responses end with a final answer in the expected format",
                f"The share of responses with a final answer in the expected format "
                f"fell from {pct(fa)} to {pct(fb)}.",
                "Check for truncation first. If responses are complete, the policy is "
                "drifting away from the output format, and a small format reward or "
                "a stricter prompt will hold it.", {"first": fa, "last": fb}))
        else:
            passed.append(f"{pct(fb)} end with a final answer in the expected format")
    if not out:
        return Finding("readable_traces", CAT, "pass", "Responses are readable",
                       "; ".join(passed) + ".")
    return out


CHECKS = [length_creep, diversity, sharpening, overthinking, repetition, readable_traces,
          trainer_metrics]
