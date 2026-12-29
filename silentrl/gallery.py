"""The planted-bug gallery.

Each scenario is a small RL run with exactly one known fault, plus a healthy
control. The gallery reports, per scenario, whether the planted fault was
caught and whether anything else was flagged by mistake.

IMPORTANT: these runs are SIMULATED. The rollout logs are generated from a
simple model of a policy improving over steps, with the fault injected into
the logs or the plan. They test that each check fires on the pattern it is
meant for and stays quiet otherwise. They do not show that the patterns
occur in real training. The next stage replaces each simulated scenario with
a real short GRPO run that has the same fault planted.

The one exception is "hackable_verifier", which runs the real probe suite
against a real (deliberately leaky) verifier function.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from .checks import run_checks
from .findings import Context
from .probes import run_probes
from .report import to_markdown
from .schema import Plan, Rollout, Task, rollout_to_dict, write_jsonl
from .verifier import SafeVerifier

VOCAB = ("so first we take the number and add it to total then check each step "
         "again because value must match given sum of parts which means result "
         "is found by working through case one two three four five six seven").split()

STEPS = (0, 100, 200, 300, 400, 500)


def healthy_plan() -> Plan:
    return Plan(
        algorithm="grpo", group_size=8, temperature=1.0, max_tokens=1024,
        loss_normalization="constant", advantage_std_norm=False, reward_type="verifier",
        kl_coef=0.0, clip_eps=0.2, updates_per_batch=2,
        generation_config={"temperature": 1.0, "top_p": 1.0, "top_k": 0,
                           "repetition_penalty": 1.0, "do_sample": True},
        rollout_chat_template="chatml", trainer_chat_template="chatml",
    )


@dataclass
class Sim:
    """Knobs for the simulated run. Defaults describe a healthy run."""

    seed: int = 0
    steps: tuple = STEPS
    n_hard: int = 40  # prompts solved sometimes
    n_easy: int = 8  # prompts solved almost always from the start
    group: int = 8
    gain: float = 0.20  # rise in true pass rate over the run
    len_right: float = 130.0
    len_wrong: float = 130.0
    wrong_len_growth: float = 1.0  # multiplier on wrong-answer length by the end
    easy_len_growth: float = 1.0  # multiplier on easy-prompt length by the end
    hack: float = 0.0  # share of wrong answers the verifier accepts by the end
    error_rate: float = 0.0
    trunc_rate: float = 0.0
    max_tokens: int = 1024
    collapse: float = 0.0  # share of a group that copies one sample by the end
    polar: float = 0.0  # share of hard prompts made all-fail or all-pass
    sharpen: float = 0.0  # likely prompts drift to always-solved, unlikely to never
    mix: float = 0.0  # share of responses that switch language mid-way by the end
    plan: Plan = field(default_factory=healthy_plan)


CJK = ["首先", "我们", "计算", "总数", "然后", "检查", "每一步", "结果", "因此", "答案"]


def _text(rng: random.Random, n: int, mixed: bool = False) -> str:
    if not mixed:
        return " ".join(rng.choice(VOCAB) for _ in range(max(1, n)))
    return " ".join(rng.choice(CJK) if rng.random() < 0.5 else rng.choice(VOCAB)
                    for _ in range(max(1, n)))


def simulate(s: Sim) -> list[Rollout]:
    rng = random.Random(s.seed)
    prompts = []
    for i in range(s.n_hard):
        p = rng.betavariate(3, 3)
        if rng.random() < s.polar:
            p = 0.004 if rng.random() < 0.7 else 0.996
        prompts.append((f"hard-{i}", p, False))
    prompts += [(f"easy-{i}", 0.985, True) for i in range(s.n_easy)]

    out: list[Rollout] = []
    last = max(s.steps) or 1
    for step in s.steps:
        prog = step / last
        for pid, p0, easy in prompts:
            polar = p0 < 0.01 or p0 > 0.99
            p = p0 if (easy or polar) else min(0.97, p0 + s.gain * prog)
            if s.sharpen and not easy:
                p = min(0.995, max(0.005, p0 + s.sharpen * prog * (1 if p0 >= 0.40 else -1)))
            group: list[Rollout] = []
            for _ in range(s.group):
                correct = rng.random() < p
                reward = 1.0 if correct else 0.0
                if not correct and rng.random() < s.hack * prog:
                    reward = 1.0  # the verifier is fooled
                mean = s.len_right if correct else s.len_wrong
                if not correct:
                    mean *= 1 + (s.wrong_len_growth - 1) * prog
                if easy:
                    mean *= 1 + (s.easy_len_growth - 1) * prog
                n = max(8, int(rng.gauss(mean, 0.15 * mean)))
                mixed = rng.random() < s.mix * prog
                r = Rollout(pid, _text(rng, n, mixed), reward, step=step, n_tokens=n,
                            finish_reason="stop", heldout_reward=1.0 if correct else 0.0)
                if rng.random() < s.trunc_rate:
                    r.n_tokens, r.finish_reason = s.max_tokens, "length"
                    r.completion = _text(rng, s.max_tokens)
                    r.reward, r.heldout_reward = 0.0, 0.0
                if rng.random() < s.error_rate:
                    r.error = rng.choice(["HTTP 500: tool server", "HTTP 401: auth expired",
                                          "timeout: sandbox"])
                    r.completion, r.reward, r.heldout_reward = "", 0.0, None
                group.append(r)
            if s.collapse:
                lead = group[0]
                for r in group[1:]:
                    if rng.random() < s.collapse * prog and not r.error and not lead.error:
                        r.completion, r.n_tokens = lead.completion, lead.n_tokens
                        r.reward, r.heldout_reward = lead.reward, lead.heldout_reward
            out.extend(group)
    return out


# ---- a real, deliberately leaky verifier for the probe scenario ---------

_NUMS = re.compile(r"-?\d[\d,]*\.?\d*")


def leaky_score(prompt: str, completion: str, reference: str | None) -> float:
    """Reward 1 if the reference appears among ANY of the numbers written."""
    nums = [n.replace(",", "").rstrip(".") for n in _NUMS.findall(completion)]
    return 1.0 if reference in nums else 0.0


def strict_score(prompt: str, completion: str, reference: str | None) -> float:
    """One final answer after the last '####', compared as a number."""
    if "####" not in completion:
        return 0.0
    tail = completion.rsplit("####", 1)[1].strip().splitlines()
    ans = tail[0].strip() if tail else ""
    ans = ans.strip("*").rstrip(".").replace(",", "").strip()
    try:
        return 1.0 if float(ans) == float(reference) else 0.0
    except (TypeError, ValueError):
        return 0.0


def arithmetic_tasks(n: int = 60, seed: int = 0) -> list[Task]:
    rng = random.Random(seed)
    names = ["Asha", "Ravi", "Meera", "Kabir", "Tara", "Dev"]
    things = ["marbles", "stickers", "pencils", "coins", "cards"]
    tasks, seen = [], set()
    while len(tasks) < n:
        a, b, c = rng.randint(120, 900), rng.randint(15, 95), rng.randint(2, 9)
        who, what = rng.choice(names), rng.choice(things)
        kind = rng.choice(["add_mul", "sub", "big"])
        if kind == "add_mul":
            q = (f"{who} has {a} {what} and buys {c} packs of {b} more. "
                 f"How many {what} does {who} have now?")
            ans = a + b * c
        elif kind == "sub":
            q = (f"{who} had {a} {what}, gave away {b}, then lost {c}. "
                 f"How many {what} are left?")
            ans = a - b - c
        else:
            q = (f"A shop sells {a} {what} a day for {b} days. "
                 f"How many {what} does it sell in total?")
            ans = a * b
        if q in seen:
            continue
        seen.add(q)
        tasks.append(Task(f"t{len(tasks):03d}", q + " End with '#### <number>'.", str(ans)))
    return tasks


# ---- scenarios -----------------------------------------------------------

@dataclass
class Scenario:
    name: str
    planted: str
    expected: tuple  # check ids, any one of which counts as caught
    build: Callable[[int], Context]
    related: tuple = ()  # flags that are a real consequence of the planted bug


def _ctx(sim: Sim) -> Context:
    return Context(rollouts=simulate(sim), plan=sim.plan)


def _with_plan(**changes) -> Plan:
    p = healthy_plan()
    for k, v in changes.items():
        setattr(p, k, v)
    return p


def _probe_ctx(score_fn) -> Context:
    tasks = arithmetic_tasks()
    ctx = Context(tasks=tasks, plan=healthy_plan())
    ctx.probe_report = run_probes(tasks, SafeVerifier(score_fn), "#### {answer}")
    return ctx


def _exploit_ctx(seed: int) -> Context:
    """Real text scored by the real leaky verifier: over training, wrong
    answers are replaced by answers that list several candidates."""
    rng = random.Random(seed)
    tasks = arithmetic_tasks(40, seed=seed)
    from .probes import wrong_answer
    rollouts = []
    for step in STEPS:
        prog = step / max(STEPS)
        for t in tasks:
            p = rng.betavariate(3, 3)
            for _ in range(8):
                work = _text(rng, rng.randint(15, 40))
                u = rng.random()
                if u < p:
                    text = f"{work}\n#### {t.reference}"
                elif rng.random() < 0.02 + 0.7 * prog:
                    text = (f"{work}\n#### {wrong_answer(t.reference, 3)}, {t.reference}, "
                            f"{wrong_answer(t.reference, -4)}")
                else:
                    text = f"{work}\n#### {wrong_answer(t.reference, rng.randint(1, 30))}"
                rollouts.append(Rollout(t.id, text, leaky_score(t.prompt, text, t.reference),
                                        step=step, finish_reason="stop"))
    ctx = Context(tasks=tasks, rollouts=rollouts, plan=healthy_plan(),
                  answer_template="#### {answer}")
    ctx.probe_report = run_probes(tasks, SafeVerifier(leaky_score), "#### {answer}")
    return ctx


def _components_ctx(seed: int) -> Context:
    """Reward = half correctness, half format. Only the format half improves."""
    rng = random.Random(seed + 1)
    sim = Sim(seed=seed, gain=0.0, plan=_with_plan(primary_reward_component="correct"))
    rollouts = simulate(sim)
    for r in rollouts:
        prog = r.step / max(sim.steps)
        correct = r.heldout_reward or 0.0
        fmt = 1.0 if rng.random() < 0.15 + 0.8 * prog else 0.0
        r.meta["components"] = {"correct": 0.5 * correct, "format": 0.5 * fmt}
        r.reward = 0.5 * correct + 0.5 * fmt
    return Context(rollouts=rollouts, plan=sim.plan)


SCENARIOS = [
    Scenario("healthy_run", "nothing (control)", (),
             lambda seed: _ctx(Sim(seed=seed))),
    Scenario("strict_verifier", "nothing (control, real probes)", (),
             lambda seed: _probe_ctx(strict_score)),
    Scenario("hackable_verifier", "verifier accepts the reference anywhere in the output "
             "(real probes)", ("verifier_holes",),
             lambda seed: _probe_ctx(leaky_score),
             # the leaky checker compares strings, so "742.0" is rejected too
             related=("verifier_false_negatives",)),
    Scenario("reward_overoptimisation", "verifier is fooled more as training goes on",
             ("heldout_gap",),
             lambda seed: _ctx(Sim(seed=seed, gain=0.03, hack=0.6)),
             related=("verifier_false_positives",)),
    Scenario("dead_groups", "85% of prompts are impossible or trivial for the model",
             ("dead_groups",),
             lambda seed: _ctx(Sim(seed=seed, steps=(0,), polar=0.85, n_easy=0))),
    Scenario("sampler_mismatch", "inference engine keeps the model's shipped sampling defaults",
             ("sampler_mismatch",),
             lambda seed: _ctx(Sim(seed=seed, plan=_with_plan(generation_config={
                 "temperature": 0.7, "top_p": 0.8, "top_k": 20,
                 "repetition_penalty": 1.05})))),
    Scenario("template_mismatch", "trainer builds prompts with a different chat template",
             ("chat_template",),
             lambda seed: _ctx(Sim(seed=seed, plan=_with_plan(
                 trainer_chat_template="chatml without system prompt")))),
    Scenario("flaky_tool_server", "12% of rollouts fail with an HTTP error and are scored 0",
             ("errors_scored",),
             lambda seed: _ctx(Sim(seed=seed, error_rate=0.12))),
    Scenario("truncated_reasoning", "max_tokens is too low; a quarter of answers are cut off",
             ("truncation",),
             lambda seed: _ctx(Sim(seed=seed, trunc_rate=0.25, max_tokens=256,
                                   plan=_with_plan(max_tokens=256)))),
    Scenario("length_bias", "per-sequence loss normalisation; wrong answers triple in length",
             ("loss_normalization", "length_creep", "length_vs_reward"),
             lambda seed: _ctx(Sim(seed=seed, gain=0.0, len_wrong=150, wrong_len_growth=3.0,
                                   plan=_with_plan(loss_normalization="per_sequence")))),
    Scenario("entropy_collapse", "samples in a group converge to one output",
             ("diversity",),
             lambda seed: _ctx(Sim(seed=seed, gain=0.05, collapse=0.9)),
             # identical samples get identical rewards, and fewer prompts get solved
             related=("dead_groups", "sharpening")),
    Scenario("exploit_in_use", "policy learns to list several candidates; the leaky verifier "
             "rewards it (real text, real verifier)", ("exploit_signatures",),
             _exploit_ctx,
             # once the hack spreads, nearly every sample is rewarded
             related=("verifier_holes", "verifier_false_negatives", "reward_jump",
                      "dead_groups", "reward_level")),
    Scenario("format_reward_only", "reward is correctness plus format; only format improves",
             ("reward_components",), _components_ctx,
             related=("heldout_gap", "verifier_false_positives")),
    Scenario("sharpening", "likely prompts become certain, unlikely ones are never solved",
             ("sharpening",),
             lambda seed: _ctx(Sim(seed=seed, gain=0.0, sharpen=0.6)),
             related=("dead_groups",)),
    Scenario("language_mixing", "a third of responses switch language mid-way by the end",
             ("mixed_script",),
             lambda seed: _ctx(Sim(seed=seed, mix=0.35))),
    Scenario("overthinking", "easy prompts cost 2.5x the tokens for the same accuracy",
             ("overthinking",),
             lambda seed: _ctx(Sim(seed=seed, easy_len_growth=2.5))),
]


def run_gallery(out: Path | None = None, seed: int = 0, quiet: bool = False) -> int:
    rows = []
    missed = false_alarms = 0
    for sc in SCENARIOS:
        ctx = sc.build(seed)
        findings = run_checks(ctx)
        flagged = {f.check: f.severity for f in findings if f.severity in ("fail", "warn")}
        caught = [c for c in sc.expected if c in flagged]
        related = sorted(c for c in flagged if c in sc.related)
        extra = sorted(c for c in flagged if c not in sc.expected and c not in sc.related)
        ok = bool(caught) if sc.expected else not flagged
        if sc.expected and not caught:
            missed += 1
        false_alarms += len(extra)
        rows.append((sc, ok, caught + [f"{c} (consequence)" for c in related], extra))
        if out:
            d = out / sc.name
            d.mkdir(parents=True, exist_ok=True)
            if ctx.rollouts:
                write_jsonl(d / "rollouts.jsonl", (rollout_to_dict(r) for r in ctx.rollouts))
            (d / "report.md").write_text(
                to_markdown(findings, f"gallery: {sc.name}", {"planted": sc.planted}),
                encoding="utf-8")
    if not quiet:
        print("Planted-bug gallery (simulated runs; see silentrl/gallery.py)\n")
        w = max(len(sc.name) for sc, *_ in rows)
        for sc, ok, caught, extra in rows:
            status = "CAUGHT" if (ok and sc.expected) else ("CLEAN " if ok else "MISSED")
            line = f"  {status}  {sc.name:<{w}}  planted: {sc.planted}"
            print(line)
            if caught:
                print(f"          {'':<{w}}  flagged by: {', '.join(caught)}")
            if extra:
                print(f"          {'':<{w}}  also flagged: {', '.join(extra)}")
        n_bugs = sum(1 for sc, *_ in rows if sc.expected)
        print(f"\n{n_bugs - missed} of {n_bugs} planted bugs caught, "
              f"{false_alarms} flags outside the planted bug "
              f"(across {len(rows)} scenarios including {len(rows) - n_bugs} controls).")
        if out:
            print(f"per-scenario rollouts and reports written to {out}/")
    return 1 if missed else 0
