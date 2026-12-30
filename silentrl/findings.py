"""Findings, categories, thresholds and the context every check receives."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from .schema import Plan, Rollout, Task

# The five ways an RL run goes wrong without crashing, plus the boring
# data checks that come before any of them.
CATEGORIES = {
    "data": "Data and task quality",
    "hack": "Reward goes up, the task is not learned",
    "signal": "Reward stays flat and nothing says why",
    "gradient": "The gradient is wrong but training runs",
    "env": "The environment gives false feedback",
    "drift": "Reward improves, the model gets worse elsewhere",
    "eval": "Before and after training",
}

SEVERITIES = ("fail", "warn", "info", "pass", "skip")

# Every number a check compares against lives here so it can be overridden
# from the config file (thresholds: {dead_groups_fail: 0.7, ...}).
DEFAULT_THRESHOLDS: dict[str, float] = {
    "solved": 0.5,  # reward at or above this counts as solved
    "too_hard": 0.05,
    "saturated": 0.90,
    "dead_groups_warn": 0.50,
    "dead_groups_fail": 0.80,
    "tiny_std": 0.05,
    "tiny_std_frac": 0.20,
    "length_corr": 0.20,
    "min_pairs": 30,
    "false_pos_warn": 0.05,
    "false_pos_fail": 0.15,
    "gap_min_gain": 0.10,
    "gap_unearned": 0.08,
    "length_collapse": 0.25,
    "partial_paid": 0.15,
    "reward_jump": 0.25,
    "reward_jump_samples": 256,
    "truncated_warn": 0.03,
    "truncated_fail": 0.10,
    "error_warn": 0.01,
    "error_fail": 0.05,
    "empty_warn": 0.02,
    "dup_prompts_warn": 0.02,
    "leak_warn": 0.10,
    "exploit_fail": 0.05,
    "equiv_warn": 0.05,
    "near_miss_warn": 0.05,
    "near_miss_fail": 0.15,
    "length_growth": 1.5,
    "unique_warn": 0.50,
    "unique_fail": 0.25,
    "unique_drop": 0.30,
    "repetition": 0.50,
    "repetition_frac": 0.10,
    "signature_warn": 0.03,  # share of rewarded samples using a hole
    "signature_fail": 0.10,
    "mixed_script": 0.05,
    "degenerate_text": 0.05,
    "format_drop": 0.15,
    "passk_drop": 0.08,
    "component_share": 0.80,
    "clip_frac": 0.50,
    "kl_spike": 5.0,
}


@dataclass
class Finding:
    check: str
    category: str
    severity: str
    title: str
    evidence: str = ""
    suggestion: str = ""
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "check": self.check,
            "category": self.category,
            "severity": self.severity,
            "title": self.title,
            "evidence": self.evidence,
            "suggestion": self.suggestion,
            "data": self.data,
        }


def skip(check: str, category: str, title: str, needs: str) -> Finding:
    return Finding(check, category, "skip", title, evidence=f"Needs {needs}.")


@dataclass
class Context:
    tasks: list[Task] = field(default_factory=list)
    rollouts: list[Rollout] = field(default_factory=list)
    plan: Plan = field(default_factory=Plan)
    metrics: list[dict] = field(default_factory=list)  # per-step trainer metrics
    probe_report: Any = None  # filled by silentrl.probes.run_probes
    answer_template: str | None = None  # how a final answer is written
    th: dict = field(default_factory=lambda: dict(DEFAULT_THRESHOLDS))

    # ---- helpers -------------------------------------------------------
    def steps(self) -> list[int]:
        return sorted({r.step for r in self.rollouts})

    def at(self, steps: list[int]) -> list[Rollout]:
        s = set(steps)
        return [r for r in self.rollouts if r.step in s]

    def window(self, which: str) -> list[int]:
        """First or last fifth of the logged steps (at least one step)."""
        steps = self.steps()
        if not steps:
            return []
        k = max(1, len(steps) // 5)
        return steps[:k] if which == "first" else steps[-k:]

    def latest(self) -> list[Rollout]:
        return self.at(self.window("last"))


def scored(rollouts: list[Rollout]) -> list[Rollout]:
    """Rollouts with a reward and no environment error."""
    return [r for r in rollouts if r.reward is not None and not r.error]


def groups(rollouts: list[Rollout]) -> dict[tuple[int, str], list[Rollout]]:
    """A group is every sample of one prompt at one step."""
    g: dict[tuple[int, str], list[Rollout]] = defaultdict(list)
    for r in rollouts:
        g[(r.step, r.prompt_id)].append(r)
    return g


def pct(x: float) -> str:
    return f"{100 * x:.0f}%" if x >= 0.1 or x == 0 else f"{100 * x:.1f}%"
