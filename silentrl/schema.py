"""Data types shared by every check: tasks, rollouts, the training plan."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, Iterable


@dataclass
class Task:
    id: str
    prompt: str
    reference: str | None = None
    meta: dict = field(default_factory=dict)


@dataclass
class Rollout:
    """One sampled response and what the environment said about it.

    Only prompt_id, completion and reward are required. Every other field
    unlocks more checks; a check that lacks its field reports "skipped".
    """

    prompt_id: str
    completion: str
    reward: float | None = None
    step: int = 0
    n_tokens: int | None = None
    finish_reason: str | None = None  # "stop", "length", ...
    error: str | None = None  # tool / verifier / infra error, if any
    heldout_reward: float | None = None  # stricter or gold check, if any
    reasoning_tokens: int | None = None
    meta: dict = field(default_factory=dict)

    @property
    def length(self) -> int:
        """Token count if logged, else a whitespace word count."""
        if self.n_tokens is not None:
            return int(self.n_tokens)
        return len(self.completion.split())


@dataclass
class Plan:
    """What the trainer is configured to do. All fields optional."""

    algorithm: str | None = None  # grpo, ppo, ...
    group_size: int | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    # "per_sequence" (GRPO's 1/T), "constant" (Dr. GRPO) or "token" (DAPO)
    loss_normalization: str | None = None
    advantage_std_norm: bool | None = None
    reward_type: str | None = None  # "verifier", "judge", "rm"
    # When the reward is a sum of parts, the part that measures the task itself.
    primary_reward_component: str | None = None
    kl_coef: float | None = None
    clip_eps: float | None = None
    updates_per_batch: int | None = None
    # What the inference engine really samples with (generation_config.json
    # or the server's defaults). Compared against what the trainer assumes.
    generation_config: dict = field(default_factory=dict)
    rollout_chat_template: str | None = None
    trainer_chat_template: str | None = None
    extra: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict | None) -> "Plan":
        d = dict(d or {})
        known = {f.name for f in fields(cls)}
        kwargs = {k: d.pop(k) for k in list(d) if k in known and k != "extra"}
        return cls(**kwargs, extra=d)


_ID_KEYS = ("prompt_id", "task_id", "id")
_TEXT_KEYS = ("completion", "response", "output", "text")


def _first(d: dict, keys: Iterable[str], default: Any = None) -> Any:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return default


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{i}: not valid JSON ({e})") from e
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_tasks(path: str | Path) -> list[Task]:
    tasks = []
    for i, d in enumerate(read_jsonl(path)):
        ref = _first(d, ("reference", "answer", "target"))
        tasks.append(
            Task(
                id=str(_first(d, _ID_KEYS, i)),
                prompt=str(_first(d, ("prompt", "question", "input"), "")),
                reference=None if ref is None else str(ref),
                meta=d.get("meta", {}) or {},
            )
        )
    return tasks


def rollout_from_dict(d: dict) -> Rollout:
    reward = d.get("reward")
    held = d.get("heldout_reward")
    meta = dict(d.get("meta", {}) or {})
    if d.get("reward_components"):
        meta["components"] = d["reward_components"]
    return Rollout(
        prompt_id=str(_first(d, _ID_KEYS, "")),
        completion=str(_first(d, _TEXT_KEYS, "")),
        reward=None if reward is None else float(reward),
        step=int(d.get("step", 0) or 0),
        n_tokens=d.get("n_tokens"),
        finish_reason=d.get("finish_reason"),
        error=d.get("error") or None,
        heldout_reward=None if held is None else float(held),
        reasoning_tokens=d.get("reasoning_tokens"),
        meta=meta,
    )


def load_rollouts(path: str | Path) -> list[Rollout]:
    return [rollout_from_dict(d) for d in read_jsonl(path)]


def rollout_to_dict(r: Rollout) -> dict:
    d = {
        "prompt_id": r.prompt_id,
        "step": r.step,
        "completion": r.completion,
        "reward": r.reward,
    }
    for k in ("n_tokens", "finish_reason", "error", "heldout_reward", "reasoning_tokens"):
        v = getattr(r, k)
        if v is not None:
            d[k] = v
    if r.meta:
        d["meta"] = r.meta
    return d
