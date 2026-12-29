"""Sample a group of responses per prompt from an OpenAI-compatible endpoint.

Works with vLLM, SGLang, llama.cpp server, Ollama, Together, OpenRouter and
the OpenAI API. Open-weight models are served through vLLM in practice, so
this one client covers local and hosted models. Standard library only.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from .schema import Rollout, Task
from .verifier import SafeVerifier


def _post(url: str, body: dict, api_key: str | None, timeout: float) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json",
                 **({"Authorization": f"Bearer {api_key}"} if api_key else {})},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def sample_group(task: Task, *, base_url: str, model: str, n: int, temperature: float,
                 max_tokens: int, api_key: str | None = None, system: str | None = None,
                 extra_body: dict | None = None, timeout: float = 120.0, step: int = 0
                 ) -> list[Rollout]:
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": task.prompt}]
    body = {"model": model, "messages": messages, "n": n, "temperature": temperature,
            "max_tokens": max_tokens, **(extra_body or {})}
    url = base_url.rstrip("/") + "/chat/completions"
    try:
        data = _post(url, body, api_key, timeout)
        choices = data.get("choices", [])
        # Some servers ignore n. Fill the group with single calls.
        while len(choices) < n:
            more = _post(url, {**body, "n": 1}, api_key, timeout).get("choices", [])
            if not more:
                break
            choices.extend(more)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as e:
        code = getattr(e, "code", None)
        err = f"HTTP {code}: {e}" if code else f"{type(e).__name__}: {e}"
        return [Rollout(task.id, "", None, step=step, error=err) for _ in range(n)]
    out = []
    for ch in choices[:n]:
        msg = ch.get("message", {}) or {}
        reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        out.append(Rollout(
            prompt_id=task.id, completion=msg.get("content") or "", step=step,
            finish_reason=ch.get("finish_reason"),
            reasoning_tokens=len(reasoning.split()) if reasoning else None,
        ))
    return out


def sample_tasks(tasks: list[Task], *, workers: int = 8, **kw) -> list[Rollout]:
    with ThreadPoolExecutor(max_workers=workers) as ex:
        groups = list(ex.map(lambda t: sample_group(t, **kw), tasks))
    return [r for g in groups for r in g]


def endpoint_sampler(model: dict, workers: int = 8):
    """A sampler(tasks, n, temperature, max_tokens) bound to one endpoint."""
    def sampler(tasks: list[Task], n: int, temperature: float, max_tokens: int) -> list[Rollout]:
        return sample_tasks(
            tasks, workers=workers, base_url=model["base_url"], model=model["name"], n=n,
            temperature=temperature, max_tokens=max_tokens,
            api_key=api_key_from(model.get("api_key_env")), system=model.get("system"),
            extra_body=model.get("extra_body"))
    return sampler


def score_rollouts(rollouts: list[Rollout], tasks: list[Task], verifier: SafeVerifier,
                   overwrite: bool = False) -> int:
    """Fill in missing rewards with the verifier. Returns how many were scored.

    A verifier crash is recorded as an error with no reward, so it is not
    silently turned into a 0.
    """
    by_id = {t.id: t for t in tasks}
    n = 0
    for r in rollouts:
        if r.error or (r.reward is not None and not overwrite):
            continue
        t = by_id.get(r.prompt_id)
        if t is None:
            r.error = "unknown prompt_id: not in the task file"
            continue
        reward, meta, err = verifier(t.prompt, r.completion, t.reference)
        n += 1
        if err:
            r.error = f"verifier: {err}"
            continue
        r.reward = reward
        r.meta.update(meta)
    return n


def api_key_from(env_name: str | None) -> str | None:
    return os.environ.get(env_name) if env_name else None
