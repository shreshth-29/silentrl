"""Command line: preflight, audit, probe, gallery."""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import yaml

from . import __version__
from .checks import run_checks
from .findings import Context, DEFAULT_THRESHOLDS
from .probes import run_probes
from .report import counts, to_json, to_markdown, to_text
from .sampling import api_key_from, sample_tasks, score_rollouts
from .schema import Plan, load_rollouts, load_tasks, read_jsonl, rollout_to_dict, write_jsonl
from .verifier import SafeVerifier, load_verifier


def _rel(base: Path, p: str | None) -> Path | None:
    if p is None:
        return None
    q = Path(p)
    return q if q.is_absolute() else base / q


def _write(out: Path | None, findings, title: str, header: dict, extra: dict | None = None):
    if out is None:
        return
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text(to_markdown(findings, title, header), encoding="utf-8")
    (out / "report.json").write_text(to_json(findings, header, extra), encoding="utf-8")


def cmd_preflight(a) -> int:
    cfg_path = Path(a.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    base = cfg_path.parent
    ctx = Context(plan=Plan.from_dict(cfg.get("plan")))
    ctx.th.update(cfg.get("thresholds") or {})
    header = {"mode": "pre-flight", "config": str(cfg_path)}

    ctx.tasks = load_tasks(_rel(base, cfg["tasks"]))
    ctx.answer_template = cfg.get("answer_template", "{answer}")
    header["tasks"] = len(ctx.tasks)

    verifier = None
    if cfg.get("verifier"):
        verifier = SafeVerifier(load_verifier(_rel(base, cfg["verifier"])),
                                timeout_s=float(cfg.get("verifier_timeout_s", 5)))
        ctx.probe_report = run_probes(
            ctx.tasks, verifier, cfg.get("answer_template", "{answer}"),
            solved=ctx.th["solved"], max_tasks=int(cfg.get("probe_tasks", 200)))
        header["verifier"] = cfg["verifier"]

    model = cfg.get("model")
    sampled = False
    if cfg.get("rollouts"):
        ctx.rollouts = load_rollouts(_rel(base, cfg["rollouts"]))
        header["rollouts"] = f"{len(ctx.rollouts)} loaded from {cfg['rollouts']}"
    elif model and not a.no_sample:
        sc = cfg.get("sample") or {}
        pool = list(ctx.tasks)
        n_prompts = int(sc.get("n_prompts", 100))
        if len(pool) > n_prompts:
            pool = random.Random(int(sc.get("seed", 0))).sample(pool, n_prompts)
        g = ctx.plan.group_size or 8
        print(f"sampling {g} responses for each of {len(pool)} prompts from {model['name']} ...",
              file=sys.stderr)
        ctx.rollouts = sample_tasks(
            pool, workers=int(sc.get("workers", 8)), base_url=model["base_url"],
            model=model["name"], n=g,
            temperature=ctx.plan.temperature if ctx.plan.temperature is not None else 1.0,
            max_tokens=ctx.plan.max_tokens or 1024,
            api_key=api_key_from(model.get("api_key_env")), system=model.get("system"),
            extra_body=model.get("extra_body"))
        sampled = True
        header["rollouts"] = f"{len(ctx.rollouts)} sampled from {model['name']}"
    else:
        header["rollouts"] = "none (no model endpoint and no rollouts file)"

    if ctx.rollouts and verifier:
        score_rollouts(ctx.rollouts, ctx.tasks, verifier)

    findings = run_checks(ctx)
    title = f"silentrl pre-flight: {cfg.get('name', cfg_path.stem)}"
    print(to_text(findings, title, verbose=a.verbose))
    out = Path(a.out) if a.out else _rel(base, cfg.get("out"))
    _write(out, findings, title, header,
           {"probes": ctx.probe_report.to_dict() if ctx.probe_report else None})
    if out and sampled:
        write_jsonl(out / "rollouts.jsonl", (rollout_to_dict(r) for r in ctx.rollouts))
    if out:
        print(f"report written to {out}/report.md", file=sys.stderr)
    return 1 if counts(findings)["fail"] and not a.no_exit_code else 0


def cmd_audit(a) -> int:
    ctx = Context(rollouts=load_rollouts(a.rollouts))
    if a.plan:
        d = yaml.safe_load(Path(a.plan).read_text(encoding="utf-8")) or {}
        ctx.plan = Plan.from_dict(d.get("plan", d))
        ctx.th.update(d.get("thresholds") or {})
    if a.tasks:
        ctx.tasks = load_tasks(a.tasks)
        ctx.answer_template = a.answer_template
    if a.metrics:
        ctx.metrics = read_jsonl(a.metrics)
    if a.verifier and ctx.tasks:
        verifier = SafeVerifier(load_verifier(a.verifier))
        ctx.probe_report = run_probes(ctx.tasks, verifier, a.answer_template,
                                      solved=ctx.th["solved"])
        score_rollouts(ctx.rollouts, ctx.tasks, verifier)
    steps = ctx.steps()
    header = {"mode": "audit", "rollouts": f"{len(ctx.rollouts)} from {a.rollouts}",
              "steps": f"{len(steps)} ({steps[0]} to {steps[-1]})" if steps else "0"}
    findings = run_checks(ctx)
    title = f"silentrl audit: {Path(a.rollouts).name}"
    print(to_text(findings, title, verbose=a.verbose))
    _write(Path(a.out) if a.out else None, findings, title, header)
    return 1 if counts(findings)["fail"] and not a.no_exit_code else 0


def cmd_probe(a) -> int:
    tasks = load_tasks(a.tasks)
    ctx = Context(tasks=tasks)
    ctx.probe_report = run_probes(tasks, SafeVerifier(load_verifier(a.verifier)),
                                  a.answer_template, solved=DEFAULT_THRESHOLDS["solved"])
    from .checks import data, reward
    findings = run_checks(ctx, data.CHECKS + [reward.verifier_probes])
    print(to_text(findings, f"silentrl probe: {Path(a.verifier).name}", verbose=a.verbose))
    return 1 if counts(findings)["fail"] and not a.no_exit_code else 0


def cmd_gallery(a) -> int:
    from .gallery import run_gallery
    return run_gallery(out=Path(a.out) if a.out else None, seed=a.seed)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        prog="silentrl",
        description="Find where an RL fine-tuning run will go wrong without crashing.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("-v", "--verbose", action="store_true", help="also show passed checks")
        sp.add_argument("--no-exit-code", action="store_true",
                        help="exit 0 even when a check fails")

    sp = sub.add_parser("preflight", help="check tasks, verifier, base-model samples and plan "
                                          "before training")
    sp.add_argument("config")
    sp.add_argument("--out", help="directory for report.md, report.json and sampled rollouts")
    sp.add_argument("--no-sample", action="store_true", help="skip sampling from the model")
    common(sp)
    sp.set_defaults(fn=cmd_preflight)

    sp = sub.add_parser("audit", help="check rollout logs from a run in progress or finished")
    sp.add_argument("rollouts", help="JSONL: prompt_id, step, completion, reward, ...")
    sp.add_argument("--plan", help="YAML with the training plan")
    sp.add_argument("--tasks", help="task JSONL (enables data checks)")
    sp.add_argument("--verifier", help="verifier file (enables probes; needs --tasks)")
    sp.add_argument("--answer-template", default="{answer}")
    sp.add_argument("--metrics", help="JSONL of per-step trainer metrics: step, entropy, "
                                      "clip_frac, kl")
    sp.add_argument("--out")
    common(sp)
    sp.set_defaults(fn=cmd_audit)

    sp = sub.add_parser("probe", help="attack a verifier with the probe suite only")
    sp.add_argument("tasks")
    sp.add_argument("verifier")
    sp.add_argument("--answer-template", default="{answer}")
    common(sp)
    sp.set_defaults(fn=cmd_probe)

    sp = sub.add_parser("gallery", help="run the planted-bug gallery and show what is caught")
    sp.add_argument("--out", help="write each scenario's rollouts and report here")
    sp.add_argument("--seed", type=int, default=0)
    sp.set_defaults(fn=cmd_gallery)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
