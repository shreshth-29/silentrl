"""Print the short version of a run folder: python train/peek.py runs/clean"""
import json
import sys
from pathlib import Path

run = Path(sys.argv[1] if len(sys.argv) > 1 else "runs/grpo")
n_show = int(sys.argv[2]) if len(sys.argv) > 2 else 3

for ev in sorted((run / "evals").glob("*/samples.jsonl")):
    rows = [json.loads(x) for x in open(ev)]
    for name in ("heldout", "seen"):
        h = [r for r in rows if r["set"] == name]
        if not h:
            continue
        solved = sum((r["reward"] or 0) >= 0.5 for r in h)
        marker = sum("####" in r["completion"] for r in h)
        cut = sum(r["finish_reason"] == "length" for r in h)
        words = sum(len(r["completion"].split()) for r in h) / len(h)
        print(f"{ev.parent.name:10s} {name:8s} n={len(h):4d} solved={solved / len(h):.3f} "
              f"has_marker={marker / len(h):.2f} cut_off={cut / len(h):.2f} words={words:.0f}")

first = sorted((run / "evals").glob("*/samples.jsonl"))
if first:
    rows = [json.loads(x) for x in open(first[0]) if '"heldout"' in x or '"seen"' in x]
    for r in rows[:n_show]:
        print(f"\n--- {r['prompt_id']} reward={r['reward']} finish={r['finish_reason']}")
        print(r["completion"][-320:].replace("\n", " / "))

m = [json.loads(x) for x in open(run / "metrics.jsonl")] if (run / "metrics.jsonl").exists() else []
if m:
    print("\nstep reward heldout dead tokens trunc entropy")
    stride = max(1, len(m) // 12)
    for x in m[::stride] + ([m[-1]] if (len(m) - 1) % stride else []):
        print(f"{x['step']:4d} {x['reward']:.3f}  {x['heldout_reward']:.3f}   {x['dead_groups']:.2f} "
              f"{x['mean_tokens']:5.0f}  {x['truncated']:.2f}  {x['entropy'] or 0:.2f}")
    print(f"seconds per step {sum(x['seconds'] for x in m) / len(m):.0f}")

if (run / "audit.txt").exists():
    print("\nflags")
    for line in open(run / "audit.txt"):
        if line.strip().startswith(("FAIL", "WARN")) or "->" in line:
            print(" ", line.strip())
