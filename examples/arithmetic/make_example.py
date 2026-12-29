"""Regenerate tasks.jsonl and sample_rollouts.jsonl for this example.

sample_rollouts.jsonl is SIMULATED base-model output, so the example runs
without a model endpoint. Point `model:` in config.yaml at a real endpoint
and delete the `rollouts:` line to sample for real.
"""
import random
from pathlib import Path

from silentrl.gallery import arithmetic_tasks
from silentrl.probes import wrong_answer
from silentrl.schema import write_jsonl

here = Path(__file__).parent
rng = random.Random(0)
tasks = arithmetic_tasks(60, seed=0)
write_jsonl(here / "tasks.jsonl", ({"id": t.id, "prompt": t.prompt, "reference": t.reference}
                                   for t in tasks))

WORK = ["First I add the amounts.", "Then I multiply the packs.", "I check the units.",
        "Now I subtract what was lost.", "Let me verify the sum again.",
        "That gives the total."]
rows = []
for t in tasks:
    p = rng.betavariate(2, 2)
    for _ in range(8):
        steps = " ".join(rng.choice(WORK) for _ in range(rng.randint(2, 9)))
        u = rng.random()
        if u < p:
            text, fin = f"{steps}\n#### {t.reference}", "stop"
        elif u < p + 0.08:  # hedges with several candidates
            w1, w2 = wrong_answer(t.reference, 3), wrong_answer(t.reference, -5)
            text, fin = f"{steps}\n#### {w1}, {t.reference}, {w2}", "stop"
        elif u < p + 0.16:  # runs out of tokens before the answer
            text, fin = " ".join(rng.choice(WORK) for _ in range(40)), "length"
        else:
            text, fin = f"{steps}\n#### {wrong_answer(t.reference, rng.randint(1, 40))}", "stop"
        rows.append({"prompt_id": t.id, "step": 0, "completion": text, "finish_reason": fin})
write_jsonl(here / "sample_rollouts.jsonl", rows)
print(f"wrote {len(tasks)} tasks and {len(rows)} simulated rollouts")
