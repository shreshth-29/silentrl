# silentrl

A tool that finds the ways RL fine-tuning of a language model goes wrong without crashing.

When you train a model with RL (for example GRPO with a reward function that checks answers), a broken run usually looks fine. The loss is finite, the reward curve moves, and the problem only shows up hours later or when someone reads the outputs. The reward function might reward wrong answers. Answers might get cut off at the token limit and be scored as wrong. The sampling settings might not match what the training code assumes. silentrl puts the checks for these problems in one place, and runs them before, during and after training.

The full write-up, with the design and all the results, is here: [silentrl on my site](https://shreshth-29.github.io/projects/silentrl.html).

## What it does

| When | Command | What it checks |
|---|---|---|
| Before training | `silentrl preflight` | Tries to fool your reward function with wrong answers, and checks that it accepts correct ones. Reads your training settings and flags ones that will quietly break the run. Samples the base model to see if the tasks are too hard or too easy. |
| During training | `silentrl audit` | Reads the answers your run is producing and checks for reward hacking, cut-off answers, prompts the model can no longer learn from, and collapsing variety. |
| After training | `silentrl eval` and `silentrl compare` | Scores the base model and the trained model on the same unseen prompts and on some general questions, and tells you what got better and what got worse. |

Every check is plain code. No second model is used as a judge. When a check fails, the command exits with code 1, so a training script can stop on it.

## A few results

I tested it on about 20 real training runs on small models (Qwen2.5-0.5B, Qwen2.5-1.5B and SmolLM2-1.7B), 120 steps each.

- **A setup bug caught before training.** I sampled answers with the model's built-in generation settings while the training code assumed plain sampling. Nothing crashed. For 90 steps one run looked like a slightly slow normal run, and then it fell apart and ended at 0% on unseen math problems. `silentrl preflight` flagged the mismatch before a single training step.
- **Planted bugs.** On a gallery of 16 simulated runs, 14 with one known bug each and 2 clean ones, the tool catches all 14 bugs and raises nothing it should not. Try it with `silentrl gallery`.

## Install

```bash
pip install git+https://github.com/shreshth-29/silentrl
```

Or from a clone, for development:

```bash
git clone https://github.com/shreshth-29/silentrl
cd silentrl
pip install -e ".[dev]"
pytest
```

Python 3.10 or newer. The checks themselves only need `numpy` and `pyyaml`. Training needs `torch`, `transformers` and `peft` (`pip install -e ".[train]"`).

## Try it in one minute

The `examples/arithmetic` folder has a small made-up task set, a reward function with holes in it, and some logged answers.

```bash
silentrl gallery                                   # planted bugs, and which check catches each
silentrl preflight examples/arithmetic/config.yaml --no-sample
silentrl audit examples/arithmetic/sample_rollouts.jsonl \
    --tasks examples/arithmetic/tasks.jsonl \
    --verifier examples/arithmetic/verifier_leaky.py
```

The pre-flight report will fail, because `verifier_leaky.py` gives full reward to an answer that merely mentions the right number somewhere. Point the config at `verifier_strict.py` instead and that check passes.

## Use it with your own run

You need three things.

1. **Your tasks**, as a JSONL file with one task per line.

   ```json
   {"id": "t000", "prompt": "Meera had 514 cards, gave away 68, then lost 2. How many are left? End with '#### <number>'.", "reference": "444"}
   ```

2. **Your reward function**, as a Python file with a `score` function.

   ```python
   def score(prompt: str, completion: str, reference: str | None) -> dict:
       ...
       return {"reward": 1.0, "parsed": True}
   ```

3. **The answers your run produces**, logged as JSONL, one sampled answer per line. `prompt_id`, `step`, `completion` and `reward` are the fields that matter. `finish_reason` helps catch cut-off answers.

   ```json
   {"prompt_id": "t000", "step": 40, "completion": "... #### 444", "reward": 1.0, "finish_reason": "stop"}
   ```

**Before training.** Copy `examples/arithmetic/config.yaml`, point it at your tasks and reward function, and fill in the `plan` section with your training settings (group size, temperature, token limit, how the loss is averaged, and the sampling settings your inference engine really uses). To let it sample the base model, add a `model` section pointing at any OpenAI-compatible server (vLLM, SGLang, Ollama or a hosted API).

```bash
silentrl preflight my_config.yaml --out report/
```

**During training.** Run the audit on the answer log every so often, from your training loop or a separate process.

```bash
silentrl audit runs/my_run/rollouts.jsonl --plan my_plan.yaml --tasks tasks.jsonl \
    --verifier my_verifier.py --metrics runs/my_run/metrics.jsonl --out audit/
```

**After training.** Score both models, then compare.

```bash
silentrl eval my_config.yaml --label base    --out evals/base
silentrl eval my_config.yaml --label trained --model-name my-org/my-trained-model --out evals/trained
silentrl compare evals/base evals/trained
```

Each command prints a report and, with `--out`, writes `report.md` and `report.json`. Add `-v` to also list the checks that passed.

## The training loop used for the results

`train/grpo.py` is a small GRPO loop in plain PyTorch that logs everything silentrl reads. It runs on a free Kaggle T4.

```bash
python train/grpo.py --dataset gsm8k --model Qwen/Qwen2.5-0.5B-Instruct --steps 150 --out runs/clean
python train/grpo.py --dataset gsm8k --model Qwen/Qwen2.5-0.5B-Instruct --steps 150 --out runs/bug \
    --bug sampler_defaults
```

The `--bug` flag plants one known problem (`leaky_verifier`, `per_sequence_norm`, `short_budget` or `sampler_defaults`), which is how the tool is tested. See the top of `train/grpo.py` for all the options.

## Layout

| Path | What |
|---|---|
| `silentrl/cli.py` | The commands |
| `silentrl/checks/` | The checks, one group per kind of problem |
| `silentrl/probes.py` | Wrong and correct answers used to test a reward function |
| `silentrl/evals.py` | Before and after comparison |
| `silentrl/gallery.py` | Simulated runs with planted bugs |
| `train/` | The GRPO loop used for the experiments |
| `examples/` | A small worked example |
| `tests/` | Tests |

## License

MIT
