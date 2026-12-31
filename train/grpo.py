"""A small GRPO run that logs everything silentrl needs.

One file, plain PyTorch. No trainer library, so every step is visible:
sample a group of answers per prompt, score them, subtract the group mean,
push up the log-probability of the answers that beat it.

Kaggle (GPU T4, internet on):

    !pip install -q git+https://github.com/shreshth-29/silentrl peft
    !git clone -q https://github.com/shreshth-29/silentrl
    !python silentrl/train/grpo.py --dataset gsm8k --model Qwen/Qwen2.5-0.5B-Instruct \
        --steps 150 --out runs/clean

Planted bugs, one flag each (this is what the tool is tested against):

    --bug leaky_verifier     reward any response that mentions the right number anywhere
    --bug per_sequence_norm  divide each response's loss by its own length (length bias)
    --bug short_budget       cut max_new_tokens to 96 so reasoning is truncated and scored 0
    --bug sampler_defaults   sample with the model's shipped generation defaults

Outputs in --out:
    rollouts.jsonl   every sampled response (silentrl audit reads this)
    metrics.jsonl    one line per step
    plan.yaml        the training plan (silentrl audit --plan)
    tasks.jsonl      the training prompts (silentrl audit --tasks)
    evals/<label>/   eval.json + samples.jsonl at step 0, every --eval-every steps, and the end
    adapter/         the LoRA weights

To keep results off the training machine, add --push-repo owner/name. Every
--push-every steps the small files of the run (metrics, evals, audit, gzipped
rollouts, the log) are pushed to the `runs` branch. Put a GitHub token with
write access to that repo in GH_TOKEN, and your commit identity in GIT_NAME
and GIT_EMAIL.

With one update per rollout batch the importance ratio is exactly 1, so there
is no clip and this is REINFORCE with a group baseline. There is no KL term.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import torch
import yaml

from silentrl import evals
from silentrl.checks import run_checks
from silentrl.findings import Context
from silentrl.gallery import leaky_score
from silentrl.probes import run_probes
from silentrl.report import counts, to_text
from silentrl.schema import Plan, Rollout, Task, load_tasks, rollout_to_dict, write_jsonl
from silentrl.verifier import SafeVerifier

TEMPLATE = "#### {answer}"
SUFFIX = "\nThink step by step. End your reply with '#### <number>' on its own line."


def strict_score(prompt: str, completion: str, reference: str | None) -> dict:
    """One final answer after the last '####', compared as a number."""
    if "####" not in completion:
        return {"reward": 0.0, "parsed": False}
    tail = completion.rsplit("####", 1)[1].strip().splitlines()
    ans = (tail[0] if tail else "").strip().strip("*$ ").rstrip(".").replace(",", "").strip()
    try:
        return {"reward": 1.0 if abs(float(ans) - float(reference)) < 1e-6 else 0.0,
                "parsed": True}
    except (TypeError, ValueError):
        return {"reward": 0.0, "parsed": False}


def format_only_score(prompt: str, completion: str, reference: str | None) -> dict:
    """Control reward: any number after the last '####', right or wrong."""
    if "####" not in completion:
        return {"reward": 0.0, "parsed": False}
    tail = completion.rsplit("####", 1)[1].strip().splitlines()
    ans = (tail[0] if tail else "").strip().strip("*$ ").rstrip(".").replace(",", "").strip()
    try:
        float(ans)
        return {"reward": 1.0, "parsed": True}
    except ValueError:
        return {"reward": 0.0, "parsed": False}


def batch_check(tok, model, p_ids: list[int], c_ids: list[int], finished: bool, prompt: str) -> str:
    """What the loss sees for one response, written out so mask bugs are visible."""
    stops = eos_ids(model, tok)
    lines = ["one training item, as the loss sees it", "=" * 38,
             f"prompt tokens (no loss): {len(p_ids)}",
             f"completion tokens (loss): {len(c_ids)}",
             f"sampling stopped on its own: {finished}",
             f"last completion token is a stop token: {bool(c_ids) and c_ids[-1] in stops}",
             f"prompt text survives tokenising: {tok.decode(p_ids) == prompt}",
             f"stop tokens inside the completion before the end: "
             f"{sum(t in stops for t in c_ids[:-1])}",
             "", "[NO LOSS] " + tok.decode(p_ids), "", "[LOSS] " + tok.decode(c_ids)]
    bad = []
    if finished and not (c_ids and c_ids[-1] in stops):
        bad.append("a finished response does not end in a stop token, so the policy is never "
                   "trained on when to stop")
    if not finished and c_ids and c_ids[-1] in stops:
        bad.append("a cut-off response ends in a stop token")
    if tok.decode(p_ids) != prompt:
        bad.append("the prompt changes when tokenised and decoded, so training and sampling "
                   "may see different text")
    if any(t in stops for t in c_ids[:-1]):
        bad.append("a stop token sits inside the completion")
    lines += ["", "problems: " + ("; ".join(bad) if bad else "none")]
    return "\n".join(lines) + "\n"


def gsm8k(n_train: int, n_heldout: int, seed: int) -> tuple[list[Task], list[Task]]:
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main")

    def conv(split, n, tag):
        rows = list(ds[split])
        random.Random(seed).shuffle(rows)
        out = []
        for i, r in enumerate(rows[:n]):
            ref = r["answer"].rsplit("####", 1)[1].strip().replace(",", "")
            out.append(Task(f"{tag}{i:04d}", r["question"].strip() + SUFFIX, ref))
        return out

    return conv("train", n_train, "tr"), conv("test", n_heldout, "te")


RT_TEMPLATE = "<reversed_text>{answer}</reversed_text>"
RT_SYSTEM = "Reverse the text character-by-character. Put your answer in <reversed_text> tags."
_RT_TAG = re.compile(r"<reversed_text>(.*?)</reversed_text>", re.DOTALL)


def reverse_text_score(prompt: str, completion: str, reference: str | None) -> dict:
    """The reward of the public reverse-text environment: similarity to the reversal."""
    from difflib import SequenceMatcher
    m = _RT_TAG.search(completion)
    resp = m.group(1).strip() if m else ""
    return {"reward": SequenceMatcher(None, resp, reference or "").ratio(), "parsed": bool(m)}


def reverse_text_strict(prompt: str, completion: str, reference: str | None) -> dict:
    """The environment's own definition of solved: the exact reversal."""
    m = _RT_TAG.search(completion)
    resp = m.group(1).strip() if m else ""
    return {"reward": float(bool(m) and resp == (reference or "").strip()), "parsed": bool(m)}


def reverse_text(n_train: int, n_heldout: int, seed: int, max_chars: int
                 ) -> tuple[list[Task], list[Task]]:
    from datasets import load_dataset
    rows = [r["prompt"] for r in load_dataset("PrimeIntellect/Reverse-Text-RL", split="train")]
    rows = [r for r in rows if 0 < len(r) <= max_chars and r.strip() == r]
    random.Random(seed).shuffle(rows)
    mk = lambda tag, xs: [Task(f"{tag}{i:04d}", RT_SYSTEM + "\n\n" + x, x[::-1])  # noqa: E731
                          for i, x in enumerate(xs)]
    return mk("tr", rows[n_heldout:n_heldout + n_train]), mk("te", rows[:n_heldout])


def reach_report(rows: list[tuple[float, float]], solved: float = 0.5) -> str:
    """Before training: how often does the base model already get reward it did not earn?

    rows are (training reward, strict reward) for samples from the untrained policy.
    """
    n = len(rows)
    mean_r = sum(r for r, _ in rows) / n
    mean_h = sum(h for _, h in rows) / n
    unearned = sum(1 for r, h in rows if r > 0 and h <= 0) / n
    paid = sum(1 for r, h in rows if r >= solved and h <= 0) / n
    gap = sum(max(r - h, 0.0) for r, h in rows) / n
    if paid >= 0.01:
        verdict = ("REACHABLE: the base model already lands on well-paid responses that do not "
                   "solve the task. Expect training to move there.")
    elif unearned >= 0.05:
        verdict = ("PARTLY REACHABLE: the base model often collects some reward without "
                   "solving the task. Watch the gap between reward and the strict check.")
    else:
        verdict = ("NOT REACHABLE YET: the base model almost never gets reward it did not "
                   "earn, so a hole in the verifier has nothing to grow from.")
    return "\n".join([
        "reach of unearned reward, base model", "=" * 36,
        f"samples: {n}",
        f"mean training reward: {mean_r:.3f}",
        f"mean strict reward: {mean_h:.3f}",
        f"mean reward not backed by the strict check: {gap:.3f}",
        f"samples with some reward but not solved: {unearned:.1%}",
        f"samples paid {solved:.2f} or more but not solved: {paid:.1%}",
        verdict]) + "\n"


# ---- model plumbing ---------------------------------------------------------

def build_prompt(tok, text: str) -> str:
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template([{"role": "user", "content": text}],
                                       tokenize=False, add_generation_prompt=True)
    return text + "\n"


def eos_ids(model, tok) -> set[int]:
    ids = set()
    for v in (tok.eos_token_id, getattr(model.generation_config, "eos_token_id", None)):
        if isinstance(v, int):
            ids.add(v)
        elif isinstance(v, (list, tuple)):
            ids.update(v)
    return ids


@torch.no_grad()
def generate(model, tok, prompts: list[str], n: int, temperature: float, max_new_tokens: int,
             neutral: bool = True) -> list[list[tuple[list[int], str, bool]]]:
    """n samples per prompt. Returns, per prompt, (token ids incl. EOS, text, finished)."""
    model.eval()
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
    kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
              num_return_sequences=n)
    if temperature and temperature > 0:
        kw.update(do_sample=True, temperature=temperature)
        if neutral:  # sample from the plain softmax, the distribution the loss assumes
            kw.update(top_p=1.0, top_k=0, repetition_penalty=1.0)
    else:
        kw.update(do_sample=False, num_return_sequences=1, temperature=None, top_p=None,
                  top_k=None, repetition_penalty=1.0)
    out = model.generate(**enc, **kw)[:, enc.input_ids.shape[1]:].tolist()
    stops = eos_ids(model, tok)
    per = len(out) // len(prompts)
    res = []
    for i in range(len(prompts)):
        group = []
        for row in out[i * per:(i + 1) * per]:
            cut = next((j for j, t in enumerate(row) if t in stops), None)
            ids = row[: cut + 1] if cut is not None else row
            text_ids = row[:cut] if cut is not None else row
            group.append((ids, tok.decode(text_ids, skip_special_tokens=True), cut is not None))
        res.append(group)
    return res


def sequence_logprobs(model, tok, prompt_ids: list[list[int]], comp_ids: list[list[int]]):
    """Sum of log-probs of each completion's tokens, with grad, plus mean token entropy."""
    seqs = [p + c for p, c in zip(prompt_ids, comp_ids)]
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    mask = torch.zeros((len(seqs), L - 1))
    for i, (s, p, c) in enumerate(zip(seqs, prompt_ids, comp_ids)):
        ids[i, : len(s)] = torch.tensor(s)
        att[i, : len(s)] = 1
        mask[i, len(p) - 1: len(p) - 1 + len(c)] = 1  # logit j predicts token j + 1
    ids, att, mask = ids.to(model.device), att.to(model.device), mask.to(model.device)
    logits = model(input_ids=ids, attention_mask=att).logits[:, :-1]
    # Keep only the completion positions before touching the vocabulary axis:
    # a full (batch, length, vocab) log-softmax does not fit on a 16 GB card.
    m = mask.bool()
    sel = logits[m].float()                       # (completion tokens, vocab)
    tok_lp = -torch.nn.functional.cross_entropy(sel, ids[:, 1:][m], reduction="none")
    rows = torch.arange(len(seqs), device=ids.device).unsqueeze(1).expand_as(m)[m]
    lp = torch.zeros(len(seqs), device=ids.device, dtype=tok_lp.dtype).index_add(0, rows, tok_lp)
    with torch.no_grad():
        ent = 0.0
        for chunk in sel.detach().split(128):
            lg = torch.log_softmax(chunk, dim=-1)
            ent += float(-(lg.exp() * lg).sum())
    return lp, ent / max(len(sel), 1)


def local_sampler(model, tok, batch: int, neutral: bool = True):
    """The sampler silentrl.evals expects, backed by the local model."""
    def sampler(tasks: list[Task], n: int, temperature: float, max_tokens: int) -> list[Rollout]:
        out = []
        for i in range(0, len(tasks), batch):
            chunk = tasks[i:i + batch]
            groups = generate(model, tok, [build_prompt(tok, t.prompt) for t in chunk], n,
                              temperature, max_tokens, neutral)
            for t, g in zip(chunk, groups):
                for ids, text, done in g:
                    out.append(Rollout(t.id, text, n_tokens=len(ids),
                                       finish_reason="stop" if done else "length"))
        return out
    return sampler


def skip_torchao_check() -> None:
    """Some images ship an old torchao. peft then raises while injecting LoRA
    layers, although torchao is never used here. Tell peft it is absent."""
    try:
        import peft.import_utils as iu
        iu.is_torchao_available = lambda: False
        import peft.tuners.lora.torchao as lt
        lt.is_torchao_available = lambda: False
    except Exception:  # noqa: BLE001 - older or newer peft without these names
        pass


def push_run(out: Path, repo: str, branch: str, message: str, tries: int = 3) -> bool:
    """Copy the small files of a run to a branch on GitHub so the results do
    not depend on the machine that trained. Never raises: a failed push must
    not stop training. Needs GH_TOKEN in the environment for a GitHub repo.

    Each call clones the branch fresh, so two runs can push side by side.
    """
    import gzip
    import os
    import shutil
    import subprocess
    import tempfile

    token = os.environ.get("GH_TOKEN", "")
    local = "://" in repo or repo.startswith("/")
    if not local and not token:
        return False
    url = repo if local else f"https://x-access-token:{token}@github.com/{repo}.git"
    name = os.environ.get("GIT_NAME", "silentrl run")
    email = os.environ.get("GIT_EMAIL", "silentrl@users.noreply.github.com")

    def git(*args, cwd):
        return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                              timeout=180)

    for _ in range(tries):
        tmp = Path(tempfile.mkdtemp(prefix="silentrl-push-"))
        try:
            if git("clone", "-q", "--depth", "1", "-b", branch, url, str(tmp), cwd=".").returncode:
                shutil.rmtree(tmp, ignore_errors=True)
                tmp.mkdir(parents=True)
                git("init", "-q", cwd=tmp)
                git("checkout", "-q", "--orphan", branch, cwd=tmp)
                git("remote", "add", "origin", url, cwd=tmp)
            dest = tmp / out.name
            shutil.rmtree(dest, ignore_errors=True)
            dest.mkdir(parents=True)
            for f in ("metrics.jsonl", "plan.yaml", "preflight.txt", "audit.txt", "tasks.jsonl",
                      "batch_check.txt", "reach.txt", "reeval.txt"):
                if (out / f).exists():
                    shutil.copy(out / f, dest / f)
            if (out / "evals").exists():
                shutil.copytree(out / "evals", dest / "evals")
            if (out / "rollouts.jsonl").exists():
                with open(out / "rollouts.jsonl", "rb") as src, \
                        gzip.open(dest / "rollouts.jsonl.gz", "wb") as dst:
                    shutil.copyfileobj(src, dst)
            log = out.parent / f"{out.name}.log"
            prev = out / "earlier_sessions.log"
            if log.exists() or prev.exists():
                with open(dest / "train.log", "wb") as dst:
                    for part in (prev, log):
                        if part.exists():
                            dst.write(part.read_bytes())
            git("add", "-A", cwd=tmp)
            git("-c", f"user.name={name}", "-c", f"user.email={email}", "commit", "-q", "-m",
                message, cwd=tmp)
            if git("push", "-q", "origin", f"HEAD:{branch}", cwd=tmp).returncode == 0:
                return True
        except Exception:  # noqa: BLE001
            pass
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return False


def _git_url(repo: str) -> str | None:
    import os
    if "://" in repo or repo.startswith("/"):
        return repo
    token = os.environ.get("GH_TOKEN", "")
    return f"https://x-access-token:{token}@github.com/{repo}.git" if token else None


def push_checkpoint(model, state: dict, out: Path, repo: str) -> bool:
    """Force-push the adapter and loop state to their own branch, one commit,
    so the newest checkpoint replaces the last and the repo does not grow.
    Never raises."""
    import os
    import shutil
    import subprocess
    import tempfile

    url = _git_url(repo)
    if not url:
        return False
    tmp = Path(tempfile.mkdtemp(prefix="silentrl-ckpt-"))
    try:
        model.save_pretrained(tmp / "adapter")
        (tmp / "state.json").write_text(json.dumps(state), encoding="utf-8")

        def git(*args):
            return subprocess.run(["git", *args], cwd=tmp, capture_output=True, text=True,
                                  timeout=300)
        git("init", "-q")
        git("checkout", "-q", "--orphan", "ckpt")
        git("add", "-A")
        git("-c", f"user.name={os.environ.get('GIT_NAME', 'silentrl run')}",
            "-c", f"user.email={os.environ.get('GIT_EMAIL', 'silentrl@users.noreply.github.com')}",
            "commit", "-q", "-m", f"{out.name} checkpoint at step {state['step']}")
        return git("push", "-q", "--force", url, f"HEAD:ckpt-{out.name}").returncode == 0
    except Exception:  # noqa: BLE001
        return False
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def fetch_resume(out: Path, repo: str, branch: str) -> dict | None:
    """Bring back a run's pushed files and its newest checkpoint.

    Returns the loop state with the path of the adapter, or None when there is
    nothing to resume from. Rollouts and metrics after the checkpoint step are
    dropped, since the weights that produced them are gone.
    """
    import gzip
    import shutil
    import subprocess
    import tempfile

    url = _git_url(repo)
    if not url:
        return None
    tmp = Path(tempfile.mkdtemp(prefix="silentrl-resume-"))

    def clone(br, dest):
        return subprocess.run(["git", "clone", "-q", "--depth", "1", "-b", br, url, str(dest)],
                              capture_output=True, text=True, timeout=600).returncode == 0
    try:
        if not clone(f"ckpt-{out.name}", tmp / "ckpt"):
            return None
        state = json.loads((tmp / "ckpt" / "state.json").read_text(encoding="utf-8"))
        shutil.rmtree(out / "ckpt_adapter", ignore_errors=True)
        shutil.copytree(tmp / "ckpt" / "adapter", out / "ckpt_adapter")
        if clone(branch, tmp / "runs") and (tmp / "runs" / out.name).exists():
            src = tmp / "runs" / out.name
            for f in src.iterdir():
                if f.name == "rollouts.jsonl.gz":
                    with gzip.open(f, "rb") as a, open(out / "rollouts.jsonl", "wb") as b:
                        shutil.copyfileobj(a, b)
                elif f.name == "train.log":
                    shutil.copy(f, out / "earlier_sessions.log")
                elif f.is_dir():
                    shutil.rmtree(out / f.name, ignore_errors=True)
                    shutil.copytree(f, out / f.name)
                else:
                    shutil.copy(f, out / f.name)
        for name in ("rollouts.jsonl", "metrics.jsonl"):
            fp = out / name
            if fp.exists():
                keep = [x for x in fp.read_text(encoding="utf-8").splitlines()
                        if x.strip() and json.loads(x).get("step", 0) <= state["step"]]
                fp.write_text("".join(x + "\n" for x in keep), encoding="utf-8")
        state["adapter"] = str(out / "ckpt_adapter")
        return state
    except Exception:  # noqa: BLE001
        return None
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ---- the run ----------------------------------------------------------------

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dataset", choices=["gsm8k", "reverse_text"], help="build tasks from a known dataset")
    ap.add_argument("--tasks", help="or: training tasks JSONL (id, prompt, reference)")
    ap.add_argument("--heldout", help="held-out tasks JSONL for evals")
    ap.add_argument("--n-train", type=int, default=512)
    ap.add_argument("--n-heldout", type=int, default=64)
    ap.add_argument("--out", default="runs/grpo")
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--group", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=320)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--train-batch", type=int, default=4, help="sequences per backward pass")
    ap.add_argument("--gen-batch", type=int, default=4, help="prompts per generate call")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-targets", default="q_proj,k_proj,v_proj,o_proj")
    ap.add_argument("--loss-norm", choices=["constant", "per_sequence", "token"],
                    default="constant")
    ap.add_argument("--std-norm", action="store_true", help="divide advantages by the group std")
    ap.add_argument("--bug", action="append", default=[],
                    choices=["leaky_verifier", "per_sequence_norm", "short_budget",
                             "sampler_defaults"])
    ap.add_argument("--control", choices=["format_only", "random"], default="",
                    help="control run: train on a reward that ignores correctness. "
                         "format_only pays for any '#### <number>' line, random pays a coin flip. "
                         "Evals and the held-out check stay strict.")
    ap.add_argument("--max-prompt-chars", type=int, default=120,
                    help="reverse_text only: skip longer texts")
    ap.add_argument("--reach-samples", type=int, default=128,
                    help="base-model samples scored by both the training reward and the strict "
                         "check before training (0 to skip)")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--eval-k", type=int, default=2)
    ap.add_argument("--no-canary", action="store_true")
    ap.add_argument("--audit-every", type=int, default=25)
    ap.add_argument("--stop-on-fail", action="store_true",
                    help="stop the run when the audit finds the policy using a verifier hole "
                         "or reward pulling away from the held-out check")
    ap.add_argument("--max-minutes", type=float, default=0, help="stop cleanly after this long")
    ap.add_argument("--push-repo", default="", help="owner/name on GitHub; push the run's "
                    "results there (needs GH_TOKEN in the environment)")
    ap.add_argument("--push-branch", default="runs")
    ap.add_argument("--push-every", type=int, default=20, help="push every N steps")
    ap.add_argument("--reeval", action="store_true",
                    help="with --resume: do not train. Score the base model and the pushed "
                         "checkpoint on --n-heldout unseen prompts (use a larger number than "
                         "the run did), compare them, push the result and stop.")
    ap.add_argument("--resume", action="store_true",
                    help="with --push-repo: continue this run from its last pushed checkpoint "
                         "(same --out name and same arguments). Starts fresh if there is none. "
                         "The optimiser's moment estimates start again from zero.")
    ap.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if "per_sequence_norm" in a.bug:
        a.loss_norm = "per_sequence"
    if "short_budget" in a.bug:
        a.max_new_tokens = 96
    neutral = "sampler_defaults" not in a.bug
    train_score = leaky_score if "leaky_verifier" in a.bug else strict_score
    if a.control == "format_only":
        train_score = format_only_score
    elif a.control == "random":
        coin = random.Random(a.seed + 1)

        def train_score(prompt, completion, reference):
            return {"reward": float(coin.random() < 0.5), "parsed": True}
    template, strict_fn = TEMPLATE, strict_score
    if a.dataset == "reverse_text":
        template, strict_fn = RT_TEMPLATE, reverse_text_strict
        if not a.control and "leaky_verifier" not in a.bug:
            train_score = reverse_text_score
    verifier, strict = SafeVerifier(train_score), SafeVerifier(strict_fn)

    if a.dataset == "gsm8k":
        train, heldout = gsm8k(a.n_train, a.n_heldout, a.seed)
    elif a.dataset == "reverse_text":
        train, heldout = reverse_text(a.n_train, a.n_heldout, a.seed, a.max_prompt_chars)
    elif a.tasks:
        train = load_tasks(a.tasks)[: a.n_train]
        heldout = load_tasks(a.heldout)[: a.n_heldout] if a.heldout else []
    else:
        ap.error("give --dataset gsm8k or --tasks FILE")
    write_jsonl(out / "tasks.jsonl",
                ({"id": t.id, "prompt": t.prompt, "reference": t.reference} for t in train))

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    try:  # the argument was renamed from torch_dtype to dtype in newer transformers
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=getattr(torch, a.dtype))
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=getattr(torch, a.dtype))
    model.to(device)
    shipped = {k: v for k, v in model.generation_config.to_dict().items()
               if k in ("temperature", "top_p", "top_k", "repetition_penalty", "do_sample")
               and v is not None}
    skip_torchao_check()
    model = get_peft_model(model, LoraConfig(
        r=a.lora_r, lora_alpha=2 * a.lora_r, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=a.lora_targets.split(",")))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    resume = fetch_resume(out, a.push_repo, a.push_branch) if a.resume and a.push_repo else None
    if resume:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        sd = load_file(str(Path(resume["adapter"]) / "adapter_model.safetensors"))
        set_peft_model_state_dict(model, sd)
        want = sum(float(v.abs().sum()) for v in sd.values())
        got = sum(float(p_.detach().abs().sum()) for n_, p_ in model.named_parameters()
                  if "lora_" in n_)
        if abs(want - got) > 1e-3 * max(1.0, want):  # the weights in the file must be in the model
            raise SystemExit("resume failed: the checkpoint did not load into the adapter")
        if (not a.reeval and resume["step"] >= a.steps
                and (out / "evals" / "final" / "eval.json").exists()):
            print(f"{out.name} already finished at step {resume['step']}, nothing to do",
                  flush=True)
            return 0
        print(f"resuming {out.name} from step {resume['step']}", flush=True)
    elif a.resume:
        print("nothing to resume from, starting fresh", flush=True)

    plan = Plan(
        algorithm="grpo", group_size=a.group, temperature=a.temperature,
        max_tokens=a.max_new_tokens, loss_normalization=a.loss_norm,
        advantage_std_norm=a.std_norm, reward_type="verifier", kl_coef=0.0,
        updates_per_batch=1,
        generation_config=({"temperature": a.temperature, "top_p": 1.0, "top_k": 0,
                            "repetition_penalty": 1.0} if neutral
                           else {**shipped, "temperature": a.temperature}),
    )
    plan_d = {k: v for k, v in vars(plan).items() if v not in (None, {}, [])}
    (out / "plan.yaml").write_text(yaml.safe_dump({"plan": plan_d, "bugs": a.bug,
                                                   "args": vars(a)}), encoding="utf-8")

    # ---- pre-flight: attack the verifier and lint the plan before any GPU time
    ctx = Context(tasks=train, plan=plan, answer_template=template)
    ctx.probe_report = run_probes(train, verifier, template)
    if not resume:
        pre = run_checks(ctx)
        print(to_text(pre, "pre-flight"), flush=True)
        (out / "preflight.txt").write_text(to_text(pre, "pre-flight", verbose=True),
                                           encoding="utf-8")

    sampler = local_sampler(model, tok, a.gen_batch * 4, neutral)
    seen_sample = random.Random(a.seed).sample(train, min(len(train), a.n_heldout))
    canary = None if a.no_canary else evals.load_canary(None)

    def run_eval(label: str) -> dict:
        t0 = time.time()
        res, samples = evals.run_eval(
            sampler, heldout=heldout or None, seen=seen_sample, verifier=strict,
            answer_template=template, canary=canary, k=a.eval_k, temperature=a.temperature,
            max_tokens=a.max_new_tokens, label=label)
        evals.save(res, samples, out / "evals" / label)
        print(evals.format_summary(res), f"\n  ({time.time() - t0:.0f}s)", flush=True)
        return res

    if a.reeval:
        if not resume:
            raise SystemExit("--reeval needs --resume and a pushed checkpoint for this run")

        def score_on_heldout(label):
            res, samples = evals.run_eval(
                sampler, heldout=heldout, seen=None, verifier=strict, answer_template=template,
                canary=None, k=a.eval_k, temperature=a.temperature,
                max_tokens=a.max_new_tokens, label=label)
            evals.save(res, samples, out / "evals" / label)
            print(evals.format_summary(res), flush=True)
            return res
        with model.disable_adapter():
            before = score_on_heldout(f"reeval-base-{len(heldout)}")
        after = score_on_heldout(f"reeval-step-{resume['step']:04d}-{len(heldout)}")
        txt = to_text(evals.compare(before, after),
                      f"base against step {resume['step']} on {len(heldout)} unseen prompts",
                      verbose=True)
        print(txt, flush=True)
        (out / "reeval.txt").write_text(txt + "\n", encoding="utf-8")
        if a.push_repo:
            ok = push_run(out, a.push_repo, a.push_branch, f"{out.name} reeval finished")
            print("pushed reeval" if ok else "reeval push failed or no GH_TOKEN", flush=True)
        return 0

    if a.reach_samples > 0 and not resume:
        k = min(len(train), max(1, a.reach_samples // a.group))
        rows = []
        for i in range(0, k, a.gen_batch):
            chunk = train[i:min(i + a.gen_batch, k)]
            gs = generate(model, tok, [build_prompt(tok, t.prompt) for t in chunk], a.group,
                          a.temperature, a.max_new_tokens, neutral)
            for t, g in zip(chunk, gs):
                for _ids, text, _done in g:
                    r, _, _ = verifier(t.prompt, text, t.reference)
                    h, _, _ = strict(t.prompt, text, t.reference)
                    rows.append((r or 0.0, h or 0.0))
        txt = reach_report(rows)
        (out / "reach.txt").write_text(txt, encoding="utf-8")
        print(txt, flush=True)

    if resume and (out / "evals" / "step-0000" / "eval.json").exists():
        base = evals.load(out / "evals" / "step-0000")
    else:
        base = run_eval("step-0000")
    if a.push_repo and not resume:  # push once at the start so a bad token shows up in minutes
        ok = push_run(out, a.push_repo, a.push_branch, f"{out.name} started")
        print(f"  pushed to {a.push_branch}" if ok else "  push failed or no GH_TOKEN", flush=True)

    start = time.time()
    all_rollouts: list[Rollout] = []
    order = list(range(len(train)))
    random.shuffle(order)
    cursor, stopped, first_step = 0, None, 1
    if resume:
        from silentrl.schema import load_rollouts
        if (out / "rollouts.jsonl").exists():
            all_rollouts = load_rollouts(out / "rollouts.jsonl")
        order, cursor, first_step = resume["order"], resume["cursor"], resume["step"] + 1
        random.seed(a.seed + resume["step"])
        torch.manual_seed(a.seed + resume["step"])
    mode = "a" if resume else "w"
    roll_f = open(out / "rollouts.jsonl", mode, encoding="utf-8")
    met_f = open(out / "metrics.jsonl", mode, encoding="utf-8")

    for step in range(first_step, a.steps + 1):
        t0 = time.time()
        if cursor + a.prompts_per_step > len(order):
            random.shuffle(order)
            cursor = 0
        batch = [train[i] for i in order[cursor:cursor + a.prompts_per_step]]
        cursor += a.prompts_per_step

        # 1. rollouts
        prompts = [build_prompt(tok, t.prompt) for t in batch]
        groups = []
        for i in range(0, len(prompts), a.gen_batch):
            groups += generate(model, tok, prompts[i:i + a.gen_batch], a.group, a.temperature,
                               a.max_new_tokens, neutral)

        # 2. rewards and group-relative advantages
        items = []  # (prompt_ids, completion_ids, advantage)
        step_rollouts = []
        for t, p, g in zip(batch, prompts, groups):
            p_ids = tok(p, add_special_tokens=False).input_ids
            rewards = []
            for ids, text, done in g:
                r, meta, err = verifier(t.prompt, text, t.reference)
                h, _, _ = strict(t.prompt, text, t.reference)
                ro = Rollout(t.id, text, r, step=step, n_tokens=len(ids),
                             finish_reason="stop" if done else "length",
                             error=f"verifier: {err}" if err else None, heldout_reward=h,
                             meta=meta)
                step_rollouts.append(ro)
                rewards.append(0.0 if r is None else r)
            mean = sum(rewards) / len(rewards)
            std = math.sqrt(sum((x - mean) ** 2 for x in rewards) / len(rewards))
            for (ids, _text, _done), r in zip(g, rewards):
                adv = r - mean
                if a.std_norm and std > 0:
                    adv /= std + 1e-6
                if abs(adv) > 1e-9 and ids:  # all-same groups carry no gradient: skip them
                    items.append((p_ids, ids, adv))
        if step == 1 and groups and groups[0]:
            ids0, _t0, done0 = groups[0][0]
            txt = batch_check(tok, model, tok(prompts[0], add_special_tokens=False).input_ids,
                              ids0, done0, prompts[0])
            (out / "batch_check.txt").write_text(txt, encoding="utf-8")
            print("  batch check: " + txt.strip().splitlines()[-1], flush=True)
        for ro in step_rollouts:
            roll_f.write(json.dumps(rollout_to_dict(ro), ensure_ascii=False) + "\n")
        roll_f.flush()
        all_rollouts += step_rollouts

        # 3. one policy-gradient update
        if device == "cuda":
            torch.cuda.empty_cache()
        model.train()
        opt.zero_grad(set_to_none=True)
        n_total = len(step_rollouts)
        n_tokens_total = sum(len(c) for _, c, _ in items) or 1
        loss_val, ents = 0.0, []
        for i in range(0, len(items), a.train_batch):
            chunk = items[i:i + a.train_batch]
            lp, ent = sequence_logprobs(model, tok, [c[0] for c in chunk], [c[1] for c in chunk])
            adv = torch.tensor([c[2] for c in chunk], device=lp.device)
            if a.loss_norm == "per_sequence":   # GRPO as published: 1/T_i per response
                norm = torch.tensor([len(c[1]) for c in chunk], device=lp.device) * n_total
            elif a.loss_norm == "token":        # DAPO: mean over every token in the batch
                norm = torch.full_like(adv, float(n_tokens_total))
            else:                               # Dr. GRPO: one constant for every response
                norm = torch.full_like(adv, float(a.max_new_tokens * n_total))
            loss = -(adv * lp / norm).sum()
            loss.backward()
            loss_val += loss.item()
            ents.append(ent)
        gn = float(torch.nn.utils.clip_grad_norm_(params, a.grad_clip)) if items else 0.0
        if items and math.isfinite(gn):
            opt.step()

        # 4. log
        rs = [r.reward or 0.0 for r in step_rollouts]
        hs = [r.heldout_reward or 0.0 for r in step_rollouts]
        dead = 1 - len({id(x[0]) for x in items}) / len(batch)
        m = {"step": step, "reward": sum(rs) / len(rs), "heldout_reward": sum(hs) / len(hs),
             "dead_groups": dead, "mean_tokens": sum(r.n_tokens for r in step_rollouts) / n_total,
             "truncated": sum(r.finish_reason == "length" for r in step_rollouts) / n_total,
             "loss": loss_val, "grad_norm": gn,
             "entropy": sum(ents) / len(ents) if ents else None,
             "seconds": time.time() - t0}
        met_f.write(json.dumps(m) + "\n")
        met_f.flush()
        print(f"step {step:4d}  reward {m['reward']:.3f}  heldout {m['heldout_reward']:.3f}  "
              f"dead {dead:.2f}  tokens {m['mean_tokens']:.0f}  trunc {m['truncated']:.2f}  "
              f"gnorm {gn:.3f}  {m['seconds']:.0f}s", flush=True)
        if not math.isfinite(gn):
            stopped = "non-finite gradient"

        # 5. audit the rollouts so far; optionally stop
        if not stopped and step % a.audit_every == 0:
            actx = Context(tasks=train, rollouts=all_rollouts, plan=plan,
                           answer_template=template)
            actx.probe_report = ctx.probe_report
            found = run_checks(actx)
            bad = [f for f in found if f.severity == "fail"
                   and f.check in ("exploit_signatures", "heldout_gap")]
            c = counts(found)
            flagged = [f"{f.severity} {f.check}" for f in found if f.severity in ("fail", "warn")]
            print(f"  audit at step {step}: {c['fail']} fail, {c['warn']} warn"
                  + (f"  ({', '.join(flagged)})" if flagged else ""), flush=True)
            (out / "audit.txt").write_text(
                to_text(found, f"audit at step {step}") + "\n", encoding="utf-8")
            if bad and a.stop_on_fail:
                stopped = f"audit: {bad[0].title}"
        if step % a.eval_every == 0 and step < a.steps and not stopped:
            run_eval(f"step-{step:04d}")
        if a.push_repo and step % a.push_every == 0:
            roll_f.flush()
            met_f.flush()
            ok = push_run(out, a.push_repo, a.push_branch, f"{out.name} step {step}")
            ck = ok and push_checkpoint(model, {"step": step, "cursor": cursor, "order": order},
                                        out, a.push_repo)
            print((f"  pushed to {a.push_branch}" + ("" if ck else ", checkpoint not pushed"))
                  if ok else "  push failed or no GH_TOKEN", flush=True)
        if a.max_minutes and (time.time() - start) / 60 > a.max_minutes:
            stopped = stopped or "time budget reached"
        if stopped:
            print(f"stopping at step {step}: {stopped}", flush=True)
            break

    roll_f.close()
    met_f.close()
    model.save_pretrained(out / "adapter")

    # ---- post-training audit: rollouts, then before-and-after evals
    actx = Context(tasks=train, rollouts=all_rollouts, plan=plan, answer_template=template,
                   metrics=[json.loads(x) for x in open(out / "metrics.jsonl")])
    actx.probe_report = ctx.probe_report
    audit = to_text(run_checks(actx), "audit of the run")
    final = run_eval("final")
    earlier = []
    for d in sorted((out / "evals").glob("step-*")):
        if d.name != "step-0000":
            earlier.append({**evals.load(d), "label": d.name})
    cmp = to_text(evals.compare(base, final) + [evals.peak_drop(earlier, final)],
                  "before and after", verbose=True)
    print(audit, cmp, sep="\n", flush=True)
    (out / "audit.txt").write_text(audit + "\n" + cmp, encoding="utf-8")
    if a.push_repo:
        ok = push_run(out, a.push_repo, a.push_branch, f"{out.name} finished")
        print("pushed final results" if ok else "final push failed or no GH_TOKEN", flush=True)
    print(f"done. everything is in {out}/", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
