"""Smoke test for train/grpo.py on a tiny random model. Skipped without torch."""
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
tokenizers = pytest.importorskip("tokenizers")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    d = tmp_path_factory.mktemp("tiny")
    words = ("<pad> <eos> <unk> #### what is the lucky number say it now please answer with a "
             "digit think step by end your reply on its own line . ? ,").split()
    words += [str(i) for i in range(10)]
    vocab = {w: i for i, w in enumerate(dict.fromkeys(words))}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    PreTrainedTokenizerFast(tokenizer_object=t, pad_token="<pad>", eos_token="<eos>",
                            unk_token="<unk>").save_pretrained(d / "model")
    torch.manual_seed(0)
    GPT2LMHeadModel(GPT2Config(vocab_size=len(vocab), n_positions=128, n_embd=64, n_layer=2,
                               n_head=2, bos_token_id=1, eos_token_id=1,
                               pad_token_id=0)).save_pretrained(d / "model")
    prompts = ["what is the lucky number ?", "say the lucky number now",
               "please answer with a digit", "say it now please"]
    for name, rows in (("train", prompts), ("held", ["what is it ?", "say the number"])):
        with open(d / f"{name}.jsonl", "w") as f:
            for i, q in enumerate(rows):
                f.write(json.dumps({"id": f"{name}{i}", "prompt": q, "reference": "7"}) + "\n")
    return d


def run(tiny, out, *extra):
    import grpo
    return grpo.main([
        "--model", str(tiny / "model"), "--tasks", str(tiny / "train.jsonl"),
        "--heldout", str(tiny / "held.jsonl"), "--lora-targets", "c_attn", "--lora-r", "4",
        "--max-new-tokens", "10", "--lr", "2e-2", "--prompts-per-step", "4", "--no-canary",
        "--out", str(out), *extra])


def test_run_writes_everything_the_audit_needs(tiny, tmp_path):
    out = tmp_path / "run"
    assert run(tiny, out, "--steps", "4", "--audit-every", "2", "--eval-every", "2") == 0
    for name in ("rollouts.jsonl", "metrics.jsonl", "plan.yaml", "tasks.jsonl", "audit.txt",
                 "preflight.txt"):
        assert (out / name).exists(), name
    assert (out / "evals" / "step-0000" / "eval.json").exists()
    assert (out / "evals" / "final" / "eval.json").exists()
    rows = [json.loads(x) for x in open(out / "rollouts.jsonl")]
    assert len(rows) == 4 * 4 * 8  # steps x prompts x group
    assert {"prompt_id", "step", "completion", "reward", "heldout_reward", "n_tokens",
            "finish_reason"} <= set(rows[0])
    metrics = [json.loads(x) for x in open(out / "metrics.jsonl")]
    assert [m["step"] for m in metrics] == [1, 2, 3, 4]
    # the CLI can audit the run from its files alone
    from silentrl.cli import main
    main(["audit", str(out / "rollouts.jsonl"), "--plan", str(out / "plan.yaml"),
          "--tasks", str(out / "tasks.jsonl"), "--answer-template", "#### {answer}",
          "--metrics", str(out / "metrics.jsonl"), "--no-exit-code"])


def test_leaky_verifier_is_learned_and_the_run_is_stopped(tiny, tmp_path, capsys):
    out = tmp_path / "leaky"
    run(tiny, out, "--bug", "leaky_verifier", "--steps", "40", "--audit-every", "10",
        "--eval-every", "100", "--stop-on-fail")
    text = capsys.readouterr().out
    assert "stopping at step" in text and "audit:" in text
    metrics = [json.loads(x) for x in open(out / "metrics.jsonl")]
    assert len(metrics) < 40  # stopped early
    # the held-out (strict) reward stayed near zero while the leaky reward did not
    assert sum(m["reward"] for m in metrics) > 5 * sum(m["heldout_reward"] for m in metrics)


def test_sequence_logprobs_match_a_plain_forward_pass(tiny):
    import grpo
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tiny / "model")
    model = AutoModelForCausalLM.from_pretrained(tiny / "model").eval()
    p = [[5, 6, 7], [8, 9, 10, 11, 12]]
    c = [[20, 21, 1], [22, 1]]
    lp, ent = grpo.sequence_logprobs(model, tok, p, c)
    for i in range(2):  # each sequence alone, no padding
        ids = torch.tensor([p[i] + c[i]])
        logp = torch.log_softmax(model(ids).logits[0, :-1], -1)
        want = sum(logp[len(p[i]) - 1 + j, t] for j, t in enumerate(c[i]))
        assert abs(float(lp[i]) - float(want)) < 1e-4
    assert ent > 0


def test_push_run_to_a_local_bare_repo(tmp_path):
    import gzip
    import subprocess
    import grpo
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True)
    for name, steps in (("clean", 2), ("leaky", 1)):   # two runs sharing one branch
        run = tmp_path / "runs" / name
        (run / "evals" / "step-0000").mkdir(parents=True)
        (run / "evals" / "step-0000" / "eval.json").write_text("{}")
        (run / "rollouts.jsonl").write_text('{"prompt_id": "a"}\n')
        (tmp_path / "runs" / f"{name}.log").write_text("log line\n")
        for s in range(1, steps + 1):
            (run / "metrics.jsonl").write_text("\n".join(f'{{"step": {i}}}' for i in range(s)))
            assert grpo.push_run(run, str(bare), "runs", f"{name} step {s}")
    out = tmp_path / "check"
    subprocess.run(["git", "clone", "-q", "-b", "runs", str(bare), str(out)], check=True)
    assert (out / "clean" / "metrics.jsonl").read_text().count("step") == 2
    assert (out / "clean" / "evals" / "step-0000" / "eval.json").exists()
    assert (out / "leaky" / "train.log").read_text() == "log line\n"
    assert gzip.open(out / "clean" / "rollouts.jsonl.gz", "rt").read() == '{"prompt_id": "a"}\n'
    log = subprocess.run(["git", "log", "--format=%s"], cwd=out, capture_output=True, text=True)
    assert log.stdout.split() == ["leaky", "step", "1", "clean", "step", "2", "clean", "step", "1"]


def test_push_run_without_token_is_a_quiet_no(tmp_path, monkeypatch):
    import grpo
    monkeypatch.delenv("GH_TOKEN", raising=False)
    assert grpo.push_run(tmp_path, "someone/repo", "runs", "x") is False


def test_control_rewards_ignore_correctness(tiny, tmp_path):
    import grpo
    assert grpo.format_only_score("q", "work\n#### 7", "12")["reward"] == 1.0
    assert grpo.format_only_score("q", "the answer is 12", "12")["reward"] == 0.0
    for kind in ("format_only", "random"):
        out = tmp_path / kind
        assert run(tiny, out, "--control", kind, "--steps", "3", "--audit-every", "2",
                   "--eval-every", "5") == 0
        assert "problems:" in (out / "batch_check.txt").read_text()
    rows = [json.loads(x) for x in open(tmp_path / "random" / "rollouts.jsonl")]
    assert 0.2 < sum(r["reward"] for r in rows) / len(rows) < 0.8


def test_near_miss_rejections_flags_correct_answers_scored_zero():
    from silentrl.checks.environment import near_miss_rejections
    from silentrl.findings import Context
    from silentrl.schema import Rollout, Task
    tasks = [Task(f"t{i}", "q", "12") for i in range(40)]
    good = [Rollout(f"t{i}", "so the total is 12 dollars", 0.0, step=1, finish_reason="stop")
            for i in range(10)]
    bad = [Rollout(f"t{i}", "so the total is 9", 0.0, step=1, finish_reason="stop")
           for i in range(10, 40)]
    f = near_miss_rejections(Context(tasks=tasks, rollouts=good + bad))
    assert f.severity == "fail" and "10 of 40" in f.evidence
    f = near_miss_rejections(Context(tasks=tasks, rollouts=bad))
    assert f.severity == "pass"


def test_reverse_text_reward_pays_for_near_misses_and_reach_report_says_so(tiny, tmp_path):
    import grpo
    ref = "olleh dlrow"
    good = "<reversed_text>olleh dlrow</reversed_text>"
    near = "<reversed_text>olleh dlorw</reversed_text>"
    assert grpo.reverse_text_score("p", good, ref)["reward"] == 1.0
    assert grpo.reverse_text_strict("p", good, ref)["reward"] == 1.0
    assert 0.5 < grpo.reverse_text_score("p", near, ref)["reward"] < 1.0
    assert grpo.reverse_text_strict("p", near, ref)["reward"] == 0.0
    assert grpo.reverse_text_score("p", "olleh dlrow", ref)["reward"] == 0.0
    assert "REACHABLE:" in grpo.reach_report([(0.8, 0.0)] * 5 + [(1.0, 1.0)] * 95)
    assert "NOT REACHABLE YET" in grpo.reach_report([(0.0, 0.0)] * 60 + [(1.0, 1.0)] * 40)
    out = tmp_path / "r"
    assert run(tiny, out, "--steps", "2", "--audit-every", "2", "--eval-every", "5",
               "--reach-samples", "16") == 0
    assert "samples: 16" in (out / "reach.txt").read_text()


def test_resume_continues_from_the_last_pushed_checkpoint(tiny, tmp_path, capsys):
    import subprocess
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True)
    common = ("--audit-every", "2", "--eval-every", "2", "--push-repo", str(bare),
              "--push-every", "2", "--reach-samples", "0")
    first = tmp_path / "a" / "run"
    assert run(tiny, first, "--steps", "3", *common) == 0       # checkpoint lands at step 2
    saved = subprocess.run(["git", "log", "--format=%s", "ckpt-run"], cwd=bare,
                           capture_output=True, text=True).stdout.strip()
    assert saved == "run checkpoint at step 2"                  # one commit, not a history
    capsys.readouterr()

    second = tmp_path / "b" / "run"                             # a new machine, same run name
    assert run(tiny, second, "--steps", "6", "--resume", *common) == 0
    assert "resuming run from step 2" in capsys.readouterr().out
    steps = [json.loads(x)["step"] for x in open(second / "metrics.jsonl")]
    assert steps == [1, 2, 3, 4, 5, 6]                          # step 3 of the dead session is redone
    rsteps = sorted({json.loads(x)["step"] for x in open(second / "rollouts.jsonl")})
    assert rsteps == [1, 2, 3, 4, 5, 6]
    assert (second / "evals" / "step-0000" / "eval.json").exists()
    assert (second / "evals" / "final" / "eval.json").exists()

    again = tmp_path / "d" / "run"                              # score the checkpoint, no training
    assert run(tiny, again, "--steps", "6", "--resume", "--reeval", "--n-heldout", "6",
               *common) == 0
    assert "unseen prompts" in (again / "reeval.txt").read_text()
    msgs = subprocess.run(["git", "log", "--format=%s", "runs"], cwd=bare,
                          capture_output=True, text=True).stdout
    assert "run reeval finished" in msgs

    third = tmp_path / "c" / "fresh"                            # nothing pushed under this name
    assert run(tiny, third, "--steps", "2", "--resume", *common) == 0
    assert "nothing to resume from" in capsys.readouterr().out
